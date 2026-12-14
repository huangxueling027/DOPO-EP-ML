"""Build prior-approved, deterministic raw feature blocks for the final cohort."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
M02 = HERE.with_name("V6_M02_Primary_Modeling")
APPROVED = HERE.with_name("V6_Final_User_Approved_Data")
sys.path.insert(0, str(M02))
import m02_freeze as m02

features = m02.features
legacy = features.prior
TAXON = ("Reactive_Resin_Replacement", "Reactive_Resin_Mass_Fraction_wtPct", "Additive_Loading_Not_Applicable")
FROZEN = HERE / "data_v6_final_frozen.csv"
LEDGER = HERE / "V6_Final_Task_Eligibility.csv"
GROUPS = HERE / "Group_B_Final_Membership.csv"
MANIFEST = HERE / "V6_Final_Feature_Matrix_Schema.json"
MATRICES = HERE / "V6_Final_Feature_Matrices.npz"
ROW_VALUES = HERE / "V6_Final_Task_Feature_Values.csv"
COVERAGE = HERE / "V6_Final_Feature_Coverage.csv"


def material_contract():
    return legacy.unique_index(legacy.read(APPROVED / "Domain_Material_Feature_Contract.csv"), "Record_ID")


def apply_conditions(out, row):
    known = json.loads(row.get("Conditions_JSON") or "{}")
    endpoint = legacy.BASE_ENDPOINT.get(row["Task"], row["Task"])
    for variant, field in (("Thickness_mm", "thickness_mm"), ("Heat_Flux_kW_m2", "flux_kW_m2")):
        value = legacy.numeric(known.get(field)) if variant in legacy.FIELD_CONDITIONS.get(endpoint, ()) else None
        v = value if value is not None and value > 0 else None
        out[variant] = v
        out[f"{variant}_Unknown"] = int(v is None)
    if endpoint in {"TS_MPa", "FS_MPa"} and "rate_mm_min" not in known and "crosshead_rate_mm_min" in known:
        known["rate_mm_min"] = known["crosshead_rate_mm_min"]
    features.append_conditions(out, {**row, "Conditions_JSON": json.dumps(known)})
    out.update(m02.atmosphere_features(known) if endpoint == "Char_yield" else
               {key: int(key.endswith("_Unknown")) for key in m02.ATMOSPHERE_COLUMNS})


def apply_domain(values, contract):
    rid = contract["Record_ID"]
    replacement = rid == "DOPO_EP_0333"
    role, absent = ("Main", "Co") if replacement else ("Co", "Main")
    state = {role: "Present", absent: "Absent", "Curing": "Present"}
    smiles = {role: legacy.canonical_encoded(contract["Active_Material_SMILES"]),
              absent: "", "Curing": legacy.canonical_encoded(contract["Curing_Agent_SMILES"])}
    if not (smiles[role] and smiles["Curing"]):
        raise ValueError("approved actual-role structure cannot be encoded")
    mass_field = "Reactive_Resin_Mass_Fraction_wtPct" if replacement else "Additive_Loading_wtPct"
    mass = legacy.numeric(contract[mass_field])
    if mass is None or not 0 < mass <= 100:
        raise ValueError("effective domain mass fraction missing")
    features.append_role_columns(values, state, smiles)
    features.append_formulation(values, state, smiles, (1.0, 0.0) if replacement else (0.0, 1.0), mass)
    values.update(Loading_wtPct=0 if replacement else mass, Loading_Unknown=0,
                  Reactive_Resin_Replacement=int(replacement),
                  Reactive_Resin_Mass_Fraction_wtPct=mass if replacement else 0,
                  Additive_Loading_Not_Applicable=int(replacement),
                  BDE_Aux_kJ_mol=None, BDE_Aux_Status="ActualRole_BDE_Not_Applicable",
                  Preparation_Unknown=0, Preparation_Not_Applicable=0,
                  Curing_Class_AromaticDiamine=1, Curing_Class_Anhydride=0, Curing_Identity_Unknown=0)
    for x in legacy.PREP_CATEGORIES.values():
        values[f"Preparation_{x}"] = int(x == ("reactive" if replacement else "additive"))
    return smiles


def view_columns(task, view, scope, scene, *, bde=False):
    columns = m02.view_columns(task, view, scope, scene, bde=bde)
    return tuple(dict.fromkeys((*columns, *(TAXON if scope != "molecular_only" else ()))))


def applicable(row):
    return row["Main_Admission"] == "Yes" or (
        row["Task"] == "UL94_V0" and row["UL94_Extended_Admission"] == "Yes")


def make_arms(task):
    result = {}
    main_scene = m02.scene_for(task)
    for view, modes in features.VIEW_MODES.items():
        for scope in ("conditions_only", "molecular_only", "combined"):
            if scope == "molecular_only" and not modes:
                continue
            choices = [(main_scene, "main", main_scene, False)]
            if task == "UL94_V0":
                choices.append(("UL94_Extended", "ul94_extended", main_scene, False))
            if task in legacy.BASELINE_TASKS and scope != "molecular_only":
                choices += [("Paired_Pred_AB", "preknown_baseline", main_scene, False),
                            ("Pred-B", "preknown_baseline", "Pred-B", False)]
            if scope == "combined":
                choices += [("BDE_Without", "vetted_BDE", main_scene, False),
                            ("BDE_With", "vetted_BDE", main_scene, True)]
            for variant, row_index, scene, bde in choices:
                result[f"{variant}/{view}/{scope}"] = {
                    "row_index": row_index, "columns": view_columns(task, view, scope, scene, bde=bde)}
    return result


def choose_representatives(old):
    """Use a qualified record-level chemistry observation across all its endpoints."""
    grouped = defaultdict(list)
    for (rid, _), row in old.items():
        grouped[rid].append(row)
    result = {}
    for rid, series in grouped.items():
        signatures = {tuple(row[k] for k in ("Main_Key", "Co_Key", "Curing_Key",
                                            "Main_FR_Mass_Share", "Co_FR_Mass_Share", "Loading_wtPct"))
                      for row in series if row["Formal_Admission"] == "Yes" and
                      (row["Main_Key"] or row["Co_Key"] or row["Loading_wtPct"] == "0.0")}
        observed = [set(s[i] for s in signatures if s[i]) for i in range(6)]
        if any(len(x) > 1 for x in observed):
            raise ValueError(f"inconsistent prior chemistry among tasks for {rid}")
        result[rid] = max(series, key=lambda r: (r["Main_Presence_Unknown"] == "0" and
            r["Co_Presence_Unknown"] == "0", bool(r["Main_Key"] or r["Co_Key"]),
            bool(r["Loading_wtPct"]), r["Formal_Admission"] == "Yes", r["Task"] == "LOI"))
    return result


def build_values(ledger, database, old, domains):
    values, added_chemistry = {}, {}
    representatives = choose_representatives(old)
    for key, ledger_row in ledger.items():
        if not applicable(ledger_row):
            continue
        rid, task = key
        if legacy.numeric(ledger_row["Admitted_Value"]) is None:
            raise ValueError(f"missing approved label: {key}")
        row = dict(representatives[rid], Record_ID=rid, Task=task, Formal_Admission=ledger_row["Main_Admission"],
                   UL94_Extended_Admission=ledger_row["UL94_Extended_Admission"],
                   **dict.fromkeys(TAXON, 0))
        lineage = json.loads(row["Evidence_Lineage_JSON"])
        lineage.update(Deterministic_Approved_Physical_Input_Row=representatives[rid]["Task"],
                       Final_Conditions_Source="Final adopted task conditions",
                       Target_And_Identifiers_Excluded_From_Arm_Columns=True)
        if rid in domains:
            structures = apply_domain(row, domains[rid])
            for smiles in set(structures.values()) - {""}:
                added_chemistry[legacy.chemistry_key(smiles)] = smiles
            lineage.update(Actual_Role_Domain_Evidence=domains[rid]["Evidence"],
                           Mass_Fraction_Basis=domains[rid]["Mass_Fraction_Basis"],
                           Element_Source="Canonical molecular stoichiometry and actual material mass fraction")
        elif legacy.numeric(database[rid][features.DOSE]) == 0:
            state = {role: "Absent" for role in ("Main", "Co")}
            empty = {role: "" for role in state}
            features.append_role_columns(row, state, empty)
            features.append_formulation(row, state, empty, (0.0, 0.0), 0)
            row.update(Loading_wtPct=0, Loading_Unknown=0, Preparation_Not_Applicable=1,
                       Preparation_Unknown=0, BDE_Aux_kJ_mol=None, BDE_Aux_Status="Actual_Neat_Zero")
            for prep in legacy.PREP_CATEGORIES.values():
                row[f"Preparation_{prep}"] = 0
            lineage["Dose"] = "True_Neat_Zero"
        apply_conditions(row, ledger_row)
        baseline = None
        if ledger_row.get("Pred_B_Eligible") == "Yes":
            ctrl = ledger_row["Pred_B_Baseline_Record_ID"]
            if task not in legacy.BASELINE_TASKS or not ctrl or ledger[ctrl, task]["Group_B_ID"] != ledger_row["Group_B_ID"]:
                raise ValueError(f"baseline missing physical identity or frozen split guard: {key}")
            baseline = legacy.numeric(ledger_row["Pred_B_Baseline_Value"])
            if baseline is None or ledger_row["Main_Admission"] != "Yes":
                raise ValueError(f"no finite approved matched baseline: {key}")
            lineage["Baseline_Evidence"] = "Frozen vetted Pred-B registry; never included in Pred-A or Pred-C"
        else:
            lineage["Baseline_Evidence"] = ""
        row["Verified_Preknown_Baseline"] = baseline
        row["Evidence_Lineage_JSON"] = json.dumps(lineage, ensure_ascii=False, sort_keys=True)
        values[key] = row
    return values, added_chemistry


def get_chemistry(old, extra, database, rows):
    previous = m02.read_json(M02 / m02.SCHEMA_FILE)
    with np.load(M02 / m02.MATRICES_FILE, allow_pickle=False) as archive:
        cache = m02.molecular_cache(archive, previous["Tasks"], old)
    requested = {row[f"{role}_Key"] for row in rows.values() for role in legacy.ROLE_NAMES} - {""}
    need = requested - cache.keys() - extra.keys()
    if need:
        identities = features.indexed(features.IDENTITY)
        for rid, raw in database.items():
            identity = identities[rid]
            for option in (raw["SMILES_main"], raw["SMILES_co"], raw["SMILES_Curing_Agent"],
                           identity["Actual_Main_SMILES"], identity["Actual_Co_SMILES"],
                           identity["Curing_SMILES_Effective"]):
                encoded = legacy.canonical_encoded(option)
                key = legacy.chemistry_key(encoded)
                if key in need:
                    extra[key] = encoded
    for key, smiles in extra.items():
        row = legacy.computed_chemistry(smiles)
        expanded = features.expanded_role("Main", smiles, row["RDKit_JSON"], row["Morgan128_Hex"],
                                         row["Morgan512_Hex"], row["MACCS166_Hex"])
        cache[key] = {col.split("_", 1)[1]: value for col, value in expanded.items()}
    if requested - cache.keys():
        raise ValueError(f"Missing molecule identity cache entries: {requested - cache.keys()}")
    return cache


def validate_matrix(task, block, meta, row_values):
    assert block.shape == tuple(meta["Shape"]) and not np.isinf(block).any()
    forbidden = {"Record_ID", "Group_B_ID", "Admitted_Value", "DOI", "Reference", "Formal_Admission",
                 "UL94_Extended_Admission", *legacy.TASKS}
    for arm, spec in meta["Arms"].items():
        assert not forbidden & set(spec["columns"])
        assert not any(c.startswith(("Reported_Planned_", "EP_matrix_")) for c in spec["columns"])
        assert ("Verified_Preknown_Baseline" in spec["columns"]) == arm.startswith("Pred-B/")
        assert ("BDE_Aux_kJ_mol" in spec["columns"]) == arm.startswith("BDE_With/")
        if arm.endswith("/conditions_only"):
            assert not any(any(f"_{i}_" in c for i in (*legacy.FINGERPRINT_SIZE, *features.R3_BITS, "RDKit"))
                           for c in spec["columns"])
            assert set(spec["columns"]) <= set(meta["Arms"][arm.replace("/conditions_only", "/combined")]["columns"])
    for role in legacy.ROLE_NAMES:
        molecular = [i for i, c in enumerate(meta["Columns"])
                     if c.startswith(tuple(f"{role}_{p}" for p in m02.MOLECULAR_PREFIXES))]
        absent = [j for j, row in enumerate(row_values) if int(row[f"{role}_Absent"]) == 1]
        assert np.isnan(block[np.ix_(absent, molecular)]).all(), (task, role, "absent role has features")


def build():
    ledger = legacy.unique_index(legacy.read(LEDGER), "Record_ID", "Task")
    old = legacy.unique_index(legacy.read(M02 / m02.accepted.FEATURE_FILE), "Record_ID", "Task")
    frozen = features.indexed(FROZEN)
    membership = features.indexed(GROUPS)
    assert len(frozen) == len(membership) == 599 and len(old) == len(ledger) == 7188
    assert {*old} == {*ledger} and all(membership[row["Record_ID"]]["Group_B_ID"] == row["Group_B_ID"]
                                     for row in ledger.values())
    rows, extra_chemistry = build_values(ledger, frozen, old, material_contract())
    chemistry = get_chemistry(old, extra_chemistry, frozen, rows)
    arrays, tasks, coverage = {}, {}, []
    for task in legacy.TASKS:
        # Determine exported row order from the frozen 599-record database, independent of any fold.
        selected = [rows[rid, task] for rid in frozen if (rid, task) in rows]
        keys = [row["Record_ID"] for row in selected]
        arms = make_arms(task)
        columns = list(dict.fromkeys(c for arm in arms.values() for c in arm["columns"]))
        values = m02.revised_matrix(selected, columns, chemistry)
        indices = {"main": [i for i, rid in enumerate(keys) if ledger[rid, task]["Main_Admission"] == "Yes"],
                   "preknown_baseline": [i for i, row in enumerate(selected) if row["Verified_Preknown_Baseline"] is not None],
                   "vetted_BDE": [i for i, row in enumerate(selected) if legacy.numeric(row["BDE_Aux_kJ_mol"]) is not None]}
        if task == "UL94_V0":
            indices["ul94_extended"] = [i for i, rid in enumerate(keys)
                                        if ledger[rid, task]["UL94_Extended_Admission"] == "Yes"
                                        or ledger[rid, task]["Main_Admission"] == "Yes"]
        meta = {"Record_ID": keys, "Group_B_ID": [ledger[r, task]["Group_B_ID"] for r in keys],
                "Target": [legacy.numeric(ledger[r, task]["Admitted_Value"]) for r in keys],
                "Columns": columns, "Arms": arms, "Row_Indexes": indices, "Shape": list(values.shape)}
        validate_matrix(task, values, meta, selected)
        arrays[task], tasks[task] = values, meta
        coverage.append(dict(Task=task, Stored_Rows=len(keys), Main_Rows=len(indices["main"]),
                             UL94_Extended_Rows=len(indices.get("ul94_extended", [])),
                             Pred_B_Paired_Rows=len(indices["preknown_baseline"]), BDE_Paired_Rows=len(indices["vetted_BDE"]),
                             Numeric_Columns=len(columns), Known_Thickness=sum(row["Thickness_mm"] is not None for row in selected),
                             Known_Heat_Flux=sum(row["Heat_Flux_kW_m2"] is not None for row in selected),
                             Known_Ideal_Elemental_Composition=sum(int(row["FR_Element_Profile_Unknown"]) == 0 for row in selected),
                             Known_Main_Structures=sum(bool(row["Main_Key"]) for row in selected),
                             Known_Co_Structures=sum(bool(row["Co_Key"]) for row in selected),
                             Known_Curing_Structures=sum(bool(row["Curing_Key"]) for row in selected)))
    schema = {
        "Representation": "Deterministic numeric per-task union blocks. Arm row indexes and column names select exact raw features.",
        "Missing": "NaN denotes missing or inactive values; material role/condition flags distinguish true absence and unknowns.",
        "Sources": {"ReusablePhysicalInputs": "Prior audited record-level chemistry, effective loading, preparation and curing",
                    "Role_Source": "V6_Final_User_Approved_Data/Domain_Material_Feature_Contract.csv",
                    "Conditions_Source": "Final task Conditions_JSON; no unknowns are filled",
                    "Theoretical_Elements": "Canonical encoded active chemistry times audited shares and nonvolatile fraction; no measured elements",
                    "TEBA": "Separate reactive whole-resin fraction. Additive loading physically zero and not applicable",
                    "NPPh3": "Actual co-slot structure, main slot absent, no nominal DOPO BDE or interaction",
                    "ProvenanceFile": ROW_VALUES.name},
        "Fit": "No learned transformation or target-derived inputs. Future data-dependent fit inside independent training folds only.",
        "Arm_Pairing": "Conditions-only, Molecular-only and Combined share the exact main roster and fold memberships. Pred-B and paired A share the vetted control stratum. BDE arms share the vetted applicable stratum.",
        "RDKit_Version": legacy.rdBase.rdkitVersion, "Tasks": tasks}
    assert sum(len(meta["Row_Indexes"]["main"]) for meta in tasks.values()) == 4186
    with MATRICES.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    m02.write_json(MANIFEST, schema, indent=None)
    legacy.write(ROW_VALUES, list(rows.values()))
    legacy.write(COVERAGE, coverage)
    with np.load(MATRICES, allow_pickle=False) as archive:
        assert all(np.array_equal(archive[t], x, equal_nan=True) for t, x in arrays.items())
    assert m02.read_json(MANIFEST) == json.loads(json.dumps(schema))
    print(json.dumps({"Main_Keys": 4186, "Numeric_Rows": len(rows), "PredB": sum(
        len(x["Row_Indexes"]["preknown_baseline"]) for x in tasks.values()), "UL_Extended": len(
        tasks["UL94_V0"]["Row_Indexes"]["ul94_extended"])}))


if __name__ == "__main__":
    build()

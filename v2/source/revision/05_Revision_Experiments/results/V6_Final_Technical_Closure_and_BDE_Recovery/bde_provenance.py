"""Read-only source/identity checks for the archived BDE data. No model loading or fitting."""
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

from rdkit import Chem, RDLogger


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FROZEN = "revision/05_Revision_Experiments/results/V6_Final_Frozen_Modeling_Data"
RAW = "07_BDE/data/BDE.csv"
SUBSET = "07_BDE/data/BDE_pc_pn.csv"
EXCLUDED = "07_BDE/data/BDE_excluded.csv"
HISTORICAL = "data/DOPO_EP_new_with_BDE.csv"
MANUSCRIPT = "revision/01_Submitted_Manuscript/ACS提交/Manuscript.document"
SI = "revision/01_Submitted_Manuscript/ACS提交/Supplementary Information.document"
SUPPORTED = {"P-C", "P-N"}
YES = {True: "Yes", False: "No"}


def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write(name, rows):
    rows = list(rows)
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as target:
        w = csv.DictWriter(target, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(path):
    with (ROOT / path).open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def hash_smiles(value):
    return sha256(value.encode()).hexdigest() if value else ""


def index(rows, *fields):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        assert key not in result, key
        result[key] = row
    return result


def number(value):
    try:
        val = float(value)
        return val if isfinite(val) else None
    except (ValueError, TypeError):
        return None


def json_compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


@lru_cache(maxsize=None)
def canonical(value):
    molecule = Chem.MolFromSmiles(value) if value and "*" not in value else None
    return Chem.MolToSmiles(molecule, isomericSmiles=True) if molecule is not None else ""


def bond_type(value):
    return value.strip().upper().replace("_", "-")


def neighbors(atom, excluded):
    return sorted((a.GetSymbol(), str(atom.GetOwningMol().GetBondBetweenAtoms(atom.GetIdx(), a.GetIdx()).GetBondType()))
                  for a in atom.GetNeighbors() if a.GetIdx() != excluded)


@lru_cache(maxsize=None)
def graph_bonds(smiles, kind):
    """Candidates indexed in the RDKit canonical graph, never in a quantum chemistry input."""
    if not smiles or kind not in {"P-C", "P-N", "P-O", "P-S", "P-H"}:
        return (), ()
    mol = Chem.MolFromSmiles(smiles)
    x_symbol = kind[-1]
    if x_symbol == "H":
        mol = Chem.AddHs(mol)
    hits = []
    for b in mol.GetBonds():
        begin, end = b.GetBeginAtom(), b.GetEndAtom()
        if {begin.GetSymbol(), end.GetSymbol()} != {"P", x_symbol}:
            continue
        p, x = (begin, end) if begin.GetSymbol() == "P" else (end, begin)
        marked = Chem.Mol(mol)
        for atom in marked.GetAtoms():
            atom.SetAtomMapNum(0)
        marked.GetAtomWithIdx(p.GetIdx()).SetAtomMapNum(1)
        marked.GetAtomWithIdx(x.GetIdx()).SetAtomMapNum(2)
        env = {
            "p": p.GetIdx(), "x": x.GetIdx(), "bond": b.GetIdx(),
            "x_element": x.GetSymbol(), "x_aromatic": x.GetIsAromatic(),
            "x_hybridization": str(x.GetHybridization()), "x_charge": x.GetFormalCharge(),
            "p_charge": p.GetFormalCharge(), "ring": b.IsInRing(),
            "bond_order": b.GetBondTypeAsDouble(),
            "p_neighbors": neighbors(p, x.GetIdx()), "x_neighbors": neighbors(x, p.GetIdx()),
            "environment_id": hash_smiles(Chem.MolToSmiles(marked, isomericSmiles=True))[:16],
        }
        hits.append(env)
    return tuple(hits), tuple(x for x in hits if not x["ring"] and not x["x_aromatic"])


def archived_bonds(row, all_bonds, outer_bonds):
    reason = row["Classification_Reason"]
    if reason.startswith("selected_nonaromatic_nonring_external_P-C"):
        return outer_bonds, "Classification_Reason:nonaromatic_nonring_external"
    if reason.startswith("selected_nonring_external_P-C"):
        return tuple(b for b in all_bonds if not b["ring"]), "Classification_Reason:nonring_external"
    return all_bonds, "Classification_Reason:all_or_unresolved"


def seed_inventory():
    scans = [
        (RAW, 243, "Original molecule-level DFT-derived table; BDE(kJ/mol) verbatim"),
        (SUBSET, 239, "239-member P-C/P-N standalone model dataset"),
        (EXCLUDED, 4, "Four excluded molecule rows (P-O/P-S/P-H)"),
        ("07_BDE/BDE.py", "", "Code for BDE machine learning and formulation merge"),
        ("07_BDE/BDE_opt.py", "", "Historical optional optimizer; not invoked"),
        ("07_BDE/run_BDE.py", "", "Historical BDE model entry point; not invoked"),
        ("07_BDE/README.md", "", "Model/ablation policy; no quantum calculation level"),
        ("07_BDE/template/predict.csv", "", "Historical prediction-request template, not DFT input"),
        ("data/DOPO_EP_new.csv", 599, "Base formulation-level table"),
        (HISTORICAL, 599, "360 original, 86 ML-filled, 153 missing final values"),
        (MANUSCRIPT, "", "§2.6 / XML paragraph 36: standardized kJ/mol, gas-phase homolysis where supported; no software, functional or basis set"),
        (SI, "", "Table S4 / Fig. S7; model diagnostics, no calculation-level details verified"),
        (f"{FROZEN}/data_v6_final_frozen.csv", 599, "Frozen formulation denominator and approved SMILES"),
        (f"{FROZEN}/V6_Final_Task_Feature_Values.csv", 4204, "Partitioned into 4186 formal and 18 UL94 extension keys"),
        (f"{FROZEN}/V6_Final_Task_Eligibility.csv", 7188, "Formal task roster with Main_Admission"),
        (f"{FROZEN}/Group_B_Final_Membership.csv", 599, "Frozen groups and special material domains"),
    ]
    for file in ("submission_files/DOPO_EP_ML_Research_Data_V1_FINAL.zip", "export/DOPO_EP_ML_Research_Data_V1.zip"):
        with ZipFile(ROOT / file) as archive:
            names = archive.namelist()
        extensions = {".gjf", ".com", ".inp", ".out", ".log", ".fchk", ".chk", ".gbw", ".xyz"}
        quantum = sum(Path(name).suffix.lower() in extensions for name in names)
        assert quantum == 0, file
        scans.append((file, len(names), f"Names-only archive index: {quantum} candidate raw input/output/coordinate members"))
    rows = [dict(Asset=path, Rows_Or_Members=rows, SHA256=digest(path),
                 Bytes=(ROOT / path).stat().st_size, Status="Confirmed_Compliant", Evidence=note)
            for path, rows, note in scans]
    rows += [
        dict(Asset="Quantum calculation input/output, energy extracts and mapped coordinates",
             Rows_Or_Members=0, SHA256="", Bytes="", Status="Missing_Evidence",
             Evidence="Scoped current workspace extension/name inventory and submitted export indices yielded no such asset; does not show files are absent from the researcher's archive"),
        dict(Asset="Calculation origin as confirmed by researcher", Rows_Or_Members="", SHA256="",
             Bytes="", Status="Confirmed_Compliant",
             Evidence="User section 2: autonomous DFT, separate from 130 literature sources; no software, functional, basis, energy correction or bond index assumed"),
    ]
    write("BDE01_Original_DFT_Data_Inventory.csv", rows)


def record_mapping(raw, formulation, frozen, membership, features):
    by_structure = index(raw, "Canonical_SMILES", "Bond_Type_norm")
    frozen_rows = index(frozen, "Record_ID")
    group_rows = index(membership, "Record_ID")
    loi = index((r for r in features if r["Task"] == "LOI"), "Record_ID")
    links = defaultdict(list)
    rows = []
    for rid, source_row in index(formulation, "Record_ID").items():
        record_id, = rid
        fixed, assigned, feature = frozen_rows[rid], group_rows[rid], loi[rid]
        source = source_row["FR_main_BDE_source"]
        status = feature["BDE_Aux_Status"]
        old_smiles = canonical(source_row["SMILES_main"])
        expected = feature["Main_Key"]
        possibilities = (
            ("Frozen_Database", canonical(fixed["SMILES_main"])),
            ("Approved_Domain", canonical(assigned["Actual_Material_SMILES"])),
            ("Historical_Formulation", old_smiles),
        )
        actual_source, actual = next(((label, smi) for label, smi in possibilities
                                      if expected and hash_smiles(smi) == expected), ("", ""))
        actual_ok = bool(actual) and actual == old_smiles and feature["Main_Present"] == "1"
        assert not expected or actual, record_id
        kind = bond_type(source_row["BDE_Type"])
        orig = number(source_row["FR_main_BDE_KJ/mol"])
        kcal = number(source_row["FR_main_BDE_Kcal/mol"])
        final = number(source_row["FR_main_BDE_final_kJ_mol"])
        prediction = number(source_row["FR_main_BDE_pred_kJ_mol"])
        predicted_final = final if source == "predicted_by_BDE.py" else None
        if source == "predicted_by_BDE.py":
            assert prediction == final, record_id
        base = by_structure.get((old_smiles, kind))
        reference = number(base["BDE(kJ/mol)"]) if base else None
        archive_match = base is not None and reference == orig
        dry_bonds, outer_bonds = graph_bonds(actual, kind)
        eligible_structure = actual_ok and kind in SUPPORTED and bool(dry_bonds)
        structural_original = archive_match and eligible_structure and status == "Historical_Bond_Locator_Method_Or_Vetting_Missing"
        structural_prediction = (eligible_structure and status == "Historical_Prediction_Not_Frozen_For_V6"
                                 and canonical(source_row["pred_Canonical_SMILES"]) == actual
                                 and predicted_final is not None and predicted_final > 0)
        if base:
            links[base["ID"]].append((record_id, "Original_Exact_value" if archive_match
                else "Original_Value_Conflict" if orig is not None else "ML_Structure_Overlap" if predicted_final is not None
                else "Structure_Type_Only"))
        if status in {"Actual_Neat_Zero", "ActualRole_BDE_Not_Applicable", "Inapplicable_Main_Absent_Or_Unknown"}:
            origin = "Not_Applicable"
            reason = {"Actual_Neat_Zero": "True neat epoxy; legacy main label is nominal",
                      "ActualRole_BDE_Not_Applicable": "Frozen special material role excludes this descriptor",
                      "Inapplicable_Main_Absent_Or_Unknown": "Actual eligible main role/structure cannot be established"}[status]
            if status == "Inapplicable_Main_Absent_Or_Unknown" and feature["Main_Present"] == "1":
                origin = "Unresolved"
        elif source == "missing":
            origin, reason = "Missing", "No final numeric BDE source"
        elif source == "predicted_by_BDE.py":
            origin = "ML_Predicted"
            reason = ("Model version and target calculation bond need review; archive prediction is not V6-frozen"
                      if structural_prediction else "Frozen actual identity or P-C/P-N graph support not confirmed")
        elif not base:
            origin, reason = "Unresolved", "No exact canonical structure and bond-type match in original BDE.csv"
        elif not archive_match:
            origin = "Unresolved"
            reason = "Structure and bond type match BDE.csv, but formulation kJ/mol and source kJ/mol disagree"
        else:
            origin = "DFT_Direct"
            reason = ("Exact archival DFT-derived table match; calculation provenance and original atom locator not verified"
                      if structural_original else "Same archived DFT value, but outside current actual-role P-C/P-N scope")
        rows.append(dict(
            Record_ID=record_id, Provenance_Class=origin, Original_Value=orig,
            Historical_Predicted_Value=predicted_final, Canonical_SMILES=actual, Bond_Type=kind,
            Direct_Candidate_Eligible="No", Prediction_Candidate_Eligible="No", Eligibility_Reason=reason,
            Direct_Structural_Value_Match=YES[structural_original], Prediction_Structural_Screen=YES[structural_prediction],
            Historical_Canonical_SMILES=old_smiles, Actual_Main_Structure_Source=actual_source,
            Frozen_Main_Key=expected, Actual_Main_Role=("Present" if feature["Main_Present"] == "1" else
                                                       "Absent" if feature["Main_Absent"] == "1" else "Unknown"),
            Actual_Main_Structure_Status=("Verified_Key" if actual else "Present_Structure_Unknown"
                                          if feature["Main_Present"] == "1" else "No_Actual_Main_Key"),
            Actual_Main_Structure_Match=YES[actual_ok], Group_B_ID=assigned["Group_B_ID"],
            Material_Domain=assigned["Material_Domain"], Frozen_Status=status, Original_Unit="kJ/mol" if orig is not None else "",
            Original_kcal_mol=kcal, kJ_minus_kcal_x4p184=round(orig-kcal*4.184, 4) if orig is not None and kcal is not None else None,
            Historical_Unit_Roundtrip=("Beyond independent 0.1-unit rounding bound"
                                      if orig is not None and kcal is not None and abs(orig-kcal*4.184) > 0.25920001
                                      else "Within independent 0.1-unit rounding bound" if orig is not None and kcal is not None else ""),
            Historical_Final_kJ_mol=final, All_Historical_Model_Prediction_kJ_mol=prediction,
            Historical_Source_Label=source, Standalone_BDE_ID=base["ID"] if base else "",
            Standalone_DFT_Table_kJ_mol=reference, Archive_Value_Match=YES[archive_match],
            Same_Structure_Type_In_Standalone_Table=YES[base is not None],
            Original_Calculation_Target_Atom_Locator="", All_P_X_Graph_Bond_Count=len(dry_bonds),
            Nonring_Nonaromatic_X_Bond_Count=len(outer_bonds),
            Historical_Prediction_Uncertainty_kJ_mol=source_row["FR_main_BDE_pred_std_kJ_mol"] if predicted_final is not None else "",
            Historical_Prediction_Confidence_Note=source_row["FR_main_BDE_confidence_note"] if predicted_final is not None else "",
            Historical_Prediction_Std_Is_Calibrated="Not verified" if predicted_final is not None else "",
            Historical_Prediction_Model=source_row["FR_main_BDE_model_name"] if predicted_final is not None else "",
            Audit_Status=("Not_Applicable" if origin == "Not_Applicable" else "Confirmed_Issue" if
                          orig is not None and base and not archive_match else "Missing_Evidence"),
            Evidence=f"{HISTORICAL}:Record_ID,FR_main_BDE_* | {RAW}:ID,BDE(kJ/mol) | {FROZEN}/V6_Final_Task_Feature_Values.csv:LOI,Main_Key,BDE_Aux_Status"
        ))
    result = sorted(rows, key=lambda r: r["Record_ID"])
    assert len(result) == 599
    write("BDE03_Record_BDE_Mapping.csv", result)
    return result, links


def registry(raw, links, model_ids, mapped):
    source, identities = [], []
    mapped_by_id = index(mapped, "Record_ID")
    for pos, row in enumerate(raw, start=2):
        ident, smiles = row["ID"], row["Canonical_SMILES"]
        assert canonical(row["Smiles"]) == smiles, ident
        kind = row["Bond_Type_norm"]
        all_bonds, nonring = graph_bonds(smiles, kind)
        candidate_bonds, filter_rule = archived_bonds(row, all_bonds, nonring)
        symmetries = len({b["environment_id"] for b in candidate_bonds})
        linked = links[ident]
        actual_statuses = sorted({mapped_by_id[rid,]["Actual_Main_Role"] for rid, _ in linked})
        orig = row["BDE(kJ/mol)"]
        evidence = f"{RAW}:CSV row {pos},ID {ident} | {MANUSCRIPT}:§2.6"
        source.append(dict(BDE_ID=ident, Source_Type="DFT_Direct", DFT_Direct="Yes", ML_Predicted="No",
                           Origin_Corroboration="Researcher confirmation and historical BDE dataset",
                           Source_Path=evidence, Original_BDE=orig,
                           Original_Unit="kJ/mol (archived table; raw software output unit unavailable)",
                           Standardized_kJ_mol=orig, Computed_Observable="Gas-phase homolysis where source definition supports it; per-calculation observable unverified",
                           DFT_Method="", Software_Version="", Functional="", Basis_Set="", Solvent_Model="",
                           Geometry_Optimization="", Frequency_And_Thermal_Correction="", Temperature="",
                           Fragment_Charge_And_Multiplicity="", Energy_Output_Reference="", Atom_Map_Reference="",
                           Prediction_Uncertainty="Not_Applicable", Independent_PC_PN_Training_Member=YES[ident in model_ids],
                           Canonical_SMILES=smiles, Bond_Type=kind, Prediction_Model="", Prediction_Value_Variants_JSON="",
                           Linked_Formulation_Record_IDs=";".join(rid for rid, _ in linked),
                           Actual_Main_Role_States_Of_Linked_Formulations=";".join(actual_statuses),
                           Structure_Mapping_Check="Exact canonical match on the archived source; compare formulation status and value individually",
                           Calculation_Reproducibility="Missing_Evidence",
                           Current_Feature_Admission="Held until original workflow and bond mapping are verified"))
        identities.append(dict(BDE_ID=ident, Original_SMILES=row["Smiles"], Canonical_SMILES=smiles,
                               Original_Bond_Type=row["Bond_Type"], Normalized_Bond_Type=kind,
                               Historical_Target_Label=row["Target_Bond_Label_clean"], Historical_Target_Subtype=row["Target_Bond_Subtype"],
                               Historical_Target_X_Atom_Class=row["Target_X_atom_class"],
                               Historical_Target_Bond_Count=row["Target_Bond_Count"],
                               Historical_Potential_PX_Bond_Count=row["Potential_PX_Bond_Count"],
                               Graph_All_PX_Count=len(all_bonds), Graph_Candidate_Bond_Count=len(candidate_bonds),
                               Graph_Environment_Class_Count=symmetries, Graph_Filter_Rule=filter_rule,
                               Historical_Target_Count_Agrees_With_Graph=YES[str(len(candidate_bonds)) == row["Target_Bond_Count"]],
                               Historical_Total_Count_Agrees_With_Graph=YES[str(len(all_bonds)) == row["Potential_PX_Bond_Count"]],
                               Graph_All_PX_End_Atoms_And_Environments=json_compact(all_bonds),
                               Graph_Candidate_Bonds=json_compact([b["bond"] for b in candidate_bonds]),
                               Index_Convention="Zero-based RDKit canonical-SMILES atom/bond indices; P-H uses explicit H",
                               Original_DFT_Atom_Indices="", Locator_Status="Missing calculation-specific atom map",
                               Locator_Ambiguity=("Multiple graph environments" if symmetries > 1 else
                                                  "One graph environment; calculation not located" if symmetries == 1 else "No matching graph candidate"),
                               Linked_Record_IDs_And_Relation=json_compact(linked),
                               Actual_Role_Reference="BDE03_Record_BDE_Mapping.csv, joined by Record_ID",
                               Historical_Classifier_Reason=row["Classification_Reason"], Source=evidence,
                               Strict_Eligibility="No", Audit_Status="Missing_Evidence"))
    predicted = defaultdict(list)
    for row in mapped:
        if row["Historical_Predicted_Value"] is not None:
            key = (row["Historical_Canonical_SMILES"], row["Bond_Type"], row["Historical_Prediction_Model"])
            predicted[key].append(row)
    for (smiles, kind, model), formulations in sorted(predicted.items()):
        variants = sorted({row["Historical_Predicted_Value"] for row in formulations})
        pred = variants[0] if variants[-1] - variants[0] <= 1e-10 else ""
        uncertainty = {row["Historical_Prediction_Uncertainty_kJ_mol"] for row in formulations}
        roles = {row["Actual_Main_Role"] for row in formulations}
        source.append({**dict.fromkeys(source[0], ""),
                       "BDE_ID": "", "Source_Type": "ML_Predicted", "DFT_Direct": "No", "ML_Predicted": "Yes",
                       "Origin_Corroboration": "Historical formulation prediction fields",
                       "Source_Path": f"{HISTORICAL}:FR_main_BDE_source,FR_main_BDE_pred_kJ_mol",
                       "Original_BDE": pred, "Original_Unit": "kJ/mol (prediction)",
                       "Standardized_kJ_mol": pred, "Computed_Observable": "Archived ML estimate of bond dissociation energy",
                       "Prediction_Uncertainty": ";".join(sorted(uncertainty)),
                       "Independent_PC_PN_Training_Member": "Not_Applicable; see exact structure/type overlap in formulation map",
                       "Canonical_SMILES": smiles, "Bond_Type": kind, "Prediction_Model": model,
                       "Prediction_Value_Variants_JSON": json_compact(variants),
                       "Linked_Formulation_Record_IDs": ";".join(row["Record_ID"] for row in formulations),
                       "Actual_Main_Role_States_Of_Linked_Formulations": ";".join(sorted(roles)),
                       "Structure_Mapping_Check": "Archived model structure; verify distinct actual roles in formulation map",
                       "Calculation_Reproducibility": "Not_Applicable; ML-derived",
                       "Current_Feature_Admission": "Held until model and bond-target contract are approved"})
    write("BDE02_Calculation_Provenance_Registry.csv", source)
    write("BDE02_Molecule_Bond_Identity_Registry.csv", identities)
    return identities


def frozen_coverage(features, eligible, record_rows):
    exact = index(eligible, "Record_ID", "Task")
    stored = index(features, "Record_ID", "Task")
    keys = {key for key, row in exact.items() if row["Main_Admission"] == "Yes"}
    extended_only = set(stored) - keys
    assert len(keys) == 4186 and len(extended_only) == 18 and keys.issubset(stored)
    assert all(exact[key]["UL94_Extended_Admission"] == "Yes" and key[1] == "UL94_V0" for key in extended_only)
    cause = {
        "Historical_Bond_Locator_Method_Or_Vetting_Missing": (
            2455, "v6_features.py:297–304; final_features.py:253",
            "Legacy original values never assert an experimental measurement. Value_State=Evidence_Valid, audit reference, exact kJ/mol and declared PreExperiment_Matched_P_C_Or_P_N all required; archived DFT provenance and target atom locator were not registered."),
        "Historical_Prediction_Not_Frozen_For_V6": (
            634, "v6_features.py:287–289",
            "Historical ML flag rejected before graph match; BDE model version/evaluation and matched candidate site still need separate admission."),
        "Structure_Or_Bond_Type_Mismatch": (
            152, "v6_features.py:276–280,294–296",
            "Branch covers canonical mismatch, excluded type, or absent graph bond. Here the 24 actual main structures match their archived values and are all out-of-scope P-H/P-O/P-S; this bucket does not evidence a structure mismatch."),
        "Missing_Source_Value": (
            166, "v6_features.py:290–293",
            "No finite positive original source kJ/mol. No substitute or zero fill."),
        "Actual_Neat_Zero": (
            739, "frozen_features.py:148–157",
            "Final roles mask the nominal legacy label and BDE for true neat epoxy."),
        "Inapplicable_Main_Absent_Or_Unknown": (
            25, "v6_features.py:282–284",
            "Actual main not present or no usable main structure."),
        "ActualRole_BDE_Not_Applicable": (
            15, "frozen_features.py:40–65,142–147",
            "Final special material-domain role override supersedes the inherited BDE state."),
    }
    actual = Counter(stored[key]["BDE_Aux_Status"] for key in keys)
    excluded = Counter(stored[key]["BDE_Aux_Status"] for key in extended_only)
    lookup = index(record_rows, "Record_ID")
    assert actual == Counter({status: n for status, (n, _, _) in cause.items()})
    assert all(number(stored[key]["BDE_Aux_kJ_mol"]) is None for key in stored)
    rows = []
    for status, (expected, code, details) in cause.items():
        subset = [k for k in keys if stored[k]["BDE_Aux_Status"] == status]
        joined = [lookup[(rid,)] for rid, _ in subset]
        by_bond = Counter(r["Bond_Type"] for r in joined)
        rows.append(dict(
            Frozen_Status=status, Expected_Formal_Task_Keys=expected, Actual_Formal_Task_Keys=actual[status],
            Unique_Formulations=len({rid for rid, _ in subset}), Extended_UL94_Only_Task_Keys=excluded[status],
            Task_Counts_JSON=json_compact(dict(Counter(task for _, task in subset))),
            Historical_Bond_Type_Counts_JSON=json_compact(dict(by_bond)),
            Main_Identity_Matched_Task_Keys=sum(r["Actual_Main_Structure_Match"] == "Yes" for r in joined),
            Structure_Type_Value_Roundtrip_Task_Keys=sum(r["Direct_Structural_Value_Match"] == "Yes" for r in joined),
            Prediction_Structural_Screen_Task_Keys=sum(r["Prediction_Structural_Screen"] == "Yes" for r in joined),
            Frozen_Numeric_BDE_Values=0, Actual_Code=code, Explanation=details,
            Source=f"{FROZEN}/V6_Final_Task_Feature_Values.csv × V6_Final_Task_Eligibility.csv, Record_ID+Task",
            Status="Not_Applicable" if status in {"Actual_Neat_Zero", "ActualRole_BDE_Not_Applicable",
                                                  "Structure_Or_Bond_Type_Mismatch"} else "Pending_Authorization"
            if status == "Historical_Prediction_Not_Frozen_For_V6" else "Missing_Evidence"
        ))
    write("BDE03_Zero_Coverage_Root_Cause.csv", rows)


def contracts_and_requests(mapped, identities):
    contract_rows = [
        ("Source classification", "DFT_Direct records match the DFT-derived table or calculation record; ML_Predicted is a separate origin; Not_Applicable, Missing and Unresolved are explicit. Provenance classification and V6 numeric eligibility are independent.", "User section 2 | 07_BDE/BDE.py:2340–2353"),
        ("Unit", "Prefer explicitly labeled source kJ/mol. A source documented in kcal/mol converts by ×4.184 with raw units/value preserved. No magnitude-based guessing or output rounding used to excuse conflicting kJ/mol values.", "07_BDE/data/BDE.csv:BDE(kJ/mol) | data/DOPO_EP_new_with_BDE.csv:BDE fields | manuscript §2.6"),
        ("Actual material role", "Require canonical exact frozen actual main identity with a positive material role, not only a historical series label. Unknown, absent and true Neat EP carry a missing numeric value and a separate status.", "frozen_features.py:40–65,142–157 | final_features.py:253"),
        ("Current bond scope", "P-C and P-N are current feature scope. Confirm an explicitly mapped atom pair and equivalent representation under canonicalization; graph candidates or symmetry classes alone do not assert the historical cleaved bond.", "07_BDE/data/BDE.csv | v6_features.py:276–305"),
        ("Calculation record", "Require a trace to the calculation register or native output, correct parent and fragments or bond locator, recorded level of theory/observable, original value and units. Larger gaps keep candidates held.", "BDE02_Calculation_Provenance_Registry.csv and BDE02_Molecule_Bond_Identity_Registry.csv"),
        ("Historical ML values", "Require immutable model/source and atom-site request, correct role, P-C/P-N type, uncertainty provenance plus applicability domain; document training overlap and prediction scenario. Reuse needs separate V6 approval; never relabel predictions as DFT_Direct.", "07_BDE/BDE.py:2276–2353 | v6_features.py:287–289"),
        ("Atom position versus graph", "Report full canonical graph positions and environments as audit fields. Multiple inequivalent positions require actual molecular/fragment mapping. For equivalent sites document the original calculation rule before adoption.", "BDE02_Molecule_Bond_Identity_Registry.csv"),
        ("Validation independence", "Keep without BDE as whole-cohort reference. Same valid subset, targets, frozen group folds, prediction scenario and budget on both paired sides. No training in this audit.", "07_BDE/README.md | frozen_features.py:76–99,224–245"),
    ]
    write("BDE03_Eligibility_Contract.csv", [dict(Contract_Clause=k, Required_Check=v, Evidence=e)
                                         for k, v, e in contract_rows])
    conflicts = [r for r in mapped if r["Audit_Status"] == "Confirmed_Issue"]
    hold = [r for r in mapped if r["Provenance_Class"] == "Unresolved" and not r["Standalone_BDE_ID"]
            and r["Historical_Source_Label"] == "measured_or_original"]
    multiply = [r["BDE_ID"] for r in identities if int(r["Graph_Environment_Class_Count"]) > 1]
    rounding = [r["Record_ID"] for r in mapped if r["Historical_Unit_Roundtrip"].startswith("Beyond")]
    requests = [
        ("BDE-SRC-01", "Missing_Evidence", "243 molecule entries",
         "Existing calculation manifest keyed by BDE_ID; parent and fragment input/output paths or archived hashes, molecular coordinates and atom indices, energy log/report, original units and BDE derivation. One indexed bundle is sufficient.",
         "Independently link to BDE.csv and reconstruct a small representative subset; prioritize downstream-linked rows"),
        ("BDE-SRC-02", "Missing_Evidence", "All direct-source calculations; existing common method documentation may cover many",
         "Method source listing software/version, functional/basis or composite level, phase/solvent, charge/multiplicity, ZPE/thermal/temperature treatment, and whether value is dissociation energy or enthalpy.",
         "Preserve one method record per level plus deviations; no new DFT run"),
        ("BDE-SRC-03", "Missing_Evidence", f"{len(multiply)} graph-multiple-environment BDE_IDs: {','.join(multiply)}",
         "Existing atom-numbered structure, atom-pair/fragment log or authoritative calculation site mapping. Graph enumeration alone does not identify the calculated site.",
         "Tie original atom numbers to canonical graph; retain alternatives and site aggregation where applicable"),
        ("BDE-SRC-04", "Confirmed_Issue", ";".join(r["Record_ID"] for r in conflicts),
         "DTA-1 archived BDE_ID 104 has 259.2 kJ/mol, formulation table has 275.3 kJ/mol. Provide original atom-pair mapping, calculation energy/protocol or documented calculation-version change for both.",
         "Keep both values without replacing; adjudicate actual reason for difference"),
        ("BDE-SRC-05", "Missing_Evidence", ";".join(r["Record_ID"] for r in hold),
         "DDSi-1 reported at 378.7 kJ/mol has no exact same canonical structure/type entry. Provide original calculation/BDE_ID and verify actual molecule representation.",
         "Retain historical formulation value without numeric V6 admission"),
        ("BDE-SRC-06", "Pending_Authorization", "86 final ML-filled formulations including 3 without an eligible actual main",
         "Original structure+bond request, standalone training and version evidence, per-value uncertainty semantics and applicability evidence; identify DFT-training overlaps and approve protocol before use.",
         "Review historical predictions separately and remove roles outside the applicable descriptor scope"),
        ("BDE-SRC-07", "Potential_Risk", ";".join(rounding),
         "Absolute difference exceeds 0.2592 kJ/mol under independent nearest-0.1 rounding of archived kcal/mol and kJ/mol fields. Max 0.3696 kJ/mol. Retain explicit kJ/mol source and request calculation export precision when documenting units.",
         "Do not silently reconvert or interpret as the separate DTA-1 source-value conflict"),
    ]
    write("BDE_Missing_Source_Requests.csv", [dict(Request_ID=i, Audit_Status=s, Affected_Scope=a,
                                                 Required_Existing_Asset=e, Targeted_Action=t)
                                              for i, s, a, e, t in requests])


def main():
    RDLogger.DisableLog("rdApp.*")
    raw, pc_pn, excluded = read(RAW), read(SUBSET), read(EXCLUDED)
    model_ids = {r["ID"] for r in pc_pn}
    assert len(index(raw, "ID")) == 243 and len(model_ids) == 239 and len(excluded) == 4
    assert Counter(r["Bond_Type_norm"] for r in pc_pn) == {"P-C": 229, "P-N": 10}
    assert set(model_ids) | {r["ID"] for r in excluded} == {r["ID"] for r in raw}
    assert not model_ids.intersection(r["ID"] for r in excluded)
    assert len(index(raw, "Canonical_SMILES")) == 243
    base, formulation, frozen = read("data/DOPO_EP_new.csv"), read(HISTORICAL), read(f"{FROZEN}/data_v6_final_frozen.csv")
    assert len(frozen) == len(formulation) == len(base) == 599
    assert {r["Record_ID"] for r in base} == {r["Record_ID"] for r in formulation} == {r["Record_ID"] for r in frozen}
    assert Counter(r["FR_main_BDE_source"] for r in formulation) == {
        "measured_or_original": 360, "predicted_by_BDE.py": 86, "missing": 153}
    for first, second in zip(base, formulation):
        assert first["Record_ID"] == second["Record_ID"]
        assert all(first[k] == second[k] for k in ("FR_main_BDE_KJ/mol", "FR_main_BDE_Kcal/mol", "SMILES_main", "BDE_Type"))
    membership = read(f"{FROZEN}/Group_B_Final_Membership.csv")
    features = read(f"{FROZEN}/V6_Final_Task_Feature_Values.csv")
    eligible = read(f"{FROZEN}/V6_Final_Task_Eligibility.csv")
    assert len(features) == 4204 and len(eligible) == 7188 and len(membership) == 599
    seed_inventory()
    mapped, links = record_mapping(raw, formulation, frozen, membership, features)
    identities = registry(raw, links, model_ids, mapped)
    frozen_coverage(features, eligible, mapped)
    contracts_and_requests(mapped, identities)
    print("Provenance classes:", dict(Counter(r["Provenance_Class"] for r in mapped)))
    print("Source/value roundtrips:", sum(r["Archive_Value_Match"] == "Yes" for r in mapped))
    print("Direct structural+value screen:", sum(r["Direct_Structural_Value_Match"] == "Yes" for r in mapped))
    print("Historical ML structural screen:", sum(r["Prediction_Structural_Screen"] == "Yes" for r in mapped))
    print("Historical graph target counts agree:", sum(r["Historical_Target_Count_Agrees_With_Graph"] == "Yes"
        for r in identities))
    print("Strict direct/ML eligible:", sum(r["Direct_Candidate_Eligible"] == "Yes" for r in mapped),
          sum(r["Prediction_Candidate_Eligible"] == "Yes" for r in mapped))


if __name__ == "__main__":
    main()

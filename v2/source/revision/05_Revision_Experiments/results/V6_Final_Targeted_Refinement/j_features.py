"""J2 deterministic operands and deployment blocks. No test targets enter the inputs."""
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
HISTORICAL = HERE.with_name("V6_Historical_Config_Nested_Optimization")
FROZEN = HERE.with_name("V6_Final_Frozen_Modeling_Data")
FROZEN_PHYSICAL = FROZEN / "V6_Final_Task_Feature_Values.csv"
HISTORICAL_BASELINE = HISTORICAL / "Historical_Baseline_Eligibility.csv"
ELEMENTS = ("P", "N", "S", "B", "Si")
FR_COLUMNS = ("J2_Loading_Square", "J2_Loading_Sqrt", *(
    f"J2_Theoretical_{elem}_{form}" for elem in ELEMENTS for form in ("Square", "Sqrt")))
CONE_COLUMNS = ("J2_Heat_Flux_Square", "J2_Thickness_Square")
BASE_COLUMNS = ("J2_Baseline_Available", "J2_Matched_Baseline", "J2_Baseline_Square",
                "J2_Baseline_Sqrt", "J2_Baseline_x_Loading", "J2_Baseline_x_Theoretical_P",
                "J2_Baseline_x_Dual_FR")
ALLOWED_TIERS = {"Strict_Preknown", "Historical_Conditional"}
CONE = {"PHRR", "THR", "Delta_PHRR", "Delta_THR"}
PREDICTION_COLUMNS = ("Task", "Record_ID")
TABLE_FILES = {"physical": "J2_Physical_Values.csv", "baseline": "J2_Baseline_Values.csv"}


def finite(value):
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def known_zero(row, name):
    return finite(row.get(name)) == 0.0


def loading_operand(row):
    value = finite(row.get("Loading_wtPct"))
    if (value is None or not 0 <= value <= 100 or not known_zero(row, "Loading_Unknown")
            or not known_zero(row, "Additive_Loading_Not_Applicable")):
        return None
    return value


def theoretical_operand(row, element):
    value = finite(row.get(f"FR_Theoretical_{element}_wtPct"))
    active_fr = any(finite(row.get(name)) == 1.0 for name in ("Main_Present", "Co_Present"))
    if value is None or not 0 <= value <= 100 or not active_fr or not known_zero(row, "FR_Element_Profile_Unknown"):
        return None
    return value


def condition_operand(row, field):
    value = finite(row.get(field))
    if row["Task"] not in CONE or not known_zero(row, f"{field}_Unknown") or value is None or value <= 0:
        return None
    return value


def dual_operand(row):
    value = finite(row.get("Dual_FR_Present"))
    if value not in {0.0, 1.0} or not known_zero(row, "Dual_FR_Presence_Unknown"):
        return None
    return value


def squared(value):
    return value ** 2 if value is not None else None


def sqrt(value):
    return math.sqrt(value) if value is not None else None


def product(a, b):
    return a * b if a is not None and b is not None else None


def physical_row(row):
    """Only deterministic powers of already-legal physical inputs."""
    loading = loading_operand(row)
    ans = dict(J2_Loading_Square=squared(loading), J2_Loading_Sqrt=sqrt(loading))
    for elem in ELEMENTS:
        actual = theoretical_operand(row, elem)
        ans[f"J2_Theoretical_{elem}_Square"] = squared(actual)
        ans[f"J2_Theoretical_{elem}_Sqrt"] = sqrt(actual)
    ans["J2_Heat_Flux_Square"] = squared(condition_operand(row, "Heat_Flux_kW_m2"))
    ans["J2_Thickness_Square"] = squared(condition_operand(row, "Thickness_mm"))
    return ans


def baseline_row(row, prior):
    """Reuse approval and require a directly recorded, matching baseline operand."""
    recorded = finite(prior.get("Measured_Raw_Value"))
    approved = finite(prior.get("Baseline_Value"))
    eligible = (row["Task"] != "UL94_V0" and prior["Evidence_Stratum"] in ALLOWED_TIERS
                and prior["Role"] == "Modified" and not prior.get("Prior_Protocol_Differences")
                and prior.get("Baseline_Record_ID") != row["Record_ID"]
                and recorded is not None and approved is not None
                and math.isclose(approved, recorded, abs_tol=1e-9, rel_tol=1e-9))
    value = approved if eligible else None
    return {
        "J2_Baseline_Available": int(eligible),
        "J2_Matched_Baseline": value,
        "J2_Baseline_Square": squared(value),
        "J2_Baseline_Sqrt": sqrt(abs(value) + 1e-6) if value is not None else None,
        "J2_Baseline_x_Loading": product(value, loading_operand(row)),
        "J2_Baseline_x_Theoretical_P": product(value, theoretical_operand(row, "P")),
        "J2_Baseline_x_Dual_FR": product(value, dual_operand(row)),
    }


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def keyed(data):
    mapping = {(r["Task"], r["Record_ID"]): r for r in data}
    if len(mapping) != len(data):
        raise ValueError("Duplicate task/Record_ID in J2 inputs")
    return mapping


def write_csv(path, data):
    staging = path.with_suffix(".csv.tmp")
    with staging.open("w", encoding="utf-8-sig", newline="") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        csv_writer.writeheader()
        csv_writer.writerows(data)
    staging.replace(path)


def feature_definitions(physical, baseline):
    lookup = {
        "J2_Baseline_Available": ("Baseline", "1 if an approved matched baseline is known before prediction, otherwise 0",
                                  "Prior qualification ledger + directly recorded value", "All records"),
        "J2_Matched_Baseline": ("Baseline", "b", "Historical_Baseline_Eligibility.csv: Baseline_Value, Measured_Raw_Value",
                                "Approved non-Neat matching baseline available before prediction"),
        "J2_Baseline_Square": ("Baseline", "b^2", "pipeline_core.py:1079-1083 + accepted b", "Eligible b"),
        "J2_Baseline_Sqrt": ("Baseline", "sqrt(abs(b)+1e-6)", "pipeline_core.py:1079-1083 + accepted b", "Eligible b"),
        "J2_Baseline_x_Loading": ("Baseline", "b * Loading_wtPct", "pipeline_core.py:1175-1182 + certified Loading_wtPct",
                                  "Eligible b and known applicable additive loading, in wt%"),
        "J2_Baseline_x_Theoretical_P": ("Baseline", "b * FR_Theoretical_P_wtPct",
                                        "pipeline_core.py:1184-1192 + frozen structure-derived P",
                                        "Eligible b and active FR with known theoretical P, in wt%"),
        "J2_Baseline_x_Dual_FR": ("Baseline", "b * Dual_FR_Present",
                                  "pipeline_core.py:1194-1199 design; frozen actual two-FR presence replaces historical synergism",
                                  "Eligible b and unambiguous actual dual-FR state; real single-FR gives known zero"),
        "J2_Heat_Flux_Square": ("Physical", "Heat_Flux_kW_m2^2", "pipeline_core.py:1059-1064 + frozen measured flux",
                                "PHRR/THR or respective Delta and recorded positive measured flux"),
        "J2_Thickness_Square": ("Physical", "Thickness_mm^2", "Frozen endpoint-specific measured Thickness_mm",
                                "PHRR/THR or respective Delta and recorded positive measured thickness"),
    }
    for feature in FR_COLUMNS:
        is_loading = feature.startswith("J2_Loading")
        source = ("Loading_wtPct" if is_loading else "FR_Theoretical_" + feature.split("_")[2] + "_wtPct")
        formula = f"{source}^2" if feature.endswith("Square") else f"sqrt({source})"
        lookup[feature] = (
            "Physical", formula, "pipeline_core.py:901-906 + frozen applicable additive loading" if is_loading else
            "pipeline_core.py:1086-1100 + frozen structure-derived " + source,
            "Known applicable additive loading, including genuine zero" if is_loading else
            "Active FR with approved nonnegative composition",
        )
    data = []
    for feature in (*FR_COLUMNS, *CONE_COLUMNS, *BASE_COLUMNS):
        block, definition, source, when = lookup[feature]
        dataset = physical if block == "Physical" else baseline
        data.append({"Feature": feature, "Block": block, "Definition": definition, "Source": source,
                     "Applicable_When": when, "Nonmissing_Rows": sum(r[feature] is not None for r in dataset),
                     "Ranked_In_K": "No", "Fold_Processing": "Unscaled binary input; 1 or 0" if
                     feature == "J2_Baseline_Available" else
                     "Training-only observed-value variance and scaling; absent or missing input neutral after transform"})
    return data


def mapping_rows():
    entries = [
        ("EP_matrix_<endpoint>", "J2_Matched_Baseline", "Restored as a controlled block",
         "Use only finalized, independently measured comparable availability; no response/delta inversion", "1067-1083;1462-1537"),
        ("EP_matrix_<endpoint>_sq / _sqrt", "J2_Baseline_Square / J2_Baseline_Sqrt", "Restored",
         "Exact historical square and sqrt(abs(b)+1e-6) only when b is legitimate", "1079-1083"),
        ("Loading_x_EP_matrix", "J2_Baseline_x_Loading", "Restored",
         "Frozen known actual wt% and legitimate same-endpoint baseline", "1175-1182"),
        ("P_content_x_EP_matrix", "J2_Baseline_x_Theoretical_P", "Replaced with legal operand",
         "Frozen structure-derived P only, no unverified historical or post-outcome elements", "1184-1192"),
        ("Synergy_x_EP_matrix", "J2_Baseline_x_Dual_FR", "Replaced with observed material state",
         "Physical presence of both FR components, not historical synergy effect", "1194-1199"),
        ("Loading_total_FR and _sq / _sqrt", "Loading_wtPct; J2_Loading_Square / J2_Loading_Sqrt", "Main effect retained; powers added",
         "Known physically relevant addition; distinguish real zero, unknown and not-applicable", "900-906"),
        ("P/N/S/B/Si content and _sq / _sqrt", "FR_Theoretical_<element>_wtPct; J2_Theoretical_<element>_Square / _Sqrt",
         "Theoretical analogues", "Derived from actual known FR structures and mass fractions", "1085-1100"),
        ("Cone_flux and Cone_flux_sq", "Heat_Flux_kW_m2; J2_Heat_Flux_Square", "Restored nonlinear term",
         "Only positively observed flux in cone tasks, no imputation of physical operand", "1059-1064"),
        ("Cone_Thickness_mm", "Thickness_mm; J2_Thickness_Square", "Limited new nonlinear term",
         "Only positively observed thickness in cone tasks", "838-840;1465-1469"),
        ("Element loading products; P by curing; P by other element", "X_Additive_Loading_x_FR_*_Theoretical; X_P_Theory_x_Curing_*; FR_P_x_*_Theoretical",
         "Already covered in historic matrix view contract", "No duplicate interaction feature; scope preserved by frozen view", "1020-1041;1101-1173"),
        ("P log; ratio powers; loading-product higher powers; product-of-product",
         "Legal main-effect, mass and atomic ratio and interaction coverage retained", "Not in new block",
         "Further powers would expand beyond the smallest targeted physicochemical contrast", "1037-1051;1088-1100"),
        ("Legacy Synergy_flag / Synergy_type and unverified reported elements", "No new model input",
         "Excluded", "Unavailable outcome assignment and unaudited composition are never restored", "812;863-868;1054-1057"),
        ("Proof tier / DOI / source identity", "Audit strata only", "Excluded from J2 model inputs",
         "Evidence grade is not assumed to be available at deployment; only availability flag is used", "V6 historical baseline ledger"),
        ("EP type / SMILES / equivalent weight", "No new model input", "Absent in frozen columns",
         "No synthetic values or inferred bulk epoxy structures", "Frozen 66-field database"),
    ]
    return [dict(Submission_Feature=a, V6_J2_Feature=b, Status=c, Scientific_Gate=d,
                 Source="ML_DOPO_Project_Submitted_Repository/common/pipeline_core.py:" + e
                 if e[0].isdigit() else e) for a,b,c,d,e in entries]


def prepare_inputs():
    physical_source = keyed([r for r in rows(FROZEN_PHYSICAL) if r["Formal_Admission"] == "Yes"])
    eligible = keyed(rows(HISTORICAL_BASELINE))
    if len(eligible) != 4186 or eligible.keys() != physical_source.keys():
        raise ValueError("J2 inputs must cover exactly the approved 4,186 task-record keys")
    physical, baseline = [], []
    for task, rid in sorted(eligible):
        key = (task, rid)
        frozen, prior = physical_source[key], eligible[key]
        identity = {"Task": task, "Record_ID": rid}
        physical.append({**identity, **physical_row(frozen)})
        computed = baseline_row(frozen, prior)
        if bool(computed["J2_Baseline_Available"]) != (prior["Evidence_Stratum"] in ALLOWED_TIERS):
            raise ValueError(f"J2 and accepted baseline eligibility disagree at {key}")
        baseline.append({**identity, **computed})
    write_csv(HERE / TABLE_FILES["physical"], physical)
    write_csv(HERE / TABLE_FILES["baseline"], baseline)
    write_csv(HERE / "Feature_Definitions.csv", feature_definitions(physical, baseline))
    write_csv(HERE / "Feature_Mapping.csv", mapping_rows())
    tables = read_inputs()
    print(f"PASS J2 static inputs across {len(physical):,} frozen task keys and "
          f"{sum(r['J2_Baseline_Available'] for r in baseline):,} approved baseline observations", flush=True)
    return tables


def read_inputs():
    tables = {mode: pd.read_csv(HERE / name, encoding="utf-8-sig", dtype={"Task": str, "Record_ID": str}).set_index(
        list(PREDICTION_COLUMNS), verify_integrity=True) for mode,name in TABLE_FILES.items()}
    expected = {"physical": (*FR_COLUMNS, *CONE_COLUMNS), "baseline": BASE_COLUMNS}
    for name, data in tables.items():
        if tuple(data.columns) != expected[name] or len(data) != 4186 or np.isinf(data.to_numpy(dtype=float)).any():
            raise ValueError(f"Invalid J2 static table {name}")
    if set(tables["physical"].index) != set(tables["baseline"].index):
        raise ValueError("J2 static table key sets differ")
    base = tables["baseline"]
    available = base[BASE_COLUMNS[0]].eq(1.0)
    if not base[BASE_COLUMNS[0]].isin([0., 1.]).all() or not base[BASE_COLUMNS[1]].notna().equals(available):
        raise ValueError("Illegal J2 availability or raw value")
    if base.loc[~available, list(BASE_COLUMNS[1:])].notna().any().any():
        raise ValueError("Unapproved baseline-derived input is visible")
    return tables


def physical_frame(task, ids, j_tables):
    columns = (*FR_COLUMNS, *CONE_COLUMNS) if task in CONE else FR_COLUMNS
    return j_tables["physical"].loc[task].loc[list(ids), list(columns)].astype(float)


def baseline_blocks(task, ids, j_tables):
    block = j_tables["baseline"].loc[task].loc[list(ids), list(BASE_COLUMNS)].astype(float)
    return {mode: block.iloc[:, :num].copy() for mode,num in
            (("Direct", 0), ("Availability", 1), ("Value", 2), ("Derived", len(BASE_COLUMNS)))}


if __name__ == "__main__":
    prepare_inputs()


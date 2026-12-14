"""Reconstruct Delta targets from independently supported, group-isolated controls."""

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path

import xlrd


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = HERE.parents[3]
FINAL = RESULTS / "V6_Final_Modeling_Preparation"
AP13 = RESULTS / "AP13_M03_EF"
HISTORY = RESULTS / "V6_Historical_Admission"
M01 = ROOT / "revision/02_M01_Audit"
FROZEN = ROOT / "data/DOPO_EP_new.csv"
WORKBOOK = ROOT.parents[1] / "小论文/数据库表格/xsls文件/DOPO+EP.xls"
BASELINE_REGISTRY = AP13 / "Baseline_and_Group_Evidence_Registry.csv"
FORMULATION_REGISTRY = AP13 / "Formulation_Evidence_Registry.csv"
TARGET_REGISTRY = RESULTS / "M03_CD_P1_Batch02/Target_Evidence_Registry.csv"
MATRIX_PAIRS = M01 / "M01_D_Baseline_Matching_Audit.csv"
MATRIX_ARITHMETIC = M01 / "M01_D_Delta_Formula_Audit.csv"
PREVIOUS_LEDGER = FINAL / "V6_Task_Admission_And_Exclusion.csv"
MEMBERSHIP = FINAL / "Group_B_Final_Membership.csv"
LINEAGE = HISTORY / "Workbook_Row_Lineage.csv"
PRIOR_PROOF = HISTORY / "V6_Input_Proof.json"
AP13_DATA = AP13 / "data_v6_ap13_derived.csv"
INPUT_PATHS = (FROZEN, WORKBOOK, LINEAGE, PRIOR_PROOF, AP13_DATA, PREVIOUS_LEDGER,
               MEMBERSHIP, BASELINE_REGISTRY, FORMULATION_REGISTRY, TARGET_REGISTRY,
               MATRIX_PAIRS, MATRIX_ARITHMETIC)

ENDPOINTS = {
    "Delta_LOI": ("LOI", "LOI", "EP_matrix_LOI"),
    "Delta_PHRR": ("PHRR", "PHRR_kw_㎡", "EP_matrix_PHRR"),
    "Delta_THR": ("THR", "THR_MJ_㎡", "EP_matrix_THR"),
    "Delta_CY": ("Char_yield", "Char_yield_％_700C", "EP_matrix_CY"),
}
DOSE = "Loading_total_FR wt%"
SERIES_FIELDS = ("Reference", "FR_main", "FR_co", "Curing_Agent", "SMILES_Curing_Agent",
                 "Preparation_Method_num", "Cure_Temp_Max")
ENDPOINT_CONDITIONS = {"LOI": {"LOI_Thickness_mm": "thickness_mm"},
                       "PHRR": {"Cone_Thickness_mm": "thickness_mm", "Cone_flux_kW_m2": "flux_kW_m2"},
                       "THR": {"Cone_Thickness_mm": "thickness_mm", "Cone_flux_kW_m2": "flux_kW_m2"},
                       "Char_yield": {}}
TOLERANCE = Decimal("1e-8")
USABLE_SOURCE_TARGET = {"Usable", "Existing_Verified"}
GOOD_ANCHOR = "Unique_NonOutcome_Anchors"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def index(rows, *fields):
    result = {tuple(row[k] for k in fields) if len(fields) > 1 else row[fields[0]]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate keys for {fields}")
    return result


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def number(value):
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() else None


def normalized(value):
    parsed = number(value)
    return parsed if parsed is not None else str(value).strip()


def equivalent(a, b):
    x, y = number(a), number(b)
    return x is not None and y is not None and abs(x - y) <= TOLERANCE


def delta_text(modified, baseline):
    return format((number(modified) - number(baseline)).normalize(), "f")


def arithmetic_state(stored, modified, baseline, task):
    if number(stored) is None or modified is None or baseline is None:
        return "Incomplete_Triple"
    difference = modified - baseline
    if equivalent(stored, difference):
        return "Modified_Minus_Neat"
    if task in {"Delta_PHRR", "Delta_THR"} and equivalent(stored, -difference):
        return "Historical_Cone_Opposite_Sign"
    return "Historical_Arithmetic_Conflict"


def select_control(named, series):
    """Identify a control from experimental context alone, before comparing outcomes."""
    controls = set(named) or set(series)
    if not controls:
        return "", "No_Independent_Series_Control"
    if len(controls) != 1:
        return "", "Ambiguous_Compatible_Controls"
    return next(iter(controls)), ("Named_Experimental_Control" if named else "Workbook_Experimental_Series")


def accepted_pair(modified_group, baseline_group, historical_matrix, historical_control, current_matrix, final_control):
    if not modified_group or not baseline_group or modified_group != baseline_group:
        return "Group_B_Pair_Conflict"
    if not equivalent(historical_matrix, historical_control):
        return "Historical_Matrix_Control_Value_Disagrees"
    if not (equivalent(current_matrix, final_control) or equivalent(current_matrix, historical_matrix)):
        return "AP13_Matrix_Conflicts_With_Selected_Control"
    return ""


def qualified_cy_pair(modified, control, modified_value, control_value):
    """Bind both 700 °C measurements to one reported TGA data table and protocol."""
    if not modified or not control:
        return None
    for row, value in ((modified, modified_value), (control, control_value)):
        if (row["State"] not in USABLE_SOURCE_TARGET or row["Method"] != "TGA" or
                row["Unit"] != "wt%" or not equivalent(row["Value"], value)):
            return None
    keys = ("DOI", "Asset_SHA256", "Locator", "Method_Asset_SHA256", "Method_Locator")
    if any(not modified[k] or modified[k] != control[k] for k in keys):
        return None
    a, b = (json.loads(row["Conditions_JSON"]) for row in (modified, control))
    if any(not equivalent(value.get("temperature_C"), 700) for value in (a, b)):
        return None
    if not a.get("atmosphere") or a["atmosphere"] == "Unknown" or a["atmosphere"] != b.get("atmosphere"):
        return None
    for name in a.keys() & b.keys():
        if normalized(a[name]) != normalized(b[name]):
            return None
    return {"ramp_C_min": "Unknown", **a, **b}


def read_workbook(lineage):
    book = xlrd.open_workbook(str(WORKBOOK), on_demand=True)
    try:
        sheet = book.sheet_by_name("Sheet1")
        columns = sheet.row_values(0)
        if sheet.nrows != 600 or any(row["Worksheet"] != sheet.name for row in lineage.values()):
            raise ValueError("Historical workbook shape or frozen lineage sheets changed")
        return {record: dict(zip(columns, sheet.row_values(int(row["Excel_Row"]) - 1)))
                for record, row in lineage.items()}
    finally:
        book.release_resources()


def block_index(workbook, lineage):
    block, previous_signature = 0, None
    record_blocks = {}
    for record in sorted(workbook, key=lambda value: int(lineage[value]["Excel_Row"])):
        signature = tuple(normalized(workbook[record][k]) for k in SERIES_FIELDS)
        if signature != previous_signature:
            block += 1
            previous_signature = signature
        record_blocks[record] = block
    return record_blocks


def recipe_values(entries):
    values = defaultdict(set)
    for row in entries:
        if row["State"] != "Usable":
            continue
        for component in json.loads(row["Components_JSON"] or "[]"):
            role = component.get("Role", "").strip().casefold()
            if role in {"resin", "curing", "accelerator"}:
                values[role].add(component["Name"].strip().casefold())
    return values


@dataclass
class Inputs:
    ledger: dict
    groups: dict
    current: dict
    frozen: dict
    workbook: dict
    lineage: dict
    blocks: dict
    records: dict
    links: dict
    formulas: dict
    named: dict
    formulations: dict
    targets: dict


def load_inputs():
    source_proof = json.loads(PRIOR_PROOF.read_text(encoding="utf-8-sig"))["Sources"]
    for path in (WORKBOOK, FROZEN):
        expected = source_proof[str(path)]
        if isinstance(expected, dict):
            expected = expected.get("SHA256", expected.get("sha256"))
        if sha256(path) != expected:
            raise ValueError(f"Frozen historical source hash differs: {path.name}")
    raw_groups = index(read_csv(MEMBERSHIP), "Record_ID")
    groups = {record: row["Group_B_ID"] for record, row in raw_groups.items()}
    if len(groups) != 599 or sum(bool(group) for group in groups.values()) != 597 or len(set(groups.values()) - {""}) != 125:
        raise ValueError("The frozen 599-record Group-B input changed")
    ledger = index(read_csv(PREVIOUS_LEDGER), "Record_ID", "Task")
    lineage = index(read_csv(LINEAGE), "Record_ID")
    workbook = read_workbook(lineage)
    frozen = index(read_csv(FROZEN), "Record_ID")
    current = index(read_csv(AP13_DATA), "Record_ID")
    if not set(groups) == set(lineage) == set(current) == set(frozen):
        raise ValueError("The AP13, frozen CSV, historical lineage, and Group-B universes differ")
    if any(ledger[key]["Group_B_ID"] != groups[key[0]] for key in ledger):
        raise ValueError("Final task ledger and frozen Group-B disagree")
    if any(workbook[r]["Reference"] != frozen[r]["Reference"] or lineage[r]["Reference"] != frozen[r]["Reference"] for r in frozen):
        raise ValueError("A historical workbook source differs from its accepted frozen lineage")
    formulas = index(read_csv(MATRIX_ARITHMETIC), "Record_ID", "Task")
    findings = read_csv(MATRIX_PAIRS)
    records = index([row for row in findings if row["Record_Type"] == "Record"], "Record_ID")
    links, named, forms, targets = (defaultdict(list) for _ in range(4))
    for row in findings:
        if row["Record_Type"] == "Candidate_Link":
            links[row["Record_ID"]].append(row)
    for row in read_csv(BASELINE_REGISTRY):
        if (row["Relation"] == "Named_Experimental_Control" and
                row["State"] in {"Endpoint_Verified", "Pending_Endpoint", "Series_Only"} and
                row["Sample"] and row["Baseline_Record_ID"] and row["Locator"]):
            named[row["Record_ID"]].append(row)
    for row in read_csv(FORMULATION_REGISTRY):
        forms[row["Record_ID"]].append(row)
    for row in read_csv(TARGET_REGISTRY):
        if row["Task"] == "Char_yield":
            targets[row["Record_ID"]].append(row)
    return Inputs(ledger, groups, current, frozen, workbook, lineage, block_index(workbook, lineage),
                  records, links, formulas, named, forms, targets)


def material_compatible(record, control, data):
    a, b = data.current[record], data.current[control]
    if any(a[key] and b[key] and normalized(a[key]) != normalized(b[key])
           for key in ("Curing_Agent", "SMILES_Curing_Agent", "Cure_Temp_Max")):
        return False
    x, y = (recipe_values(data.formulations[r]) for r in (record, control))
    return not any(x[role] != y[role] for role in x.keys() & y.keys())


def independent_candidates(record, endpoint, data):
    def same_source_neat(control):
        return (control in data.workbook and control != record and
                data.records[control]["Neat_Record_ID"] == control and
                data.workbook[control]["Reference"] == data.workbook[record]["Reference"] and
                data.lineage[control]["Row_Match"] == GOOD_ANCHOR and
                all(number(raw[control][DOSE]) == 0 for raw in (data.frozen, data.workbook, data.current)))

    named, series, contradicted, compatible = [], [], [], []
    named_witnesses = defaultdict(list)
    for entry in data.named[record]:
        control = entry["Baseline_Record_ID"]
        if entry["Task"] not in ("", endpoint) or not same_source_neat(control):
            continue
        named_witnesses[control].append(entry)
        if material_compatible(record, control, data):
            named.append(control)
        else:
            contradicted.append(control)
    recorded = data.workbook[record]
    for entry in data.links[record]:
        control = entry["Neat_Record_ID"]
        if not same_source_neat(control) or entry["Relation"] != "Recorded_series_proxy":
            continue
        base = data.workbook[control]
        if any(normalized(recorded[field]) != normalized(base[field]) for field in SERIES_FIELDS):
            continue
        if not recorded["FR_main"] or not recorded["SMILES_Curing_Agent"] or number(recorded["Cure_Temp_Max"]) is None:
            continue
        context = json.loads(entry["Recorded_context_comparison_JSON"])
        if any(context.get(field) != "Recorded_match" for field in ("source", "curing_smiles", "preparation_code", "Cure_Temp_Max")):
            continue
        if not material_compatible(record, control, data):
            contradicted.append(control)
            continue
        # Another compatible control with the same recorded recipe signature remains ambiguous,
        # even if a worksheet series separator puts it in a different contiguous block.
        compatible.append(control)
        if data.blocks[record] == data.blocks[control]:
            series.append(control)
    if series:
        series = compatible
    return named, series, contradicted, named_witnesses


def endpoint_conditions(record, control, endpoint, data):
    a, b = (data.ledger[r, endpoint] for r in (record, control))
    left, right = (json.loads(row["Conditions_JSON"]) for row in (a, b))
    for key in left.keys() & right.keys():
        if normalized(left[key]) != normalized(right[key]):
            return None, "Endpoint_Conditions_Conflict"
    for field, key in ENDPOINT_CONDITIONS[endpoint].items():
        x, y = (number(data.workbook[r][field]) for r in (record, control))
        lx, ry = number(left.get(key)), number(right.get(key))
        if lx is not None and ry is not None and lx != ry:
            return None, "Endpoint_Conditions_Conflict"
        if x is not None and y is not None and x != y and not equivalent(lx, ry):
            return None, "Workbook_Endpoint_Conditions_Conflict"
        if endpoint in {"PHRR", "THR"} and (lx is None or ry is None):
            return None, "Pair_Cone_Thickness_Or_Flux_Unestablished"
    return left, ""


def valid_endpoint_value(value, task):
    v = number(value)
    if v is None or v < 0:
        return False
    if task in {"Delta_LOI", "Delta_CY"}:
        return v <= 100
    return True


def observe_endpoints(record, control, task, data):
    endpoint, field, _ = ENDPOINTS[task]
    a, b = (data.ledger[r, endpoint] for r in (record, control))
    modified, baseline = (a["Target_Usable"], b["Target_Usable"])
    if endpoint == "Char_yield":
        holds = {"Confirmed_Conflict_Or_Hold", "Candidate_Observation_Not_Applied"}
        if any(row["Target_Evidence_State"] in holds for row in (a, b)):
            return "", "", {}, "", "CY700_Explicit_Endpoint_Conflict_Or_Hold"
        modified = modified or data.current[record][field]
        baseline = baseline or data.current[control][field]
        for left in data.targets[record]:
            for right in data.targets[control]:
                pair = qualified_cy_pair(left, right, modified, baseline)
                if pair is not None:
                    return modified, baseline, pair, f"{left['Evidence_ID']}|{right['Evidence_ID']}", ""
        return modified, baseline, {}, "", "CY700_Shared_TGA_Program_Unestablished"
    if a["Formal_Admission"] != "Yes" or b["Formal_Admission"] != "Yes":
        reason = "|".join(r["Exclusion_Or_Review_Reason"] for r in (a, b) if r["Formal_Admission"] != "Yes")
        return modified, baseline, {}, "", "Absolute_Endpoint_Held:" + reason
    conditions, reason = endpoint_conditions(record, control, endpoint, data)
    evidence = "|".join(filter(None, (a["Evidence_IDs"], b["Evidence_IDs"])))
    return modified, baseline, conditions or {}, evidence, reason


def evaluate(previous, data):
    record, task = previous["Record_ID"], previous["Task"]
    endpoint, field, matrix = ENDPOINTS[task]
    hist, csv_row, current = (store[record] for store in (data.workbook, data.frozen, data.current))
    a = data.ledger[record, endpoint]
    formula = data.formulas[record, task]
    reported = arithmetic_state(hist[task], number(hist[field]), number(hist[matrix]), task)
    frozen_state = arithmetic_state(csv_row[task], number(csv_row[field]), number(csv_row[matrix]), task)
    proof = dict(
        Record_ID=record, Task=task, DOI=previous["DOI"], Workbook_Sheet=data.lineage[record]["Worksheet"],
        Workbook_Modified_Row=data.lineage[record]["Excel_Row"], Workbook_Control_Row="",
        Workbook_Anchor_State=data.lineage[record]["Row_Match"], Workbook_Control_Anchor_State="",
        Baseline_Field=matrix, Modified_Field=field,
        Workbook_Modified_Value=hist[field], Workbook_Stored_Matrix=hist[matrix], Workbook_Control_Value="",
        Workbook_Stored_Delta=hist[task], Workbook_Arithmetic=reported,
        Frozen_CSV_Modified_Value=csv_row[field], Frozen_CSV_Stored_Matrix=csv_row[matrix], Frozen_CSV_Stored_Delta=csv_row[task],
        Frozen_CSV_Arithmetic=frozen_state, M01_Arithmetic_Status=formula["Formula_outcome"],
        M01_Historical_Formal_Eligible=formula["Formal_eligible"], M01_Historical_Sign_Reversal=formula["Formal_historical_sign_reversal"],
        AP13_Raw_Modified_Value=current[field], AP13_Raw_Stored_Matrix=current[matrix], AP13_Raw_Stored_Delta=current[task],
        Independent_Named_Candidates="", Independent_Workbook_Candidates="", M01_Prior_Proxy_Candidates="",
        Rejected_Recipe_Control_Candidates="", Candidate_Control="", Pair_Route="",
        Modified_Group_B=data.groups[record], Baseline_Group_B="", Pair_Group_Check="",
        Final_Modified_Value="", Final_Baseline_Value="", Recomputed_Delta="", Unit=previous["Unit"],
        Endpoint_Evidence_IDs="", Pair_Evidence_IDs="", Pair_Evidence_Locators="",
        Workbook_Series_Context="", Endpoint_Conditions_JSON="{}", Recipe_Registry_IDs="",
        Admission="No", Audit_Status="Missing_Evidence", Reason="",
    )

    def add_control(control):
        proof.update(Candidate_Control=control, Workbook_Control_Row=data.lineage[control]["Excel_Row"],
                     Workbook_Control_Value=data.workbook[control][field], Baseline_Group_B=data.groups[control],
                     Workbook_Control_Anchor_State=data.lineage[control]["Row_Match"],
                     Recipe_Registry_IDs="|".join(sorted({row["Evidence_ID"] for r in (record, control)
                                                          for row in data.formulations[r] if row["State"] == "Usable"})),
                     Pair_Group_Check="Same_Frozen_Group" if data.groups[record] and data.groups[record] == data.groups[control]
                     else "Unequal_Or_Unassigned_Frozen_Group")

    def reject(reason, status="Missing_Evidence"):
        proof.update(Audit_Status=status, Reason=reason)
        return {**previous, "Disposition": reason, "Exclusion_Or_Review_Reason": reason}, proof

    if previous["Formal_Admission"] == "Yes":
        control = previous["Baseline_Record_ID"]
        b = data.ledger[control, endpoint]
        add_control(control)
        modified = a["Target_Usable"] or current[field]
        baseline = previous["Baseline_Value"]
        baseline_endpoint = b["Target_Usable"] or data.current[control][field]
        if (control == record or proof["Pair_Group_Check"] != "Same_Frozen_Group" or
                not equivalent(baseline, baseline_endpoint) or
                not equivalent(previous["Target_Usable"], number(modified) - number(baseline))):
            raise ValueError(f"Previously verified pair disagrees with final AP13 endpoints or Group-B: {record}, {task}")
        proof.update(Pair_Route="Previously_Endpoint_Verified", Final_Modified_Value=modified,
                     Final_Baseline_Value=baseline, Recomputed_Delta=delta_text(modified, baseline),
                     Endpoint_Evidence_IDs=previous["Evidence_IDs"], Pair_Evidence_IDs=previous["Baseline_Evidence_IDs"],
                     Pair_Evidence_Locators=" | ".join(e["Locator"] for e in data.named[record]
                                                       if e["Evidence_ID"] in previous["Baseline_Evidence_IDs"].split("|")),
                     Endpoint_Conditions_JSON=previous["Conditions_JSON"], Admission="Yes",
                     Audit_Status="Confirmed_Compliant", Reason="Preserved_Endpoint_Verified_Pair")
        return previous, proof

    if data.records[record]["Neat_Record_ID"] == record or previous["Role"] == "Neat":
        return reject("Neat_Control_Not_A_Delta_Target", "Not_Applicable")
    if any("Conflict_Or_Hold" in row["Target_Evidence_State"] for row in (previous, a)):
        original = a["Exclusion_Or_Review_Reason"] or previous["Exclusion_Or_Review_Reason"]
        return reject("Prior_Endpoint_Conflict_Or_Hold:" + original, "Confirmed_Issue")
    if not all(valid_endpoint_value(row[k], task) for row in (hist, csv_row, current) for k in (field, matrix)):
        return reject("No_Existing_Observed_Modified_And_Matrix_Endpoints" if not (hist[field] and current[field]) else
                      "Missing_Or_Invalid_Existing_Matrix_Or_Modified_Endpoint")
    if reported in {"Incomplete_Triple", "Historical_Arithmetic_Conflict"} or frozen_state in {"Incomplete_Triple", "Historical_Arithmetic_Conflict"}:
        return reject("Historical_Delta_Arithmetic_Not_Supported")
    if data.lineage[record]["Row_Match"] != GOOD_ANCHOR:
        return reject("Workbook_Sample_Assignment_Ambiguous")
    if not data.groups[record]:
        return reject("Modified_Group_B_Unassigned", "Potential_Risk")
    if not a["Actual_Main_Structure_ID"] or number(current[DOSE]) is None or number(current[DOSE]) <= 0:
        return reject("Modified_Material_Identity_Or_Loading_Unresolved")
    if not equivalent(hist[field], csv_row[field]) or not equivalent(hist[matrix], csv_row[matrix]):
        return reject("Workbook_And_Frozen_CSV_Endpoint_Or_Matrix_Conflict", "Confirmed_Issue")

    named, series, contradicted, witnesses = independent_candidates(record, endpoint, data)
    control, route = select_control(named, series)
    proof.update(Independent_Named_Candidates="|".join(sorted(set(named))),
                 Independent_Workbook_Candidates="|".join(sorted(set(series))),
                 Rejected_Recipe_Control_Candidates="|".join(sorted(set(contradicted))),
                 M01_Prior_Proxy_Candidates="|".join(sorted({e["Neat_Record_ID"] for e in data.links[record]})),
                 Workbook_Series_Context=json.dumps({k: hist[k] for k in SERIES_FIELDS}, ensure_ascii=False, sort_keys=True))
    if witnesses.keys() & set(contradicted):
        return reject("Known_Recipe_Context_Conflicts_With_Named_Control", "Confirmed_Issue")
    if not control:
        if contradicted and not named and not series:
            return reject("Known_Recipe_Context_Conflicts_With_Control", "Confirmed_Issue")
        return reject(route)
    add_control(control)
    ctrl_id = f"Sheet1!{data.lineage[control]['Excel_Row']}"
    modified_id = f"Sheet1!{data.lineage[record]['Excel_Row']}"
    references = witnesses[control]
    pair_ids = "|".join(sorted({row["Evidence_ID"] for row in references}))
    pair_locs = " | ".join(sorted({f"{row['Asset_Path']} [{row['Locator']}]" for row in references}))
    pair_locs = " | ".join(filter(None, (f"DOPO+EP.xls [{modified_id}, {ctrl_id}]", pair_locs)))
    proof.update(Pair_Route=route, Pair_Evidence_IDs=pair_ids, Pair_Evidence_Locators=pair_locs)

    modified, baseline, conditions, endpoint_evidence, reason = observe_endpoints(record, control, task, data)
    proof.update(Final_Modified_Value=modified, Final_Baseline_Value=baseline, Endpoint_Evidence_IDs=endpoint_evidence,
                 Endpoint_Conditions_JSON=json.dumps(conditions, ensure_ascii=False, sort_keys=True))
    if proof["Pair_Group_Check"] != "Same_Frozen_Group":
        return reject("Group_B_Pair_Conflict", "Potential_Risk")
    if reason:
        status = "Confirmed_Issue" if ("Conflict" in reason or "Deferred_By_User" in reason) else "Missing_Evidence"
        return reject(reason, status)
    if not all(valid_endpoint_value(v, task) for v in (modified, baseline)):
        return reject("Final_Modified_Or_Control_Endpoint_Unavailable")
    if not equivalent(data.workbook[control][field], data.frozen[control][field]):
        return reject("Workbook_And_Frozen_CSV_Neat_Endpoint_Conflict", "Confirmed_Issue")
    mismatch = accepted_pair(data.groups[record], data.groups[control], hist[matrix], data.workbook[control][field],
                             current[matrix], baseline)
    if mismatch:
        return reject(mismatch, "Confirmed_Issue")

    target = delta_text(modified, baseline)
    endpoint_note = "Reviewed_Shared_TGA_Table_And_Program" if endpoint == "Char_yield" else "Compatible_Recorded_Absolute_Endpoint_Conditions"
    evidence_class = "Historical_Workbook_Pair_With_Reviewed_TGA" if endpoint == "Char_yield" else "Historical_Workbook_Pair"
    proof.update(Recomputed_Delta=target, Admission="Yes", Audit_Status="Confirmed_Compliant",
                 Reason=f"Accepted_{route}_And_{endpoint_note}")
    metadata = {key: a[key] for key in ("Thickness_mm", "Heat_Flux_kW_m2", "Thickness_State", "Known_Thickness_Sensitivity",
                                        "Loading_Value", "Loading_State", "Preparation_Value", "Preparation_State",
                                        "Full_Quantitative_Recipe", "Material_Evidence_IDs")}
    return {**previous, **metadata, "Role": "Modified", "Actual_Role_Confirmed": "Yes",
            "Target_Observation_Candidate": "Yes", "Target_Evidence_State": evidence_class, "Target_Usable": target,
            "Baseline_Record_ID": control, "Baseline_Value": baseline, "Baseline_Evidence_IDs": pair_ids,
            "Evidence_IDs": endpoint_evidence, "Method_Evidence": endpoint_note, "Conditions_JSON": proof["Endpoint_Conditions_JSON"],
            "Condition_Stratum": a["Condition_Stratum"], "Protocol_Scope": endpoint_note,
            "Formal_Admission": "Yes", "Pred_A": "No", "Pred_B_Conditional": "No", "Pred_C": "Yes",
            "Disposition": "Proposed_Formal", "Exclusion_Or_Review_Reason": "", "Admission_Route": f"M02_{route}",
            "View_Eligibility": "Conditions-only|Combined|Molecular-only",
            "Optional_Input_Provenance": "Prior_Accepted_Absolute_Endpoint_And_Conditions"}, proof


def build():
    inputs = load_inputs()
    rows, evidence = [], []
    for (_, task), previous in inputs.ledger.items():
        if task in ENDPOINTS:
            result, decision = evaluate(previous, inputs)
            rows.append(result)
            evidence.append(decision)
    if len(rows) != 2396 or Counter(row["Task"] for row in evidence if row["Pair_Route"] == "Previously_Endpoint_Verified") != {
            "Delta_LOI": 39, "Delta_PHRR": 29, "Delta_THR": 29, "Delta_CY": 9}:
        raise ValueError("Four 599-row tasks or 106 previously verified keys were not preserved")
    return rows, evidence


def main():
    rows, evidence = build()
    write_csv(HERE / "M02_Delta_Ledger.csv", rows)
    write_csv(HERE / "M02_Delta_Pairing_Evidence.csv", evidence)
    for task in ENDPOINTS:
        cohort = [r for r in rows if r["Task"] == task and r["Formal_Admission"] == "Yes"]
        controls = Counter(r["Baseline_Record_ID"] for r in cohort)
        print(task, len(cohort), len({r["Group_B_ID"] for r in cohort}), len(controls), max(controls.values(), default=0))


if __name__ == "__main__":
    main()

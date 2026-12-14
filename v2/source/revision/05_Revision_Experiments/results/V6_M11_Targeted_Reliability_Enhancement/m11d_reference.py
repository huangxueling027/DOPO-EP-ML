"""Project the fixed F03 rules onto a separately labeled certified masked-route cohort."""
from collections import defaultdict
import json
import sys

from m11d_domain import (
    F03, HERE, M09, MIN_GROUPS, RESULTS, ROOT, dimensional_rows, combine, encode,
    index, load_json, pin, rows, write_csv,
)

TASKS = {"LOI", "PHRR", "THR", "Tg", "TS_MPa"}
SCENE = "Modified_No_Measured_Comparator"
B_NAME = "M11B_No_Baseline_OOF_Predictions.csv"
B_TRAIN = "M11B_Outer_Fit_Membership.csv"
LB = RESULTS / "V6_M07_M09_Literature_Benchmark_And_Final_Screening_Preparation"


def signed_memberships():
    members, registry = defaultdict(dict), defaultdict(dict)
    for item in rows(F03 / "F03_AD_Component_Membership.csv"):
        task, route, component, rid, group = (
            item[x] for x in ("Task", "Route", "Component", "Record_ID", "Group_B_ID"))
        if task not in TASKS:
            continue
        if rid in registry[task]:
            assert registry[task][rid] == group
        registry[task][rid] = group
        roster = members[task, route, component]
        if rid in roster:
            assert roster[rid] == group
        roster[rid] = group
    return members, {task: (None, groups) for task, groups in registry.items()}


def verify_b():
    for path in (HERE / "M11B_Checkpoint.json", HERE / B_NAME, HERE / B_TRAIN):
        if not path.is_file():
            return [], [], f"Certified B output unavailable: {path.name}"
    block = load_json(HERE / "M11B_Checkpoint.json")
    hashes = block.get("Files_SHA256") or block.get("Output_SHA256")
    if not isinstance(hashes, dict) or not {B_NAME, B_TRAIN}.issubset(hashes):
        return [], [], "Certified B checkpoint does not sign both prediction and fitted roster tables."
    for name in (B_NAME, B_TRAIN):
        pin(HERE / name, hashes[name])
    return rows(HERE / B_NAME), rows(HERE / B_TRAIN), ""


def roster_index(table):
    ids, groups = defaultdict(dict), defaultdict(set)
    for row in table:
        key = tuple(row[x] for x in ("Task", "Outer_Fold", "Model_SHA256"))
        rid, gid = row["Record_ID"], row["Group_B"]
        if rid in ids[key]:
            assert ids[key][rid] == gid
        ids[key][rid] = gid
        groups[key].add(gid)
    return ids, groups


def build_held_support(replays, train_rows, training, ad):
    fitted, groups = roster_index(train_rows)
    masked, receipts = defaultdict(dict), {}
    for row in replays:
        task, rid, gid, route, model_sha = (row[k] for k in ("Task", "Record_ID", "Group_B", "Route", "Model_SHA256"))
        if task not in TASKS or (task, rid) not in training or row["Material_Subgroup"] != "Ordinary_Additive":
            continue
        natural = training[task, rid]
        if natural["Categories"]["Role"] != "Modified":
            continue
        # Accept only successful out-of-group scores with a signed fold component membership.
        check = task, row["Outer_Fold"], model_sha
        if not row["Y_Pred"] or not row["Runtime_Input_Contract"] or check not in fitted:
            continue
        assert row["Material"] == "Modified" and row["Scenario"] == "Modified_No_Measured_Baseline_Route"
        if rid in fitted[check] or gid in groups[check] or gid != natural["Group"]:
            raise ValueError(f"M11-B fitted member or Group-B collision: {task}/{rid}")
        if route != ad.route_name(task, "Modified", "Unavailable", {}):
            continue
        assert rid not in masked[task], (task, rid)
        masked[task][rid] = dict(natural, Route=route, Material_Scenario=SCENE, Tier="Unavailable",
                                 Baseline=None, Baseline_Record_ID="")
        receipts[task, rid] = row
    if not receipts:
        return masked, []
    reports, geometries = [], {}
    for (task, rid), row in receipts.items():
        check = task, row["Outer_Fold"], row["Model_SHA256"]
        if check not in geometries:
            reference = [obs for r, obs in masked[task].items() if r in fitted[check]]
            for ref in reference:
                assert ref["Group"] == fitted[check][ref["ID"]]
            axes = (*ad.COMMON, *ad.kinematic_axes(task))
            geometries[check] = reference, axes, ad.group_geometry(reference, axes, MIN_GROUPS)
        reference, axes, geometry = geometries[check]
        query = masked[task][rid]
        assert all(r["Group"] != query["Group"] for r in reference)
        evidence = ad.assess(query, reference, task, axes, geometry, MIN_GROUPS, held=True)
        reports.append(dict(Task=task, Record_ID=rid, Group_B=row["Group_B"],
                            Outer_Fold=row["Outer_Fold"], Model_SHA256=row["Model_SHA256"],
                            Route=row["Route"], Original_Availability=training[task,rid]["Tier"],
                            Scope="Same legal masked route, exact outer-fit membership; no target enters AD",
                            **evidence))
    return masked, reports


def candidate_queries(candidates, infer, ad):
    library = index(rows(M09 / "M09A_Combined_Candidate_Library.csv"), "Structure_ID")
    gates = index(rows(M09 / "M09B_Prediction_Eligibility.csv"), "Prediction_ID")
    conditions = rows(LB / "LB02_Experimental_Condition_Registry.csv")
    dm = next(r for r in conditions if r["Specimen_ID"] == "LIT01-F02" and r["Task"] == "Tg")
    endpoint = {"method": "DMA", "evidence_id": json.loads(dm["Endpoint_Evidence_JSON"])["evidence_id"]}
    for r in candidates:
        task = r["Task"]
        if task not in TASKS:
            continue
        source = gates[r["Prediction_ID"]]
        payload = infer.recipe(library[r["Structure_ID"]]["Canonical_SMILES"],
                               json.loads(r["Conditions_JSON"]))
        offered = dict(Payload=payload, Comparator=None, Endpoint_Evidence=endpoint if task == "Tg" else None,
                       Material_Evidence=infer.MATERIAL)
        assert infer.hash_value(offered) == source["Payload_SHA256"], f"M09 payload changed: {r['Prediction_ID']}"
        obs = ad.external_observation(task, dict(Record_ID=r["Structure_ID"], DOI="",
            Source_Test_Conditions={"Standard": source["Test_Standard"]}, **offered))
        assert obs["Material_Scenario"] == SCENE and obs["Tier"] == "Unavailable"
        yield r, obs


def supplementary_reference(candidates, contract):
    frozen = load_json(HERE / "M11D_Supplementary_Contract.json")
    pin(ROOT / frozen["Parent_Rule_Path"], frozen["Parent_Rule_SHA256"])
    assert frozen["Minimum_Groups"] == MIN_GROUPS
    predictions, fit_members, issue = verify_b()
    if issue:
        return {}, [], {task: issue for task in TASKS}
    sys.path.insert(0, str(F03))
    sys.path.insert(0, str(M09))
    pin(F03 / "F03_ad.py")
    pin(M09 / "m09_infer.py")
    import F03_ad as ad
    import m09_infer as infer

    members, registry = signed_memberships()
    training = ad.observations(registry, members)
    for path, (digest, _) in ad.INPUTS.items():
        pin(ROOT / path, digest)
    masked, held = build_held_support(predictions, fit_members, training, ad)
    if held:
        write_csv("M11D_Held_Fold_AD_Evidence.csv", held)
    overlay, contexts, receipts, reasons = {}, {}, [], {}
    for row, obs in candidate_queries(candidates, infer, ad):
        task, route = row["Task"], row["F03_Route"]
        if not masked[task]:
            reasons[task] = "No score-blind masked-route result with a certified disjoint actual outer-fit roster."
            continue
        if (task, route) not in contexts:
            bindings = [r for r in contract if r["Task"] == task and r["Route"] == route
                        and r["Material_Scenario"] == SCENE and float(r["Component_Prediction_Weight"]) > 0]
            assert bindings, f"No signed deployment component for masked support: {task}/{route}"
            components = []
            for binding in bindings:
                assert all(binding[k] == row[k] for k in ("Model_ID", "Model_SHA256", "Protocol_ID"))
                name = binding["Component"]
                membership = members[task, route, name]
                assert len(membership) == int(binding["Component_Fit_Count"])
                pool = [v for r, v in masked[task].items() if r in membership]
                axes = (*ad.COMMON, *ad.kinematic_axes(task))
                geometry = ad.group_geometry(pool, axes, MIN_GROUPS)
                components.append((name, float(binding["Component_Prediction_Weight"]), pool, axes, geometry))
                for ref in pool:
                    natural = training[task, ref["ID"]]
                    assert ref["Group"] == membership[ref["ID"]] and ref["Baseline"] is None
                    receipts.append(dict(Task=task, Route=route, Component=name, Model_ID=row["Model_ID"],
                        Model_SHA256=row["Model_SHA256"], Record_ID=ref["ID"], Group_B=ref["Group"],
                        Natural_Availability=natural["Tier"], Natural_Scenario=natural["Material_Scenario"],
                        M11_Masked_Availability="Unavailable", Cohort=SCENE,
                        Membership_Proof="Signed deployment fit roster and separately certified outer held no-measured replay"))
            contexts[task, route] = components
        parts = []
        for name, weight, pool, axes, geometry in contexts[task, route]:
            parts.append(dict(Component=name, Weight=weight, **ad.assess(
                obs, pool, task, axes, geometry, MIN_GROUPS, held=True)))
        statuses = {p["Domain"] for p in parts}
        native_status = next(s for s in ("Missing_Route_Reference", "Domain_Warning", "Incomplete_Core_Support",
                                        "Within_Observed_Support") if s in statuses)
        cones = [json.loads(p["Cone_Joint_Support_JSON"]) for p in parts] if task in ad.CONE else []
        dimensions = dimensional_rows(parts, task)
        overlay[row["Prediction_ID"]] = dict(
            F03_Status=native_status, Dimensional_Review=combine(dimensions.values()),
            Min_Groups=min(p["Reference_Groups"] for p in parts),
            Cone_Exact=min((c["Exact_Pair_Groups"] for c in cones), default=None),
            Cone_Same_Flux=min((c["Groups"] for c in cones), default=None),
            Role_Conjunction=infer.joint_structural_support(parts),
            Warnings="|".join(sorted({v for p in parts for v in p["Warning_Reasons"].split("|") if v})),
            Missing="|".join(sorted({v for p in parts for v in p["Evidence_Gaps"].split("|") if v})),
            Component_JSON=encode(parts), **dimensions)
        reasons[task] = ("F03 algorithm applied to certified masked-route ordinary-additive observations in exact deployment fit members. "
                         "Separate counterfactual evidence; natural-availability statuses and screening ranks are protected.")
    return overlay, receipts, reasons

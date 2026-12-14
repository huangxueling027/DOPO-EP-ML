"""Apply predeclared F03 empirical support to the F05 issued fixed recipes."""
from collections import Counter
import hashlib
import json

import F03_ad as ad


def ordered_sha(value):
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def supports(task, route, observation, routes, training, geometries, minimum):
    scene = observation["Material_Scenario"]
    evidence = []
    for c in routes[(task, route)]:
        key = task, route, scene, c.name
        if key not in geometries:
            selected = [training[(task, rid)] for rid in c.ids if
                        training[(task, rid)]["Material_Scenario"] == scene and training[(task, rid)]["Route"] == route]
            axes = (*ad.COMMON, *ad.kinematic_axes(task),
                    *(("Measured_Baseline",) if observation["Tier"] in ad.TIERS else ()))
            geometries[key] = selected, axes, ad.group_geometry(selected, axes, minimum)
        selected, axes, geometry = geometries[key]
        result = ad.assess(observation, selected, task, axes, geometry, minimum, held=True)
        evidence.append({"Component": c.name, "Weight": c.weight, **result})
    active = [c for c in evidence if c["Weight"] > 0]
    statuses = {c["Domain"] for c in active}
    domain = next(s for s in ("Missing_Route_Reference", "Domain_Warning", "Incomplete_Core_Support",
                              "Within_Observed_Support") if s in statuses)
    return {"AD_Status": domain,
            "Warning_Reasons": "|".join(sorted({v for c in active for v in c["Warning_Reasons"].split("|") if v})),
            "Evidence_Gaps": "|".join(sorted({v for c in active for v in c["Evidence_Gaps"].split("|") if v})),
            "Component_AD_JSON": ad.js(evidence)}


def main():
    rule = ad.json_source(ad.RULE_FILE)
    seal = json.loads((ad.HERE / "F03_AD_Prescore_Seal.json").read_text(encoding="utf-8"))
    for name, sha in seal["Files"].items():
        ad.source(ad.HERE / name, sha)
    registry, routes = ad.catalog()
    training = ad.observations(registry, routes)
    payloads = {r["Call_ID"]: r for r in ad.json_source(ad.HERE / "F04_F05_Exact_Runtime_Payloads.json")}
    calls = [r for r in ad.csv_source(ad.HERE / "F04_F05_Prediction_Call_Registry.csv") if r["Context"].startswith("F05_")]
    minimum = rule["Minimum_Groups"]
    geometries, output = {}, []
    for row in calls:
        task, call = row["Task"], row["Call_ID"]
        _, pair, side = row["Context"].split("_")
        entry = registry[task][0]
        expected = entry.get("Bundle_SHA256") or entry["Native_Manifest_SHA256"]
        ad.require((entry["Model_ID"], entry["Protocol_ID"], expected) ==
                   (row["Model_ID"], row["Protocol_ID"], row["Model_SHA256"]), f"F05 identity changed: {call}")
        inp = {k: v for k, v in payloads[call].items() if k != "Call_ID"}
        ad.require(ordered_sha(inp) == row["Input_SHA256"], f"F05 input payload changed: {call}")
        observation = ad.external_observation(task, {"Record_ID": call, "DOI": row["Group_B_ID"], **inp})
        scene = observation["Material_Scenario"]
        route = ad.route_name(task, observation["Categories"]["Role"], observation["Tier"], routes)
        if row["Status"] == "Confirmed_Compliant":
            ad.require(route == row["Route"] or task == "UL94_V0", f"F05 route changed: {call}")
        output.append({"Pair_ID": pair, "Side": side, "Task": task, "Call_ID": call, "Model_ID": row["Model_ID"],
                       "Model_SHA256": row["Model_SHA256"], "Input_SHA256": row["Input_SHA256"],
                       "Runtime_Hard_Gate": row["Status"], "Rule_ID": rule["Rule_ID"],
                       "Route": route, "Material_Scenario": scene, "Reference_Recipe_Group_B_Excluded": row["Group_B_ID"],
                       **supports(task, route, observation, routes, training, geometries, minimum)})
    ad.require(len(output) == 78 and len({r["Call_ID"] for r in output}) == 78, "F05 issued replay count changed")
    ad.save_csv("F03_F05_Structure_Edit_AD.csv", output)
    ad.save_csv("F03_F05_AD_Consumed_Inputs.csv",
                [{"Path": p, "SHA256": a, "Bytes": b} for p, (a, b) in sorted(ad.INPUTS.items())])
    print(Counter(r["AD_Status"] for r in output))


if __name__ == "__main__":
    main()

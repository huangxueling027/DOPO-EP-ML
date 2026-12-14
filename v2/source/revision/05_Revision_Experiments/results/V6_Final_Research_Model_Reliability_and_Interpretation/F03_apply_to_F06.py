"""Review F06 legal research probes with unchanged F03 rules and component rosters."""
from collections import Counter
import json

import F03_ad as ad
from F03_apply_to_F05 import ordered_sha, supports


def main():
    minimum = ad.json_source(ad.RULE_FILE)["Minimum_Groups"]
    seal = json.loads((ad.HERE / "F03_AD_Prescore_Seal.json").read_text(encoding="utf-8"))
    for name, sha in seal["Files"].items():
        ad.source(ad.HERE / name, sha)
    registry, routes = ad.catalog()
    training = ad.observations(registry, routes)
    geometries, output = {}, []
    for ix, row in enumerate(ad.csv_source(ad.HERE / "F06_Heat_Flux_And_Reference_Matrix_Contract.csv"), 2):
        if row["Model_Context"] != "Research" or not row["Input_Payload_JSON"]:
            continue
        data = {k: row[k] for k in ("Task", "Reference_Record_ID", "Model_ID", "Model_SHA256", "Probe",
                                    "Scenario", "Flux_kW_m2", "Thickness_mm", "Recipe_SHA256", "Route",
                                    "Response_Status", "Independent_External_50_N", "Strict_Preknown_External_N")}
        task, rid = row["Task"], row["Reference_Record_ID"]
        if row["Response_Status"] != "Replayed":
            output.append({**data, "Source_Row": ix, "AD_Status": "Not_Applicable_Runtime_Refusal",
                           "Evidence_Gaps": row["Detail"]})
            continue
        entry, signed, *_ = registry[task]
        expected = entry.get("Bundle_SHA256") or entry["Native_Manifest_SHA256"]
        ad.require((entry["Model_ID"], expected) == (row["Model_ID"], row["Model_SHA256"]),
                   f"F06 identity changed: source row {ix}")
        payload = json.loads(row["Input_Payload_JSON"])
        ad.require(ordered_sha({k: v for k, v in payload.items() if k != "conditions"}) == row["Recipe_SHA256"],
                   f"F06 recipe payload changed: source row {ix}")
        raw = {"Record_ID": rid, "DOI": signed.get(rid, ""),
               "Payload": payload, "Comparator": json.loads(row["Comparator_JSON"]),
               "Material_Evidence": json.loads(row["Material_Evidence_JSON"])}
        obs = ad.external_observation(task, raw)
        route = ad.route_name(task, obs["Categories"]["Role"], obs["Tier"], routes)
        ad.require(route == row["Route"] or task == "UL94_V0", f"F06 runtime route differs: source row {ix}")
        decision = supports(task, route, obs, routes, training, geometries, minimum)
        active = [r for r in json.loads(decision["Component_AD_JSON"]) if r["Weight"] > 0]
        cone = [json.loads(r["Cone_Joint_Support_JSON"]) for r in active if json.loads(r["Cone_Joint_Support_JSON"])]
        output.append({**data, "Source_Row": ix, "F03_Route": route, "Material_Scenario": obs["Material_Scenario"],
                       "Reference_Recipe_Group_B_Excluded": raw["DOI"],
                       "Cone_Exact_Pair_Min_Active_Component_Group_B": min((c["Exact_Pair_Groups"] for c in cone), default=None),
                       "Cone_Same_Flux_Min_Active_Component_Group_B": min((c["Groups"] for c in cone), default=None), **decision})
    ad.require(output, "No F06 research probes")
    ad.save_csv("F03_F06_Research_Probe_AD.csv", output)
    ad.save_csv("F03_F06_AD_Consumed_Inputs.csv",
                [{"Path": p, "SHA256": a, "Bytes": b} for p, (a, b) in sorted(ad.INPUTS.items())])
    print(Counter(r["AD_Status"] for r in output))


if __name__ == "__main__":
    main()

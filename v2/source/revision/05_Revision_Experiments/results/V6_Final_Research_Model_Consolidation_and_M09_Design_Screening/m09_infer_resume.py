"""Resume a frozen M09-B run after the empty non-Cone F03 rendering error."""
import json
from unittest.mock import patch

import m09_infer as frozen


def support_without_empty_cone(ad, assess, context, row, out, interval):
    component_evidence = None

    def renderable(*args):
        nonlocal component_evidence
        decision = assess(*args)
        component_evidence = decision["Component_AD_JSON"]
        parts = json.loads(component_evidence)
        for part in parts:
            cone = part["Cone_Joint_Support_JSON"]
            if cone and not json.loads(cone):
                part["Cone_Joint_Support_JSON"] = ""
        return {**decision, "Component_AD_JSON": frozen.encoded(parts)}

    decision = original_support(ad, renderable, context, row, out, interval)
    decision["Component_AD_JSON"] = component_evidence
    return decision


original_support = frozen.support_for


def main():
    lock = frozen.read_json(frozen.HERE / frozen.LOCK)
    frozen.need(frozen.digest(frozen.HERE / "m09_infer.py") == lock["Stage_Files_SHA256"]["m09_infer.py"],
                "The locked screening program changed")
    receipt = dict(
        Lock_SHA256=frozen.digest(frozen.HERE / frozen.LOCK),
        Frozen_Scoring_Program_SHA256=lock["Stage_Files_SHA256"]["m09_infer.py"],
        Output_Adapter_SHA256=frozen.digest(frozen.HERE / "m09_infer_resume.py"),
        Reason="F03 returns serialized empty Cone dictionaries for non-Cone endpoints. Treat those as absent only "
               "while rendering optional Cone summary columns, then retain the exact original F03 component JSON.",
        Changed_Scientific_Rules=False,
        Changed_Gateway_Or_Prediction_Keys=False,
    )
    receipt_path = frozen.HERE / "M09B_AD_Rendering_Recovery.json"
    if receipt_path.exists():
        frozen.need(frozen.read_json(receipt_path) == receipt, "M09-B output adapter receipt changed")
    else:
        frozen.write_json(receipt_path.name, receipt)
    print("M09-B resumed from committed gateway events with the frozen F03 values", flush=True)
    with patch.object(frozen, "support_for", support_without_empty_cone):
        frozen.main()


if __name__ == "__main__":
    main()

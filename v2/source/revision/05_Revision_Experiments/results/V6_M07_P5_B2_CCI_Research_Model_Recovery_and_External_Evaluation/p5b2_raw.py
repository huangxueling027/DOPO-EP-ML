"""CCI raw chemistry reconstruction and evidence-backed comparator inputs."""
import math

import pandas as pd

from p5b2_common import B1
from p5b1_raw import CONE_OPERANDS, PREP_OPERANDS, comparator_value, raw, release, stable

jf = stable.ancestor.jf


def build(task, columns, path, payload, comparator=None):
    b,tier = comparator_value(task,payload,comparator)
    core,fragments = release.matrix(payload,columns,task=task)
    operands = PREP_OPERANDS + (CONE_OPERANDS if task in jf.CONE else ())
    fields = raw.raw_frame(task,'Pred-A',payload,operands).iloc[0].to_dict()
    fields.update(Task=task,Record_ID=comparator['specimen_id'] if comparator else '__prospective__')
    physical = jf.physical_row(fields)
    columns = [*jf.FR_COLUMNS, *(jf.CONE_COLUMNS if task in jf.CONE else ())]
    combined = {name:physical[name] for name in columns}
    if path in ('C','D','R2'):
        value = b if math.isfinite(b) else None
        facts = dict(Measured_Raw_Value=value,Baseline_Value=value,Evidence_Stratum=tier,Role='Modified',
                     Baseline_Record_ID=comparator['control_id'] if comparator else '')
        features = jf.baseline_row(fields,facts)
        combined.update({name:features[name] for name in (jf.BASE_COLUMNS if path=='D' else jf.BASE_COLUMNS[:2])})
    return core,pd.DataFrame([combined],index=core.index,dtype=float),fragments,b,tier


def verify_condition_gate(task,payload):
    """Cone input schema requires two actual scalars; TS keeps signed missing-rate semantics."""
    raw.normalize_payload(task,'Pred-A',payload)

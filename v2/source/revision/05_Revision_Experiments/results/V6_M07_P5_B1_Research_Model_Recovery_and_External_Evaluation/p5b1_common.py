"""Stage-local paths and atomic, verified receipts."""
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = HERE.parents[3]
P5A = RESULTS / 'V6_M07_P5_A_Research_Model_Deployment_Recovery_Audit'
P1 = RESULTS / 'V6_Final_Model_Release_HC05_P1'
HC04 = RESULTS / 'V6_Historical_Champion_Integration/HC03_HC04'
MI = RESULTS / 'V6_Material_Information_Enhancement/MI02P1_MI03_MI04'
P4 = RESULTS / 'V6_M07_P4_M08_P1_Final_External_and_Design_Interpretation'
FROZEN = RESULTS / 'V6_Final_Frozen_Modeling_Data'
CAPS = {'LOI': (11,44), 'Tg': (22,99), 'Char_yield': (11,44),
        'Delta_PHRR': (2,9), 'Delta_THR': (16,64)}
TASK_PROTOCOLS = {'LOI': 'Historical_Input_Compatible', 'Tg': 'Support_Residual_R3',
                  'Char_yield': 'Conditional_CY700', 'Delta_PHRR': 'A', 'Delta_THR': 'J2_Derived_Compatible'}


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read(path, **options):
    return pd.read_csv(path, encoding='utf-8-sig', dtype=str, keep_default_na=False, **options)


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def checked(path, digest):
    if not path.resolve().is_relative_to(ROOT) or sha(path) != digest:
        raise ValueError(f'Input signature mismatch: {path}')
    return path


def store(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def dump(path, values):
    store(path, json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def csv(name, rows, columns=None):
    path = HERE / name
    temporary = path.with_suffix(path.suffix + '.tmp')
    pd.DataFrame(rows, columns=columns).to_csv(temporary, index=False, encoding='utf-8-sig')
    temporary.replace(path)

"""Hash-bound read-only access to the accepted V6 release."""
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = HERE.parents[3]

P1 = RESULTS / 'V6_Final_Model_Release_HC05_P1'
M48 = RESULTS / 'V6_M04_M08_Final_Scientific_Validation'
M04 = M48 / 'M04_Information_Source_Ablation'
M05 = M48 / 'M05_Model_Reliability'
P4 = RESULTS / 'V6_M07_P4_M08_P1_Final_External_and_Design_Interpretation'
P5A = RESULTS / 'V6_M07_P5_A_Research_Model_Deployment_Recovery_Audit'
B1 = RESULTS / 'V6_M07_P5_B1_Research_Model_Recovery_and_External_Evaluation'
B2 = RESULTS / 'V6_M07_P5_B2_CCI_Research_Model_Recovery_and_External_Evaluation'
B3 = RESULTS / 'V6_M07_P5_B3_S202_Research_Model_Recovery_and_External_Evaluation'
P6A = RESULTS / 'V6_M07_P6_A_Final_Targeted_Research_Model_Optimization_Preparation'
FROZEN = RESULTS / 'V6_Final_Frozen_Modeling_Data'
DESIGN_TASKS = ('LOI', 'PHRR', 'THR', 'UL94_V0', 'Tg', 'TS_MPa')


def rel(path):
    return path.relative_to(ROOT).as_posix()


def read(path, **kwargs):
    return pd.read_csv(path, encoding='utf-8-sig', dtype=str, keep_default_na=False, **kwargs)


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def body(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def write(name, rows):
    path = HERE / name
    tmp = path.with_suffix(path.suffix + '.tmp')
    pd.DataFrame(rows).to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(path)


class ProtectedInputs:
    def __init__(self):
        self.used = {}
        self.expected = {}
        manifest = self.pin(P6A / 'P6A_Artifacts_SHA256.csv', basis='User-approved P6-A manifest')
        self.add_index(manifest, 23)
        inherited = self.pin(P6A / 'P6A_Protected_Input_Registry.csv')
        self.add_index(inherited)
        prior = self.pin(B3 / 'P5B3_Artifacts_SHA256.csv')
        self.add_index(prior, 993)
        self.add_index(self.pin(B3 / 'P541_Protected_Input_Registry.csv'))

    def add_index(self, path, count=None):
        rows = read(path)
        assert rows.Path.is_unique, str(path)
        assert count is None or len(rows) == count, str(path)
        for row in rows.itertuples():
            expected = (row.SHA256, int(row.Bytes))
            previous = self.expected.get(row.Path)
            assert previous is None or previous[:2] == expected, f'Conflicting input receipts for {row.Path}'
            self.expected[row.Path] = (*expected, rel(path))

    def pin(self, path, sha=None, basis='Targeted project-input checksum'):
        assert path.resolve().is_relative_to(ROOT), path
        key = rel(path)
        state = self.used.get(key)
        if state is not None:
            assert sha is None or state['SHA256'] == sha, key
            return path
        observed = digest(path)
        size = path.stat().st_size
        reference = self.expected.get(key)
        if reference is not None:
            assert (observed, size) == reference[:2], key
            basis = reference[2]
        if sha is not None:
            assert observed == sha, key
            basis += ' | Explicit signed SHA-256'
        self.used[key] = dict(Path=key, SHA256=observed, Bytes=size, Signature_Origin=basis,
                              Audit_Status='Confirmed_Compliant')
        return path

    def csv(self, path, **kwargs):
        return read(self.pin(path), **kwargs)

    def json(self, path, sha=None):
        return body(self.pin(path, sha))

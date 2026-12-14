"""Shared frozen model identity and protected inputs for scientific validation."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
ROOT = HERE.parents[3]
P1 = RESULTS / 'V6_Final_Model_Release_HC05_P1'
HC05 = RESULTS / 'V6_Final_Model_Release_MI05_HC05'
FROZEN = RESULTS / 'V6_Final_Frozen_Modeling_Data'
P1_MANIFEST = P1 / 'Final_HC05_P1_Artifacts_SHA256.csv'
P1_DIGEST = '9f5d2abd912a53d5ab496d0254895560a4766df1f805b7b5138abd7ebea271aa'
TASKS = ('LOI', 'PHRR', 'THR', 'UL94_V0', 'Tg', 'TS_MPa', 'FS_MPa', 'Char_yield',
         'Delta_LOI', 'Delta_PHRR', 'Delta_THR', 'Delta_CY')
EXPECTED = dict(zip(TASKS, (599, 406, 397, 580, 336, 256, 228, 196, 468, 289, 283, 148), strict=True))


def read(path, **kwargs):
    return pd.read_csv(path, encoding='utf-8-sig', dtype=str, keep_default_na=False, **kwargs)


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def save(path, rows, *, columns=None):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=columns)
    temp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(temp, index=False, lineterminator='\n', encoding='utf-8-sig')
    temp.replace(path)


def save_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def j(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def application_bindings():
    registry = read(P1 / 'P104_Deployment_Model_Registry.csv')
    return registry.query('Binding_Role == "Active_Application_Binding" and Status == "Released"').copy()


def application_oof(binding):
    """Read archived development predictions from the exact application protocol and cohort."""
    task, scene = binding.Task, binding.Scenario
    location = json.loads(binding.Source_OOF)[0] if binding.Source_OOF.startswith('[') else binding.Source_OOF
    raw = read(ROOT / location)
    rows = raw.loc[raw.Task.eq(task)].copy()
    if binding.Origin == 'P105_Approved_Exact_Protocol':
        arm = binding.Archived_ID.split('|')[-1]
        rows = rows.loc[rows.Arm.eq(arm) & rows.Part.eq('Outer')].copy() if 'Part' in rows.columns else rows.loc[rows.Arm.eq(arm)].copy()
        if rows.empty and 'Protocol' in raw.columns:
            rows = raw[raw.Task.eq(task) & raw.Protocol.eq(arm) & raw.Part.eq('Outer')].copy()
    elif scene == 'Pred-B':
        rows = rows.loc[rows.Cohort.eq('Paired_Approved_Preknown') & rows.Arm.eq('B')].copy()
    assert len(rows) == int(float(binding.Train_Count)) and rows.Record_ID.is_unique, (task, scene, len(rows), binding.Archived_ID)
    assert not rows.groupby('Group_B_ID').Outer_Fold.nunique().gt(1).any()
    rows[['Target', 'Prediction']] = rows[['Target', 'Prediction']].astype(float)
    assert np.isfinite(rows[['Target', 'Prediction']]).all().all()
    return rows


def checked_inputs():
    """Verify only active phase inputs, never all historical model artifacts."""
    assert sha(P1_MANIFEST) == P1_DIGEST
    known = read(P1_MANIFEST).set_index('Path', verify_integrity=True)
    paths = [FROZEN / n for n in ('data_v6_final_frozen.csv', 'V6_Final_Task_Eligibility.csv',
                               'V6_Final_Fold_Membership.csv', 'V6_Final_Task_Feature_Values.csv',
                               'V6_Final_Feature_Matrices.npz', 'V6_Final_Feature_Matrix_Schema.json')]
    paths.extend(P1 / n for n in ('P101_Final_Research_Model_Registry.csv', 'P101_Research_Model_Feature_Contract.csv',
                   'P102_Research_Model_Scenario_Registry.csv', 'P103_Research_Model_Release_Manifest.json',
                   'P104_Deployment_Model_Registry.csv', 'P104_Deployment_Release_Manifest.json',
                   'P108_Final_12_Task_Paper_Performance.csv', 'P108_Final_Research_OOF.csv',
                   'P110_M04_M10_Model_Binding_Contract.md', 'P107_Heat_Flux_Training_Support.csv'))
    release = application_bindings()
    paths.extend(ROOT / path for path in list(release.Model_Path) + list(release.Resolver_Path))
    rows = []
    for path in sorted(set(paths)):
        identity = rel(path)
        assert path.resolve().is_relative_to(ROOT)
        assert known.at[identity, 'SHA256'] == sha(path) and int(known.at[identity, 'Bytes']) == path.stat().st_size, identity
        rows.append({'Path': identity, 'SHA256': known.at[identity, 'SHA256'], 'Bytes': path.stat().st_size,
                     'Status': 'Confirmed_Compliant', 'Scope': 'Current phase input, accepted P1 manifest match'})
    database = read(paths[0])
    oof = read(P1 / 'P108_Final_Research_OOF.csv')
    eligibility = read(FROZEN / 'V6_Final_Task_Eligibility.csv').query('Formal_Admission == "Yes"')
    folds = read(FROZEN / 'V6_Final_Fold_Membership.csv').query('Analysis_Set == "Primary_Group_B_Final" and Split_Role == "outer_test"')
    assert database.shape == (599, 66) and database.Record_ID.is_unique and database.Reference.nunique() == 130
    assert len(eligibility) == len(folds) == len(oof) == 4186 and oof.Group_B_ID.nunique() == 121
    assert oof.Task.value_counts().to_dict() == EXPECTED
    keys = ['Task', 'Record_ID', 'Group_B_ID']
    exact = oof.merge(eligibility[keys + ['Target_Usable']], on=keys, validate='one_to_one').merge(
        folds[keys + ['Outer_Fold']], on=keys + ['Outer_Fold'], validate='one_to_one')
    assert len(exact) == 4186 and np.allclose(exact.Target.astype(float), exact.Target_Usable.astype(float), atol=1e-10, rtol=1e-12)
    assert len(release) == 15
    return pd.DataFrame(rows)


if __name__ == '__main__':
    verified = checked_inputs()
    save(HERE / 'M04_M08_Input_Contract_Check.csv', verified)
    print(f'Pinned current inputs {len(verified)}; all 4186 frozen evaluation keys; 15 application bindings.')

"""Exact block Shapley effects through the actual published Pred-A resolver."""
from argparse import ArgumentParser
from functools import lru_cache
from itertools import combinations
from math import factorial
from pathlib import Path
import hashlib
import json
import sys
import warnings

import numpy as np
import pandas as pd


MODULE = Path(__file__).resolve().parent
sys.path.insert(0, str(MODULE.parent))
from validation_common import HC05, P1, ROOT, TASKS, application_bindings, read, rel, save, save_json, sha


PROTOCOL = 'M08.Application_Raw_Block_Shapley.1'
COHORT = 'Deterministic_Release_Training_Input_Probe_Group_Panel'
BLOCKS = {
    'FR_structure_and_formulation': ('material_role', 'main', 'co', 'loading_wt_pct', 'reactive_resin_mass_fraction_wt_pct'),
    'Curing_agent_identity': ('curing', 'curing_class'),
    'Curing_process_and_preparation': ('cure_temp_c', 'preparation'),
    'Planned_test_conditions': ('conditions',),
}
SEED = 2081208
EXPLAIN_PER_TASK = 4
REFERENCES_PER_EXAMPLE = 2


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def coalitions(n):
    for size in range(n + 1):
        for subset in combinations(range(n), size):
            yield frozenset(subset)


def combine(observed, reference, selected):
    blocks = list(BLOCKS.values())
    merged = {}
    for index, fields in enumerate(blocks):
        parent = observed if index in selected else reference
        merged.update({col: parent[col] for col in fields if col in parent})
    return merged


def exact_shapley(scores, n):
    output = []
    for feature in range(n):
        total = sum(factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n) *
                    (scores[S | {feature}] - scores[S]) for S in coalitions(n) if feature not in S)
        output.append(total)
    return np.asarray(output, dtype=float)


def selected_records(task, cohort, fixtures):
    rows, schema, structures = fixtures.source_data()
    all_selected = rows[rows.Task.eq(task) & rows.Record_ID.isin(cohort)].to_dict('records')
    all_selected.sort(key=lambda row: hashlib.sha256(f'{SEED}/{task}/{row["Record_ID"]}'.encode()).hexdigest())
    candidates = []
    seen = set()
    for row in all_selected:
        group = cohort[row['Record_ID']]
        if group in seen or row['Preparation_Not_Applicable'] == '1' or row['Reactive_Resin_Replacement'] == '1':
            continue
        try:
            payload = fixtures.to_payload(task, row, structures)
            # Require raw syntax/chemistry before allowing a selected fixture. No observed y.
            fixtures.normalize_payload(task, 'Pred-A', payload)
        except (ValueError, KeyError, TypeError):
            continue
        assert not set(payload) - {key for columns in BLOCKS.values() for key in columns}
        candidates.append((row['Record_ID'], group, payload))
        seen.add(group)
        if len(candidates) == 24:
            break
    return candidates


def main():
    sys.path.insert(0, str(P1))
    sys.path.insert(0, str(HC05))
    from p1_apply import predict_raw
    import hc05_input_fixtures as fixtures

    bindings = application_bindings().query('Scenario == "Pred-A"')
    bindings = bindings[bindings.Task.isin(TASKS[:6])]
    members = read(HC05 / 'HC05_Training_Membership.csv')
    save_json(MODULE / 'M08_Application_SHAP_Protocol.json', {
        'Protocol_ID': PROTOCOL, 'Cohort_ID': COHORT, 'Seed': SEED, 'Blocks': BLOCKS,
        'Targets': list(TASKS[:6]), 'Max_Explained_Per_Task': EXPLAIN_PER_TASK, 'Reference_Groups_Per_Example': REFERENCES_PER_EXAMPLE,
        'Design': 'Exact interventional block Shapley, average across feasible distinct training group reference payloads. '
                  'Lexical hash rank and frozen input/actual model support decide inclusion; no target accessed.',
        'Coupled_Input_Note': 'Element values, role masks and other deterministic chemistry follow their raw parent block. '
                              'The exact raw analysis cannot isolate an elemental feature from the structure that generates it.',
        'Binding_SHA256': sha(P1 / 'P104_Deployment_Release_Manifest.json'), 'Fit_Units': 0,
    })
    local, declines, identities = [], [], []
    for b in bindings.itertuples():
        task = b.Task
        if b.Origin == 'P105_Approved_Exact_Protocol':
            plan = json.loads((P1 / 'P105_UL94_Deployment_Preregistration.json').read_text(encoding='utf-8-sig'))
            rows = [(r['Record_ID'], r['Group_B_ID']) for r in plan['Full_Training_Members']]
        else:
            rows = list(members[members.Model_ID.eq(b.Model_ID)][['Record_ID', 'Group_B_ID']].itertuples(index=False, name=None))
        assert len(rows) == int(float(b.Train_Count)) == len(dict(rows))
        candidates = selected_records(task, dict(rows), fixtures)
        number_groups = len(BLOCKS)
        evaluated = 0

        @lru_cache(maxsize=2048)
        def prediction(material):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', message='X does not have valid feature names')
                    row = predict_raw(task, 'Pred-A', json.loads(material))[0]
                assert row['Model_ID'] == b.Model_ID
                raw_score = row['Probability_Positive'] if task == 'UL94_V0' else row['Prediction']
                if not np.isfinite(raw_score):
                    raise ValueError('Nonfinite actual resolver score')
                return float(raw_score), ''
            except (ValueError, KeyError, OSError, RuntimeError, TypeError) as err:
                return None, f'{type(err).__name__}: {err}'

        for record, group, observed in candidates:
            actual, err = prediction(canonical(observed))
            if err:
                declines.append({'Task': task, 'Model_ID': b.Model_ID, 'Scenario': 'Pred-A', 'Cohort_ID': COHORT,
                                 'Protocol_ID': PROTOCOL, 'Record_ID': record, 'Use': 'Candidate_Actual_Input', 'Reason': err})
                continue
            references = []
            for ref_id, ref_group, parent in candidates:
                if record == ref_id or group == ref_group:
                    continue
                scores = {}
                for S in coalitions(number_groups):
                    estimate, reason = prediction(canonical(combine(observed, parent, S)))
                    if reason:
                        declines.append({'Task': task, 'Model_ID': b.Model_ID, 'Scenario': 'Pred-A', 'Cohort_ID': COHORT,
                                         'Protocol_ID': PROTOCOL, 'Record_ID': record, 'Reference_ID': ref_id,
                                         'Use': 'Rejected_Raw_Coalition', 'Reason': reason})
                        break
                    scores[S] = estimate
                if len(scores) != 2**number_groups:
                    continue
                phi = exact_shapley(scores, number_groups)
                assert np.isclose(scores[frozenset()] + phi.sum(), actual, atol=1e-9, rtol=1e-10)
                references.append((ref_id, ref_group, scores[frozenset()], phi))
                if len(references) == REFERENCES_PER_EXAMPLE:
                    break
            if len(references) < REFERENCES_PER_EXAMPLE:
                continue
            overall = np.mean([r[3] for r in references], axis=0)
            origin = float(np.mean([r[2] for r in references]))
            for key, value in zip(BLOCKS, overall, strict=True):
                local.append({'Task': task, 'Model_ID': b.Model_ID, 'Scenario': 'Pred-A', 'Cohort_ID': COHORT,
                              'Protocol_ID': PROTOCOL, 'Record_ID': record, 'Group_B_ID': group,
                              'Reference_Group_IDs': '|'.join(r[1] for r in references), 'Reference_Record_IDs': '|'.join(r[0] for r in references),
                              'Feature_Block': key, 'SHAP': float(value), 'Reference_Score': origin, 'Exact_Full_Score': actual,
                              'Abs_Additivity_Error': abs(actual - origin - overall.sum()),
                              'Score_Kind': 'Published_Calibrated_V0_Probability' if task == 'UL94_V0' else 'Original_Performance_Unit'})
            evaluated += 1
            if evaluated == EXPLAIN_PER_TASK:
                break
        identities.append({'Task': task, 'Model_ID': b.Model_ID, 'Scenario': 'Pred-A', 'Cohort_ID': COHORT, 'Protocol_ID': PROTOCOL,
                           'Model_Path': b.Model_Path, 'Model_SHA256': b.Model_SHA256, 'Background': 'Different matching full-training Group-B',
                           'Explained_Records': evaluated, 'Candidates_Screened': len(candidates),
                           'Native_Prediction_Calls': prediction.cache_info().misses, 'Fit_Units': 0,
                           'Status': 'Complete_Finite_Local_Probe' if evaluated == EXPLAIN_PER_TASK else 'Limited_Supported_Probe'})
        print(task, evaluated, prediction.cache_info().misses, flush=True)
        prediction.cache_clear()
    frame = pd.DataFrame(local)
    save(MODULE / 'M08_Application_Explanation_Identity.csv', identities)
    save(MODULE / 'M08_Application_SHAP_Local.csv', frame)
    save(MODULE / 'M08_Application_SHAP_Rejected_Coalitions.csv', declines, columns=list(dict.fromkeys(k for row in declines for k in row)) if declines else
         ['Task', 'Model_ID', 'Scenario', 'Cohort_ID', 'Protocol_ID', 'Record_ID', 'Reference_ID', 'Use', 'Reason'])
    assert frame.Abs_Additivity_Error.max() < 1e-8
    grouped = frame.assign(Abs_SHAP=frame.SHAP.abs()).groupby(
        ['Task', 'Model_ID', 'Scenario', 'Cohort_ID', 'Protocol_ID', 'Score_Kind', 'Feature_Block'], as_index=False).agg(
        Mean_Absolute_SHAP=('Abs_SHAP', 'mean'), Mean_Signed_SHAP=('SHAP', 'mean'), Explained_Records=('Record_ID', 'nunique'))
    denominator = grouped.groupby('Task').Mean_Absolute_SHAP.transform('sum')
    grouped['Within_Task_Fraction'] = np.divide(grouped.Mean_Absolute_SHAP, denominator, out=np.zeros(len(grouped)), where=denominator.ne(0))
    save(MODULE / 'M08_Application_SHAP_Global.csv', grouped)
    plots()


def plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    global_data = read(MODULE / 'M08_Application_SHAP_Global.csv')
    global_data['Within_Task_Fraction'] = global_data.Within_Task_Fraction.astype(float)
    global_wide = global_data.pivot(index='Task', columns='Feature_Block', values='Within_Task_Fraction').reindex(TASKS[:6]).fillna(0)
    ax = global_wide.plot(kind='barh', stacked=True, color=['#5679a6', '#74ad90', '#e9ad64', '#f2cc8f'], figsize=(9.0, 4.5))
    ax.set(xlabel='Share of mean absolute block SHAP in the supported probe panel', ylabel='Endpoint', xlim=(0, 1))
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2, fontsize=8)
    ax.figure.tight_layout()
    for suffix in ('svg', 'pdf'):
        ax.figure.savefig(MODULE / f'M08_Application_SHAP_Global.{suffix}', bbox_inches='tight')
    local = read(MODULE / 'M08_Application_SHAP_Local.csv')
    group = local[local.Task.eq('LOI')]
    sample = group[group.Record_ID.eq(group.Record_ID.iloc[0])].copy()
    sample['SHAP'] = sample.SHAP.astype(float)
    fig, ax = plt.subplots(figsize=(8.2, 3.2))
    ax.barh(sample.Feature_Block.str.replace('_', ' '), sample.SHAP, color=np.where(sample.SHAP > 0, '#5679a6', '#d66b5a'))
    ax.axvline(0, linewidth=.8, color='black')
    ax.set(xlabel='Difference in LOI score from matched training-reference outputs (vol%)', ylabel='', title=f"LOI · {sample.Record_ID.iloc[0]} · Pred-A")
    fig.tight_layout()
    for suffix in ('svg', 'pdf'):
        fig.savefig(MODULE / f'M08_Application_SHAP_Local_Example.{suffix}', bbox_inches='tight')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plots-only', action='store_true')
    (plots if parser.parse_args().plots_only else main)()

"""Train-only multi-role structural support and actual scoped OOF domain strata."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import f1_score, r2_score


MODULE = Path(__file__).resolve().parent
sys.path.insert(0, str(MODULE.parent))
from validation_common import (FROZEN, P1, RESULTS, application_bindings, application_oof, j, read, rel, save,
                               save_json, sha)


PROTOCOL = 'M08.AD.MorganR2_2048.Group_LOO_Q10.1'
ROLES = ('Main', 'Co', 'Curing')
NUMERICAL = ('Loading_wtPct', 'Reactive_Resin_Mass_Fraction_wtPct', 'Cure_Temp_C', 'Thickness_mm', 'Heat_Flux_kW_m2',
             'FR_Theoretical_P_wtPct', 'FR_Theoretical_N_wtPct', 'FR_Theoretical_S_wtPct', 'FR_Theoretical_B_wtPct',
             'FR_Theoretical_Si_wtPct')
FINGERPRINTS = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
CONTRACT = MODULE / 'M08_Applicability_Domain_Freeze.json'


@lru_cache(maxsize=None)
def record_structure(text):
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        raise ValueError(f'Unusable canonical structure: {text}')
    return FINGERPRINTS.GetFingerprint(mol), MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def number(value):
    try:
        num = float(value)
    except (ValueError, TypeError):
        return None
    return num if np.isfinite(num) else None


def observations(row, structures):
    roles = {}
    for role in ROLES:
        present = row[f'{role}_Present'] == '1'
        absent = row[f'{role}_Absent'] == '1'
        assert not (present and absent)
        key = row[f'{role}_Key']
        state = 'Absent' if absent else 'Present' if present and key else 'Unknown_Structure' if present else 'Unknown_Role'
        roles[role] = {'State': state, 'SMILES': structures[key] if state == 'Present' else ''}
    return {'Roles': roles, 'Numbers': {name: number(row[name]) for name in NUMERICAL}}


def ref_role(rows):
    pairs = sorted(set(rows))
    cv_values = []
    groups = {group for group, _ in pairs}
    if len(groups) >= 5:
        by_group = {key: [] for key in groups}
        fps = [record_structure(smi)[0] for _, smi in pairs]
        for index, (group, _) in enumerate(pairs):
            similarities = DataStructs.BulkTanimotoSimilarity(fps[index], fps)
            by_group[group].append(float(max(score for (other, _), score in zip(pairs, similarities, strict=True)
                                              if other != group)))
        cv_values = [float(np.median(by_group[group])) for group in sorted(groups)]
    return {'Pairs': pairs, 'Groups': len(groups), 'Independent_Structures': len({s for _, s in pairs}),
            'LOO_Median_By_Group_Q10': float(np.quantile(cv_values, .10)) if cv_values else None}


def make_reference(record_ids, observed, groups):
    measured = [observed[rid] for rid in record_ids]
    spec = {'Reference_Records': len(record_ids), 'Reference_Groups': len(set(groups[rid] for rid in record_ids)), 'Roles': {}, 'Numbers': {}}
    for role in ROLES:
        pairs = [(groups[rid], observed[rid]['Roles'][role]['SMILES']) for rid in record_ids
                 if observed[rid]['Roles'][role]['State'] == 'Present']
        spec['Roles'][role] = ref_role(pairs)
        spec['Roles'][role]['Observed_Absence'] = any(r['Roles'][role]['State'] == 'Absent' for r in measured)
    for name in NUMERICAL:
        seen = sorted({x['Numbers'][name] for x in measured if x['Numbers'][name] is not None})
        if seen:
            spec['Numbers'][name] = {'Minimum': seen[0], 'Maximum': seen[-1], 'Distinct_Observed': len(seen),
                                     **({'Observed_Levels': seen} if name == 'Heat_Flux_kW_m2' else {})}
    return spec


def assess_observation(row, reference):
    causes, roles = [], {}
    for role in ROLES:
        atom = row['Roles'][role]
        ref = reference['Roles'][role]
        details = {'State': atom['State'], 'Smax': None, 'Scaffold_Seen': None,
                   'Training_Groups': ref['Groups'], 'Threshold': ref['LOO_Median_By_Group_Q10']}
        if atom['State'] == 'Absent':
            if not ref['Observed_Absence']:
                causes.append(f'{role}_state_absence_not_observed')
        elif atom['State'] in ('Unknown_Role', 'Unknown_Structure'):
            causes.append(f'{role}_{atom["State"]}')
        elif atom['State'] == 'Present':
            query, scaffold = record_structure(atom['SMILES'])
            others = [record_structure(smi) for _, smi in ref['Pairs']]
            if others:
                details['Smax'] = float(max(DataStructs.BulkTanimotoSimilarity(query, [entry[0] for entry in others])))
                details['Scaffold_Seen'] = bool(scaffold and scaffold in {x[1] for x in others})
            if ref['LOO_Median_By_Group_Q10'] is None:
                causes.append(f'{role}_reference_too_sparse')
            elif details['Smax'] < ref['LOO_Median_By_Group_Q10']:
                causes.append(f'{role}_below_training_similarity')
        else:
            raise ValueError(f'Unknown physical role state {atom["State"]}')
        roles[role] = details
    for name, bounds in reference['Numbers'].items():
        val = row['Numbers'].get(name)
        if val is None:
            continue
        if val < bounds['Minimum'] - 1e-10 or val > bounds['Maximum'] + 1e-10:
            causes.append(name + '_outside_training_range')
        elif name == 'Heat_Flux_kW_m2' and val not in bounds['Observed_Levels']:
            causes.append(name + '_level_unobserved')
    domain = 'Domain_Warning' if causes else 'Within_Observed_Support'
    return {'Domain': domain, 'Warnings': causes, 'Role_Details': roles,
            'Hard_Refusal': 'Separately governed by exact published hard input resolver'}


def freeze_and_evaluate():
    # The reused helper is a chemistry-key inventory. It loads no endpoint outcomes.
    sys.path.insert(0, str(RESULTS / 'V6_Targeted_Model_Optimization'))
    from targeted_features import structure_options

    structures = structure_options()
    feature_path = FROZEN / 'V6_Final_Task_Feature_Values.csv'
    eligibility_path = FROZEN / 'V6_Final_Task_Eligibility.csv'
    measured = read(feature_path).query('Formal_Admission == "Yes"')
    eligibility = read(eligibility_path).query('Formal_Admission == "Yes"')
    data = measured.merge(eligibility[['Task', 'Record_ID', 'Group_B_ID']], on=['Task', 'Record_ID'], validate='one_to_one')
    assert len(data) == 4186
    inputs = {}
    gid = {}
    for task, block in data.groupby('Task'):
        inputs[task] = {row['Record_ID']: observations(row, structures) for row in block.to_dict('records')}
        gid[task] = block.set_index('Record_ID').Group_B_ID.to_dict()
    current = application_bindings()
    references = {}
    for binding in current.itertuples():
        if binding.Origin == 'P105_Approved_Exact_Protocol':
            plan_name = 'P105_UL94_Deployment_Preregistration.json' if binding.Task == 'UL94_V0' else f'P105_{binding.Task}_Deployment_Preregistration.json'
            native = j(P1 / plan_name)['Full_Training_Members']
            declared = pd.DataFrame(native)[['Record_ID', 'Group_B_ID']]
        else:
            trained = read(RESULTS / 'V6_Final_Model_Release_MI05_HC05' / 'HC05_Training_Membership.csv')
            declared = trained[trained.Model_ID.eq(binding.Model_ID)][['Record_ID', 'Group_B_ID']]
        assert len(declared) == int(float(binding.Train_Count)) and declared.Record_ID.is_unique
        assert declared.Record_ID.map(gid[binding.Task]).eq(declared.Group_B_ID).all()
        ref = make_reference(tuple(declared.Record_ID), inputs[binding.Task], gid[binding.Task])
        references[binding.Model_ID] = {'Task': binding.Task, 'Scenario': binding.Scenario, **ref}
    plan = {'Protocol_ID': PROTOCOL, 'Basis': 'No label read for fitting support; group-held shape and training numeric support only',
            'Roles': list(ROLES), 'Morgan': {'Radius': 2, 'Bits': 2048, 'Chirality': False},
            'Cutoff': '0.10 quantile of per-group median leave-that-group-out nearest similarity, require 5 groups per role',
            'Physical_Extent': 'Observed numeric min/max and exact observed heat flux levels',
            'Scope': 'Warning rather than data exclusion. The released hard input guard is independent.',
            'Missing_Optional_Continuous': 'Report missing evidence outside of threshold derivation; no invented physical input',
            'Feature_Data_SHA256': sha(feature_path), 'Eligibility_SHA256': sha(eligibility_path),
            'Release_Binding_SHA256': sha(P1 / 'P104_Deployment_Model_Registry.csv'),
            'Application_References': references}
    save_json(CONTRACT, plan)
    mark = sha(CONTRACT)
    classes = read(P1 / 'P102_Research_Model_Scenario_Registry.csv').set_index('Task').Scenario.to_dict()
    # S202 uses the observed baseline in every Delta_LOI outer estimator despite its routing name.
    classes['Delta_LOI'] = 'Measured_Baseline_Conditional_Delta_With_Unavailable_Stratum'
    research = read(P1 / 'P108_Final_Research_OOF.csv')
    snapshots = [(key, model, classes[key], 'HC05P1_Research_Full_Roster', frame.copy())
                 for (key, model), frame in research.groupby(['Task', 'Model_ID'])]
    snapshots.extend((b.Task, b.Model_ID, b.Scenario, 'Strict_Preknown_Paired' if b.Scenario == 'Pred-B' else 'Formal_Full_Roster',
                      application_oof(b)) for b in current.itertuples())
    output, summaries = [], []
    cache = {}
    for task, model, scenario, cohort, predictions in snapshots:
        assert predictions.Record_ID.is_unique
        assert predictions.Record_ID.map(gid[task]).eq(predictions.Group_B_ID).all()
        for outer, held in predictions.groupby('Outer_Fold'):
            train = predictions[~predictions.Outer_Fold.eq(outer)]
            assert not set(held.Group_B_ID) & set(train.Group_B_ID)
            key = task, tuple(sorted(train.Record_ID))
            if key not in cache:
                cache[key] = make_reference(key[1], inputs[task], gid[task])
            ref = cache[key]
            for v in held.itertuples():
                observed = inputs[task][v.Record_ID]
                decision = assess_observation(observed, ref)
                output.append({'Task': task, 'Model_ID': model, 'Scenario': scenario, 'Cohort_ID': cohort, 'Protocol_ID': PROTOCOL,
                               'Outer_Fold': outer, 'Group_B_ID': v.Group_B_ID, 'Record_ID': v.Record_ID,
                               'Target': float(v.Target), 'Prediction': float(v.Prediction), 'Domain': decision['Domain'],
                               'Warning_Reasons': '|'.join(decision['Warnings']),
                               'Role_Details_JSON': json.dumps(decision['Role_Details'], ensure_ascii=False),
                               'Heat_Flux_kW_m2': observed['Numbers']['Heat_Flux_kW_m2'], 'Rule_SHA256': mark})
    domains = pd.DataFrame(output)
    assert not domains.duplicated(['Task', 'Model_ID', 'Scenario', 'Cohort_ID', 'Record_ID']).any()
    group_cols = ['Task', 'Model_ID', 'Scenario', 'Cohort_ID', 'Protocol_ID']
    for key, whole in domains.groupby(group_cols):
        for domain, frame in [('All_Including_Domain_Warnings', whole), *list(whole.groupby('Domain'))]:
            diff = frame.Prediction - frame.Target
            valid = len(frame) >= 2 and frame.Target.nunique() > 1
            metric = 'Macro-F1' if key[0] == 'UL94_V0' else 'R²'
            pooled = (f1_score(frame.Target, frame.Prediction, average='macro') if key[0] == 'UL94_V0'
                      else r2_score(frame.Target, frame.Prediction)) if valid else None
            summaries.append({**dict(zip(group_cols, key, strict=True)), 'Domain': domain, 'Records': len(frame),
                              'Groups': frame.Group_B_ID.nunique(), 'Metric': metric, 'Pooled': pooled,
                              'MAE': None if key[0] == 'UL94_V0' else diff.abs().mean(),
                              'RMSE': None if key[0] == 'UL94_V0' else np.sqrt(np.square(diff).mean()),
                              'Scope': 'Existing frozen OOF; thresholds only from matching outer training groups'})
    save(MODULE / 'M08_AD_Per_Record.csv', domains)
    save(MODULE / 'M08_AD_Domain_Results.csv', summaries)
    print(f'{len(snapshots)} research/application cohort views, {len(domains)} held rows, 0 estimator fits. AD pinned {mark}.', flush=True)


def assess_application_input(model_id, payload, *, contract_sha):
    """Use the training-only frozen domain reference on an explicitly bound prospective input."""
    if sha(CONTRACT) != contract_sha:
        raise ValueError('AD runtime contract hash mismatch')
    model = j(CONTRACT)['Application_References'].get(model_id)
    if model is None:
        raise ValueError('No matching application AD reference')
    sys.path.insert(0, str(RESULTS / 'V6_Final_Model_Release_MI05_HC05'))
    import hc05_input as raw

    task, scene = model['Task'], model['Scenario']
    states, smiles, shares, dose, mass, conditions, preparation, curing, temp, _ = raw.normalize_payload(task, scene, payload)
    values = {'Task': task, 'Loading_wtPct': dose, 'Loading_Unknown': int(dose is None),
              'Reactive_Resin_Mass_Fraction_wtPct': mass, 'Additive_Loading_Not_Applicable': int(mass is not None), 'Cure_Temp_C': temp}
    raw.features.append_role_columns(values, states, smiles)
    raw.features.append_formulation(values, states, smiles, shares, dose if mass is None else mass)
    raw.frozen.apply_conditions(values, {'Task': task, 'Conditions_JSON': json.dumps(conditions)})
    roles = {key: {'State': ('Unknown_Role' if state == 'Unknown' else 'Unknown_Structure' if state == 'Present' and not smiles[key] else state),
                   'SMILES': smiles[key]} for key, state in states.items()}
    observed = {'Roles': roles, 'Numbers': {name: number(values.get(name)) for name in NUMERICAL}}
    return {'Task': task, 'Model_ID': model_id, 'Scenario': scene, 'Protocol_ID': PROTOCOL, 'Rule_SHA256': contract_sha,
            **assess_observation(observed, model)}


if __name__ == '__main__':
    freeze_and_evaluate()

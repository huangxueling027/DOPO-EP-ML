"""Assemble and check P515 using only accepted P501 and saved P514 evidence."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys


HERE = Path(__file__).absolute().parent
P5A = HERE.parent / 'V6_M07_P5_A_Research_Model_Deployment_Recovery_Audit'
CCI_DEPENDENCIES = 'P514_CCI_Full_Data_Dependency_Registry.csv'
CCI_COMPONENTS = 'P514_CCI_Archived_Component_Check.csv'
S202_REGISTRY = 'P514_S1_S202_Ancestor_Selection_Registry.csv'
EXPECTED = {'PHRR': (13, 58), 'THR': (33, 133), 'TS_MPa': (33, 132),
            'FS_MPa': (414, 1311), 'Delta_LOI': (138, 445), 'Delta_CY': (154, 492)}
FOLDS = tuple(str(i) for i in range(1, 6))
CCI_TASKS = ('PHRR', 'THR', 'TS_MPa')
CCI_ROUTES = {
    'PHRR': '273 matched modified → I065/I061 fusion; 114 Neat + 19 unmatched modified → I014',
    'THR': '111 Neat → I006 and Focused fusion; 270 matched modified → I072 R3; 16 unmatched modified → I006',
    'TS_MPa': '190 matched modified → CCI bank winner; 66 Neat → HC04 direct incumbent',
}
S202_ROUTES = {
    'FS_MPa': '172 matched modified → S202 R3; 56 unavailable → independent S202 fallback',
    'Delta_LOI': '450 evidence-backed measured (411 historical, 39 strict) and 18 unavailable → same C primary with actual or neutral comparator inputs',
    'Delta_CY': '131 matched (122 historical, 9 strict) → ancestral Integrated route, 17 unavailable → independent fallback; preserve actual C/D and native/asinh state',
}
CCI_GATES = {
    'PHRR': 'Bind I065/I061 fit-only support and all-roster I014; validate comparator provenance, real flux/thickness and their J2 squares by branch; signed reload and same-formulation 35/50 replay.',
    'THR': 'Bind I006 once, I072 R3 and Focused Neat selection; implement MI ratio/element total and eligible material vocabulary; replay three routes with measured flux/thickness and reject Neat self-comparators.',
    'TS_MPa': 'Bind both known banks plus HC04 unavailable-only pooled R² fallback selection; replay actual loading, cure and rate, comparator add-back and new no-measured modified fixture (no such held row in archive).',
}
SCENARIOS = {
    'PHRR': [('Matched_Modified', ('MI03_A_Known_Reference', 'PHRR_I061_S1_S2')),
             ('Neat_Or_Unmatched_Modified', ('MI03_A_Fallback',))],
    'THR': [('Neat', ('MI03_B_Neat_Reference', 'Focused_*')), ('Matched_Modified', ('MI03_B_R3',)),
            ('Unmatched_Modified', ('MI03_B_Fallback',))],
    'TS_MPa': [('Matched_Modified', ('Focused_*',)), ('Neat_Or_Unmatched_Modified', ('HC04_Direct_Fallback',))],
    'FS_MPa': [('Matched_Modified', ('Primary',)), ('No_Measured_Baseline', ('Fallback',))],
    'Delta_LOI': [('Matched_Comparator_C', ('Primary',)), ('Neutral_No_Comparator_C', ('Primary',))],
    'Delta_CY': [('Matched_Comparator', ('Primary',)), ('No_Measured_Baseline', ('Fallback',))],
}


def records(source):
    with source.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def group(data, task):
    return [row for row in data if row['Task'] == task]


def numeric_sum(data, column):
    return sum(int(row[column]) for row in data)


def json_cell(values):
    return json.dumps(values, ensure_ascii=False, separators=(',', ':'))


def publish(name, values, check):
    path = HERE / name
    if check:
        assert records(path) == [{key: str(value) for key, value in row.items()} for row in values], name
        return
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    temporary.replace(path)


def budgets(task, stages, s202):
    if task in CCI_TASKS:
        assert len(stages) == 3 and numeric_sum(stages, 'Actual_Fits') == 0, task
        inner = numeric_sum(stages, 'Proposed_Inner_Base_Fits')
        native_final = numeric_sum(stages, 'Proposed_Final_Base_Fits')
        s202_final = affine = 0
        selector, support, prep, target = (numeric_sum(stages, column) for column in (
            'Proposed_Feature_Selector_Units', 'Proposed_Support_Units',
            'Proposed_Other_Preprocessing_Units', 'Proposed_State_Units'))
        if task == 'THR':
            affine, target = target, 0
        core = numeric_sum(stages, 'Proposed_Conservative_Units')
        optional_base = optional_units = 0
    else:
        columns = ('Registered_Menu_Count', 'Ancestor_Inner_Base_Fits_Max', 'S1_Full_Selected_Base_Fits_Max',
                   'S202_Full_Base_Fits_Max', 'S202_Fixed_Inner_Diagnostic_Base_Fits_Max', 'Future_Base_Fits_Max',
                   'Future_Selector_Fits_Max', 'Future_Support_Fits_Max', 'Future_Other_Preprocessing_Fits_Max',
                   'Future_Affine_Fits_Max', 'Future_Target_State_Fits_Max', 'Future_Conservative_Units_Max')
        assert all(len({row[column] for row in s202}) == 1 for column in columns), task
        assert numeric_sum(s202, 'Actual_New_Base_Fits') == numeric_sum(s202, 'Actual_Conservative_Units') == 0
        menu, inner, native_final, s202_final, optional_base, with_diagnostic, selector, support, prep, affine, target, signed_units = (
            int(s202[0][column]) for column in columns)
        assert inner == menu * 5 and with_diagnostic == inner + native_final + s202_final + optional_base
        assert signed_units == sum((with_diagnostic, selector, support, prep, affine, target))
        # Separate the conservative per-cut diagnostic allowances from the core deployment budget.
        diagnostic_state_allowance = optional_base if task in {'Delta_LOI', 'Delta_CY'} else 0
        support -= optional_base
        selector -= optional_base
        prep -= optional_base
        target -= diagnostic_state_allowance
        optional_units = 4 * optional_base + diagnostic_state_allowance
        core = signed_units - optional_units
    base = inner + native_final + s202_final
    assert core == sum((base, selector, support, prep, affine, target)), task
    assert (base, core) == EXPECTED[task], task
    return dict(Task=task, Proposed_Inner_Folds=5, Ancestor_Or_CCI_Inner_Base=inner,
                Native_S1_Or_CCI_Final_Base=native_final, S202_Final_Base=s202_final,
                Core_Proposed_Base=base, Selector_Units=selector, Support_Units=support,
                Other_Preprocessing_Units=prep, Affine_Units=affine, Target_State_Units=target,
                Core_Proposed_Conservative_Units=core, Optional_Diagnostic_Extra_Base=optional_base,
                Optional_Diagnostic_Extra_Units=optional_units, Base_With_Optional_Diagnostics=base + optional_base,
                Units_With_Optional_Diagnostics=core + optional_units,
                This_Module_Authorized_Base=0, This_Module_Authorized_Units=0, Actual_Base=0, Actual_Units=0,
                Status='Pending_Authorization', No_Cache_Or_Retry_Assumed='Yes',
                Evidence=CCI_DEPENDENCIES if task in CCI_TASKS else S202_REGISTRY)


def fold_information(task, identity, cci, s202):
    train_sizes, held_sizes, signatures, components = {}, {}, {}, {}
    for fold in FOLDS:
        if task in CCI_TASKS:
            options = [r for r in cci if r['Outer_Fold'] == fold]
            assert len(options) == {'PHRR': 3, 'THR': 4, 'TS_MPa': 2}[task]
            assert all(r['Status'] == 'Confirmed_Compliant' for r in options)
            assert len({r['Parent_Train_SHA256'] for r in options}) == 1
            row = options[0]
            fit, held, signature = row['Fit_Parent_Rows'], row['Held_Parent_Rows'], row['Parent_Train_SHA256']
            components[fold] = {r['Dependency']: r['Model_SHA256'] for r in options}
        else:
            row, = [r for r in s202 if r['Outer_Fold'] == fold]
            assert row['Recovery_Class'] == 'C2' and row['Complete_Raw_Resolver_Status'] == 'Missing_Evidence'
            assert row['Protocol_ID'] == identity['Model_ID']
            assert row['Frozen_Pooled_OOF_R2'] == identity['Pooled_OOF_Recomputed']
            assert row['Selection_Replay_Status'] == row['Artifact_Replay_Status'] == 'Confirmed_Compliant'
            fit, held, signature = row['Outer_Train_Rows'], row['Outer_Held_Rows'], row['Outer_Train_Order_SHA256']
            components[fold] = {}
            for role, data in json.loads(row['Role_Components_JSON']).items():
                if data['Active']:
                    assert data['Native_Matrix_Replay_Max_Abs_Difference'] == 0.0
                    components[fold][role] = data['S202_SHA256']
        assert int(fit) + int(held) == int(identity['Records'])
        train_sizes[fold], held_sizes[fold], signatures[fold] = int(fit), int(held), signature
    assert sum(held_sizes.values()) == int(identity['Records'])
    assert len(set(signatures.values())) == 5
    assert all(len(value) == 64 for bank in components.values() for value in bank.values())
    return train_sizes, held_sizes, signatures, components


def ensemble(task, identity, cci, s202):
    train, held, signatures, models = fold_information(task, identity, cci, s202)
    for scenario, required in SCENARIOS[task]:
        model_subset = {}
        for fold in FOLDS:
            local = {}
            for recipe in required:
                local.update({name: checksum for name, checksum in models[fold].items()
                              if name == recipe or (recipe.endswith('*') and name.startswith(recipe[:-1]))})
            assert len(local) <= len(required)
            if len(local) == len(required):
                model_subset[fold] = local
        absent = sorted(set(FOLDS).difference(model_subset))
        assert absent == (['3'] if task == 'Delta_CY' and scenario == 'No_Measured_Baseline' else [])
        rule = ('Preserve each fold route and fold-specific blend/state; take mean of five finite original-unit forecasts; '
                'refuse if any fold lacks a legal input or active component.')
        yield dict(Task=task, Frozen_Model_ID=identity['Model_ID'], Scenario=scenario,
                   Historical_Train_Rows_By_Fold_JSON=json_cell(train), Historical_Held_Rows_By_Fold_JSON=json_cell(held),
                   Historical_Train_Order_SHA256_By_Fold_JSON=json_cell(signatures),
                   Active_Signed_Fold_Components_JSON=json_cell(model_subset), Static_Component_Folds=len(model_subset),
                   Missing_Folds='|'.join(absent), Complete_Raw_Resolver_Status='Missing_Evidence',
                   Historical_Matrix_Or_Receipt_Evidence='P514 signed component and route receipts' if task in CCI_TASKS else
                   'P514 signed components exactly replayed on original fold matrices',
                   Scenario_Specific_Gate=('No signed outer-3 S202 fallback for this scenario.' if absent else
                   'Replay allowed raw payload, provenance and full fold pipeline for every fold.'),
                   Technical_Eligibility=('Blocked_Missing_Signed_Component' if absent else 'Conditional_On_Strict_Raw_Replay'),
                   Proposed_Aggregation=rule, Dedicated_Deployment_ID_Required='Yes', Frozen_OOF_Transfer='No',
                   External_Scoring='Not_Executed', Actual_New_Fits=0, Audit_Status='Missing_Evidence',
                   Evidence=CCI_COMPONENTS if task in CCI_TASKS else S202_REGISTRY)


def main():
    if sys.argv[1:] not in ([], ['--check']):
        raise SystemExit('usage: python -B p515_integrate.py [--check]')
    check = sys.argv[1:] == ['--check']
    identity = {r['Task']: r for r in records(P5A / 'P501_Final_12_Research_Model_Identity.csv')}
    cci = records(HERE / CCI_COMPONENTS)
    stages = records(HERE / CCI_DEPENDENCIES)
    s202 = records(HERE / S202_REGISTRY)
    routes = records(HERE / 'P514_CCI_Roster_Routes.csv')
    outside = records(HERE / 'P514_CCI_Outside_Scope_Incumbent_Registry.csv')
    fold_plan = json.loads((HERE / 'P514_CCI_Proposed_Full_Training_Gate.json').read_text(encoding='utf-8'))
    assert len(cci) == 45 and len({r['Model_SHA256'] for r in cci}) == 40
    assert len(outside) == 20 and len(routes) == len({(r['Task'], r['Record_ID']) for r in routes}) == 1059
    assert len(s202) == 15 and len(stages) == 9
    budget_rows, resolution_rows, ensemble_rows = [], [], []
    for task in EXPECTED:
        binding = identity[task]
        source_s202 = group(s202, task)
        is_cci = task in CCI_TASKS
        if is_cci:
            roster = group(routes, task)
            plan = fold_plan['Tasks'][task]
            counts = Counter(r['Route'] for r in roster)
            assert counts == plan['Route_Counts']
            assert {r['Record_ID']: r['Group_B_ID'] for r in roster} == plan['Group_B']
            assert len(roster) == int(binding['Records']) and len(set(plan['Group_B'].values())) == int(binding['Group_B'])
            held = []
            for split in plan['Proposed_Inner_Splits']:
                groups = plan['Group_B']
                assert {groups[r] for r in split['Train']}.isdisjoint(groups[r] for r in split['Held'])
                assert set(split['Train']).union(split['Held']) == set(groups)
                held.extend(split['Held'])
            assert len(held) == len(set(held)) == len(roster)
            for branch in {r['Dependency'] for r in group(outside, task)}:
                assert numeric_sum([r for r in group(outside, task) if r['Dependency'] == branch], 'Outside_Held_Rows') == counts[branch]
        else:
            assert all(r['Training_Roster_Rows'] == binding['Records'] and
                       r['Training_Roster_Groups'] == binding['Group_B'] for r in source_s202)
        budget = budgets(task, group(stages, task), source_s202)
        scenarios = list(ensemble(task, binding, group(cci, task), source_s202))
        resolution_rows.append(dict(Task=task, Frozen_Model_ID=binding['Model_ID'], Protocol_ID=binding['Protocol_ID'],
                                    Historical_Pooled_OOF_R2=binding['Pooled_OOF_Recomputed'],
                                    Formal_Training_Keys=binding['Records'], Formal_Group_B=binding['Group_B'], Recovery_Class='C2',
                                    Native_Routing_Proof=CCI_ROUTES[task] if is_cci else S202_ROUTES[task],
                                    Recovered_Evidence=('Signed archived routes and components; complete static dependency/menu plan' if is_cci else
                                                        'Original inner selection exactly reproduced; signed active S202 artifacts replayed on archived matrices'),
                                    Remaining_Full_Roster_Gate=CCI_GATES[task] if is_cci else source_s202[0]['Remaining_Gate'],
                                    Native_Equivalence_Status='Missing_Evidence', Actual_New_Fits=0,
                                    Core_Proposed_Base=budget['Core_Proposed_Base'],
                                    Core_Proposed_Conservative_Units=budget['Core_Proposed_Conservative_Units'],
                                    Archived_Ensemble_Scenarios_Conditional=sum(not r['Missing_Folds'] for r in scenarios),
                                    Archived_Ensemble_Scenarios_Blocking=sum(bool(r['Missing_Folds']) for r in scenarios),
                                    Task_Only_Nested_Validation='Only after material protocol change and separate authorization',
                                    Audit_Status='Missing_Evidence', Evidence=CCI_DEPENDENCIES if is_cci else S202_REGISTRY))
        budget_rows.append(budget)
        ensemble_rows.extend(scenarios)
    assert (len(resolution_rows), len(ensemble_rows), len(budget_rows)) == (6, 13, 6)
    assert (numeric_sum(budget_rows, 'Core_Proposed_Base'), numeric_sum(budget_rows, 'Core_Proposed_Conservative_Units')) == (785, 2571)
    assert (numeric_sum(budget_rows, 'Base_With_Optional_Diagnostics'), numeric_sum(budget_rows, 'Units_With_Optional_Diagnostics')) == (800, 2641)
    publish('P515_C_Class_Recovery_Resolution.csv', resolution_rows, check)
    publish('P515_Proposed_C_Class_Fit_Budget.csv', budget_rows, check)
    publish('P515_Archived_Fold_Ensemble_Feasibility.csv', ensemble_rows, check)
    plan = (HERE / 'P515_C_Class_Native_Training_Plan.md').read_text(encoding='utf-8')
    assert all(task in plan for task in EXPECTED) and '2,571' in plan and '2,641' in plan
    print('P515: 6 C2 tasks; 1059 verified saved CCI keys; 30 distinct per-task fold training signatures; 13 ensemble scenarios')
    print('12 scenarios pending fivefold raw replay; 1 cannot form five folds from existing signed components')
    print('Future core upper total 785/2571; with optional diagnostics 800/2641. New fits and external C scores: 0.')


if __name__ == '__main__':
    main()

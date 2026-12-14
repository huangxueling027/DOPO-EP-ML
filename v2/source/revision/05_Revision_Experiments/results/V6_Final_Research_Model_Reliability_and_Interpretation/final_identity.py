"""Confirm release identities, exact reuse and scoped historical experiments."""
from final_inputs import (
    B1, B2, B3, DESIGN_TASKS, FROZEN, M04, M05, P1, P4, P5A, P6A, ROOT,
    encoded, rel, write,
)

PERF = B3 / 'P549_Final_12_Task_Research_Performance.csv'
EXT_SCORE = B3 / 'P549_Final_Research_External_Performance.csv'
EXT_KEYS = B3 / 'P549_Final_Research_External_Predictions.csv'
RELEASE = B3 / 'P549_Final_12_Task_Model_Registry.csv'
DOWNSTREAM = B3 / 'P551_Final_Model_Downstream_Consistency.csv'
APPS = P4 / 'P401_Final_Model_Binding_Registry.csv'
OOF = P1 / 'P108_Final_Research_OOF.csv'
INPUT_CONTRACT = P5A / 'P503_Research_Model_Input_Contract.csv'
MAPPED = P5A / 'P502_Research_Deployment_External_Model_Mapping.csv'
FOLD = FROZEN / 'V6_Final_Fold_Membership.csv'
BASELINE = P5A / 'P503_Baseline_Availability_And_Leakage_Audit.csv'

STAGES = {
    'P5-B1': (B1 / 'P513_Research_Model_Deployment_Manifest.json', B1 / 'p5b1_recovery.py',
              B1 / 'P513_Raw_Input_Runtime_Replay.csv'),
    'P5-B2': (B2 / 'P534_CCI_Deployment_Manifest.json', B2 / 'p5b2_recovery.py',
              B2 / 'P534_CCI_Raw_Input_Runtime_Replay.csv'),
    'P5-B3': (B3 / 'P546_S202_Deployment_Manifest.json', B3 / 'p546_s202.py',
              B3 / 'P546_S202_Raw_Input_Runtime_Replay.csv'),
}


def components(inputs, bundle):
    source = bundle.get('Components', {})
    if isinstance(source, list):
        source = {item.get('Branch', str(i)): item for i, item in enumerate(source)}
    menu = {}
    for name, item in source.items():
        if not isinstance(item, dict):
            continue
        spec = item.get('Recipe', {})
        selection = item.get('Selection', {})
        model = item.get('Model_Path')
        sha = item.get('Model_SHA256') or item.get('SHA256')
        if model and sha:
            inputs.pin(ROOT / model, sha)
        state = {
            key: selection[key] for key in ('Family', 'View', 'Configured_K', 'Effective_K', 'Parameters',
                                            'Path', 'Transform', 'Stability_Mode') if key in selection
        }
        state.update(Model_Path=model, Model_SHA256=sha, Native_Choice=item.get('Winner'), Native_Spec=item.get('Spec'),
                     Recipe_Spec=spec.get('Spec'), Estimator_Parameters=spec.get('Estimator_Parameters'))
        menu[name] = state
    return menu


def final_identity(inputs):
    release = inputs.csv(RELEASE).set_index('Task', verify_integrity=True)
    performance = inputs.csv(PERF).set_index('Task', verify_integrity=True)
    downstream = inputs.csv(DOWNSTREAM).set_index('Task', verify_integrity=True)
    contract = inputs.csv(INPUT_CONTRACT).set_index('Task', verify_integrity=True)
    mapping = inputs.csv(MAPPED)
    assert len(mapping) == 15
    archive = inputs.csv(OOF)
    audit = inputs.csv(BASELINE)
    ext = inputs.csv(EXT_KEYS)
    strata = inputs.csv(EXT_SCORE)
    apps = inputs.csv(APPS)
    assert len(archive) == len(audit) == 4_186 and len(release) == len(performance) == 12
    assert archive[['Task','Record_ID']].duplicated().sum() == 0
    assert len(apps) == 15 and not apps.duplicated(['Task','Scenario']).any()
    assert len(ext) == 147 and ext.Source_ID.nunique() == 7 and ext.Application_Exact_Common.eq('True').all()
    assert ext.Strict_Independent_Preknown.eq('False').all()
    assert performance.P4_Application_Scored_N.astype(int).sum() == 152
    assert performance.Shared_P4_Research_Task_Specimen_Key_N.astype(int).sum() == 147
    frozen = inputs.csv(FROZEN / 'data_v6_final_frozen.csv')
    assert frozen.shape == (599, 66) and frozen.Record_ID.is_unique and frozen.Reference.nunique() == 130
    groups = inputs.csv(FROZEN / 'Group_B_Final_Membership.csv')
    assert groups.Record_ID.is_unique and groups.Group_B_ID.nunique() == 121
    folds = inputs.csv(FOLD, usecols=['Analysis_Set','Split_Role','Task','Record_ID','Outer_Fold','Group_B_ID'])
    outer = folds[folds.Analysis_Set.eq('Primary_Group_B_Final') & folds.Split_Role.eq('outer_test')]
    keys = ['Task','Record_ID','Group_B_ID','Outer_Fold']
    assert len(outer) == len(archive.merge(outer, on=keys, validate='one_to_one')) == 4186

    for app in apps.itertuples():
        inputs.pin(ROOT / app.Model_Path, app.Model_SHA256)
        inputs.pin(ROOT / app.Resolver_Path, app.Resolver_SHA256)
    inputs.pin(P6A / 'P609_Final_Model_Release_And_Design_Readiness.md')
    inputs.pin(B1 / 'P519_Model_Interval_AD_Interpretation_Consistency.csv')
    user_design, identities, scenarios = [], [], []
    performance_rows = []
    for task, prior in release.iterrows():
        p = performance.loc[task]
        d = downstream.loc[task]
        c = contract.loc[task]
        assert prior.Research_Deployment_ID == d.Research_Deployment_ID == p.Research_Deployment_ID
        manifests, runtime, replay = STAGES[prior.Deployment_Stage]
        signed = inputs.json(manifests)['Tasks'][task]
        assert signed['Model_ID'] == prior.Research_Deployment_ID
        assert signed['Protocol_ID'] == prior.Historical_Research_Protocol_ID == p.Historical_OOF_Protocol_ID
        native = ROOT / (signed.get('Bundle_Path') or signed['Native_Manifest_Path'])
        declared = signed.get('Bundle_SHA256') or signed['Native_Manifest_SHA256']
        assert declared == prior.Research_Deployment_SHA256
        native_bundle = inputs.json(native, declared)
        menu = components(inputs, native_bundle)
        task_apps = apps[apps.Task.eq(task)]
        assert set(prior.Existing_Application_Model_IDs.split('|')) == set(task_apps.Model_ID)
        assert set(prior.Existing_Application_SHA256s.split('|')) == set(task_apps.Model_SHA256)
        exact = task_apps[task_apps.Model_ID.eq(prior.Research_Deployment_ID)
                          & task_apps.Model_SHA256.eq(declared)]
        assert len(exact) == int(task == 'UL94_V0')
        task_oof = archive[archive.Task.eq(task)]
        task_ext = ext[ext.Task.eq(task)]
        assert task_oof.Model_ID.eq(prior.Historical_OOF_Model_ID).all()
        assert len(task_oof) == int(p.Historical_OOF_N)
        assert task_oof.Group_B_ID.nunique() == int(p.Historical_Group_B_N)
        assert len(task_ext) == int(p.Research_External_Scored_N)
        assert task_ext.Model_ID.eq(prior.Research_Deployment_ID).all()
        assert task_ext.Model_SHA256.eq(declared).all()
        if task == 'UL94_V0':
            runtime = ROOT / exact.Resolver_Path.iat[0]
        raw_replay = inputs.csv(replay)
        route_col = 'Route' if 'Route' in raw_replay else 'Branch'
        replay_routes = sorted(set(raw_replay.loc[raw_replay.Task.eq(task), route_col]) - {''})
        input_evidence = c.Genuine_Comparator_Path + ' | ' + c.Prediction_Timing
        entry = prior.to_dict()
        entry.update(Task=task, Signed_Native_Bundle=rel(native), Bound_Resolver=rel(inputs.pin(runtime)),
                     Bound_Resolver_SHA256=inputs.used[rel(runtime)]['SHA256'],
                     Native_Active_Route_Receipt=rel(replay), Native_Replay_Routes_JSON=encoded(replay_routes),
                     OOF_Routes_JSON=encoded(task_oof.Routing.value_counts().to_dict()),
                     External_Routes_JSON=encoded(task_ext.Route.value_counts().to_dict()),
                     Native_Component_Parameters_JSON=encoded(menu),
                     Native_Weight=native_bundle.get('Donor_Weight', native_bundle.get('Weight','')),
                     Historical_Identity_And_Input_Parameters=c.Estimator_Receipt,
                     Same_Identity_As_Original_Application=bool(len(exact)),
                     Baseline_Contract=input_evidence, OOF_Pooled=p.Historical_Pooled_OOF,
                     OOF_Fold_Mean=p.Historical_Fold_Mean, OOF_Fold_SD=p.Historical_Fold_SD,
                     Research_External_N=p.Research_External_Scored_N,
                     Research_External_Score=p.Research_External_Macro_F1 or p.Research_External_R2,
                     M06_Prior_State=d.M06_Prediction_Interval, M08_Prior_State=d.M08_SHAP,
                     Statistical_AD_Prior_State=d.Statistical_AD, Current_Update_Registry='F02 | F03 | F04',
                     Evaluation_Source=rel(PERF), App_Binding_Source=rel(APPS))
        identities.append(entry)

        for scene, allowed, n, note in (
            ('No_Measured_Matrix', 'Signed native role route; known-matrix branch not used',
             int(c.Rows)-int(c.Measured_Rows), 'Neat target masked. Modified fallback requires real role/structure/conditions.'),
            ('Retrospective_Matched_Matrix', 'Conditional native arm only with evidence and recorded condition', int(c.Measured_Rows),
             'Historical comparator can differ in provenance; Delta can use its definition as a subtractand.'),
            ('Prospective_Independent_Known_Matrix', 'Conditional native arm only when receipt establishes availability and exact matching',
             int(c.Strict_Preknown_Rows), 'Historical strict-tier counts do not establish independently timed external evidence.'),
        ):
            is_conditional = int(c.Measured_Rows) > 0
            if scene != 'No_Measured_Matrix' and not is_conditional:
                allowed = 'No measured-input route on this signed model'
            scenarios.append(dict(Task=task, Scope='Research', Scenario=scene, Model_ID=prior.Research_Deployment_ID,
                                  Model_SHA256=declared, Protocol_ID=signed['Protocol_ID'], Resolver=rel(runtime),
                                  Input_Use=allowed, Historical_Reference_Count=n,
                                  External_Strict_Preknown_N=0, Audit_Status='Confirmed_Compliant',
                                  Endpoint_Conditions_And_Contract=note+' '+input_evidence, Source=rel(INPUT_CONTRACT)))
        for row in task_apps.itertuples():
            scenarios.append(dict(Task=task, Scope='Original_Application', Scenario=row.Scenario, Model_ID=row.Model_ID,
                                  Model_SHA256=row.Model_SHA256, Protocol_ID=row.Protocol_ID, Resolver=row.Resolver_Path,
                                  Input_Use=row.Input_Contract, Historical_Reference_Count='',
                                  External_Strict_Preknown_N=0, Audit_Status='Confirmed_Compliant',
                                  Endpoint_Conditions_And_Contract='Original binding retained. Design designation unchanged.',
                                  Source=rel(APPS)))
        if task in DESIGN_TASKS:
            user_design.append(task)
        performance_rows.append(dict(Task=task, **p.to_dict(), Research_Deployment_SHA256=declared,
              Native_Component_Parameters_JSON=encoded(menu), Historical_Parameter_Receipt=c.Estimator_Receipt,
              Source_Route_Registry=rel(INPUT_CONTRACT), All_External_Strata_Source=rel(EXT_SCORE),
              All_External_Strata_Rows=int(strata.Task.eq(task).sum()),
              Historical_Evaluation_Boundary='Grouped historical development OOF with selection contact',
              External_Boundary='Supplementary same specimen scene comparison after past development exposure'))
    assert tuple(user_design)==DESIGN_TASKS
    write('F01_Final_12_Task_Model_Identity_Registry.csv', identities)
    write('F01_Research_And_Application_Scenario_Contract.csv', scenarios)
    write('Final_Scientific_Performance_Registry.csv', performance_rows)
    points = archive.assign(Evaluation='Historical_Group_Held_OOF', Evaluation_Model_ID=archive.Model_ID, Source_Receipt=rel(OOF))
    write('Figure_Research_OOF_Points.csv', points)
    write('Figure_Research_External_Points.csv', ext.assign(Evaluation='Supplementary_External', Source_Receipt=rel(EXT_KEYS)))


def historical_validation(inputs):
    ledgers = (
        (M04/'M04_Performance.csv', 'Information_Source_Ablation',
         'Fixed Compact ExtraTrees on common grouped cohort and arm-specific feature inputs', 'Records', 'Groups'),
        (M04/'M04_Baseline_Increment.csv', 'Matched_Matrix_Increment',
         'Paired historical baseline comparison, availability and tier definition on same keys', 'Records', 'Groups'),
        (M04/'M04_BDE_Inherited_Pairing.csv', 'DFT_PX_BDE_Increment',
         'PX05 fixed comparison, documented DFT/derived source tiers and common BDE cohort', 'N', 'Groups'),
        (M05/'M05_Dummy_Model_Comparison.csv', 'Matched_Fold_Dummy',
         'Same-fold archived research or application prediction versus training-fold Dummy', 'Model_N', 'Model_Group_Count'),
        (M05/'M05_Y_Zero_Distribution_Summary.csv', 'Exploratory_Y_Diagnostic',
         '999 exploratory within-training group perturbations per eligible endpoint; formal repeats 0 and p-value unavailable',
         None, None),
        (M05/'M05_Learning_Curve_Summary.csv', 'Nested_Group_Subset_Learning',
         'Fixed learner, whole Group-B subsampling, unchanged frozen held-out outer members', 'Actual_Train_Records_Mean',
         'Actual_Train_Groups_Mean'),
        (M05/'M05_Archived_Grouping_Sensitivity.csv', 'Archived_Grouping_Sensitivity',
         'Historical split/input/task roster; descriptive, unpaired with current Group-B', 'Historical_Records', None),
    )
    release = inputs.csv(RELEASE).set_index('Task')
    rows = []
    for path, family, contract, n_column, g_column in ledgers:
        source = inputs.csv(path)
        if family=='DFT_PX_BDE_Increment':
            source = source[source.Scope.eq('Common_Cohort')]
        if family=='Matched_Fold_Dummy':
            source = source[source.Scope.eq('Pooled_OOF')]
        for result in source.to_dict('records'):
            task = result['Task']
            exact = result['Model_ID']==release.at[task,'Historical_OOF_Model_ID']
            rows.append(dict(Task=task, Validation_Family=family, Evaluation_Model_ID=result['Model_ID'],
                 Scenario=result['Scenario'], Cohort=result['Cohort_ID'], Protocol_ID=result['Protocol_ID'],
                 Arm=result.get('Arm',result.get('Scope',result.get('Archive_Split',''))),
                 Research_Historical_OOF_Identity_Match=exact, Published_Research_Full_Roster_Refit_Validation=False,
                 Records=result.get(n_column,''), Groups=result.get(g_column,''),
                 Scope_Or_Training_Fraction=result.get('Requested_Group_Fraction',result.get('Evaluation_Protocol','')),
                 Formal_Repeats=result.get('Formal_Repeats',''), Exploratory_Repeats=result.get('Exploratory_Repeats',''),
                 Formal_P_Value=result.get('Formal_P_Value',''), Actual_New_Fits=0, Study_Contract=contract,
                 Scientific_Use='Exact prior OOF identity where matched. Preserve original independent endpoint, arm and roster.',
                 Source=rel(path), Source_Row_Key=encoded({k:result[k] for k in
                     ('Task','Model_ID','Cohort','Cohort_ID','Arm','Scope','Requested_Group_Fraction','Audit_Status') if k in result})))
    rows.append(dict(Task='Phase', Validation_Family='Formal_Randomization_Gate', Actual_New_Fits=0,
                     Formal_Repeats=0, Study_Contract='No defensible material-group exchangeability evidence',
                     Scientific_Use='Keep formal p-value unavailable. A new prespecified exchangeability contract and separately authorized budget would be required first.',
                     Source=rel(M05/'M05_Y_Group_Exchangeability.csv')))
    inputs.pin(M05/'M05_Y_Group_Exchangeability.csv')
    write('F07_Historical_Validation_Identity_Registry.csv', rows)


def material_requests(inputs):
    source = P6A/'P605_Minimal_Manual_Evidence_Requests.csv'
    requests = inputs.csv(source)
    assert requests.Request_ID.to_list()==['P605-R01','P605-R02']
    rows = []
    for row in requests.to_dict('records'):
        original=inputs.pin(ROOT/row['Prior_Source'],row['Prior_Source_SHA256'])
        rows.append(dict(**row, Input_Artifact=rel(original), New_SI_User_Provided=False,
                         Actual_Curation_Status='Missing_Evidence', New_Independent_Groups_Verified=0,
                         Required_Exact_Anchor='Original Table S1 with exact formulation names, component masses, resin denominator and roles',
                         Further_Action='Existing request awaiting actual SI; R01 and R02 are nonblocking for this phase',
                         Reoptimization_Eligibility='P607 gate not satisfied; preserve frozen database',
                         Request_Source=rel(source)))
    write('F08_Manual_Evidence_Status.csv', rows)

"""Read and reproduce M05 diagnostics without changing the scientific models."""

import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RESULTS = HERE.parent
M05 = RESULTS / 'V6_M04_M08_Final_Scientific_Validation' / 'M05_Model_Reliability'
M09 = RESULTS / 'V6_Final_Research_Model_Consolidation_and_M09_Design_Screening'
LB08 = (RESULTS / 'V6_M07_M09_Literature_Benchmark_And_Final_Screening_Preparation'
        / 'LB08_Additional_Statistical_Evidence')
FROZEN = RESULTS / 'V6_Final_Frozen_Modeling_Data'
TASKS = ['LOI', 'PHRR', 'THR', 'UL94_V0']
PILOT = (0, 1, 2, 3)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_csv(path):
    return pd.read_csv(path, encoding='utf-8-sig', keep_default_na=False, dtype=str)


def write(name, data):
    pd.DataFrame(data).to_csv(HERE / name, index=False, encoding='utf-8-sig')


def json_file(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def dump(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                             encoding='utf-8')


def verify_inputs():
    m05_index = M05 / 'M05_Artifacts_SHA256.csv'
    m09_index = M09 / 'Artifacts_SHA256.csv'
    frozen_index = FROZEN / 'V6_Final_Artifacts_SHA256.csv'
    expected = {}
    for manifest in (m05_index, m09_index, frozen_index):
        for row in read_csv(manifest).itertuples():
            expected[(ROOT / row.Path).resolve()] = row.SHA256
    use = [m05_index, m09_index, frozen_index]
    use += [M05 / item for item in (
        'm05_run.py', 'm05_finalize.py', 'test_m05_results.py', 'M05_Execution_Protocol.json',
        'M05_Y_Group_Inventory.csv', 'M05_Y_Group_Exchangeability.csv',
        'M05_Y_Exploratory_Replicates.csv', 'M05_Y_Exploratory_By_Fold.csv',
        'M05_Y_Zero_Distribution_Summary.csv', 'M05_Learning_Curve_Fold_Runs.csv',
        'M05_Learning_Curve_Summary.csv', 'M05_Learning_Curve_Training_Membership.csv')]
    use += [M09 / 'R03_Formal_Y_Scrambling_Status.csv', LB08 / 'R3_06_Exploratory_Y_Perturbation.csv']
    use += [FROZEN / item for item in ('data_v6_final_frozen.csv', 'Group_B_Final_Membership.csv',
        'V6_Final_Task_Eligibility.csv', 'V6_Final_Fold_Membership.csv',
        'V6_Final_Feature_Matrix_Schema.json', 'V6_Final_Feature_Matrices.npz')]
    rows = []
    for path in use:
        key = path.resolve()
        assert key.is_relative_to(ROOT) and key.exists(), path
        digest = sha(key)
        assert key not in expected or digest == expected[key], path
        rows.append(dict(Path=key.relative_to(ROOT).as_posix(), Bytes=key.stat().st_size, SHA256=digest,
                         Prior_Hash_Matched=key in expected))
    protocol = json_file(M05 / 'M05_Execution_Protocol.json')
    recorded = {r['Path']: r['SHA256'] for r in rows}
    assert protocol['Runner_SHA256'] == recorded[(M05 / 'm05_run.py').relative_to(ROOT).as_posix()]
    for key, digest in protocol['Inputs'].items():
        if key in recorded:
            assert recorded[key] == digest
    write('M11A_Consumed_Inputs_SHA256.csv', rows)
    return protocol


def load_m05():
    sys.path.insert(0, str(M05))
    try:
        import m05_run
    finally:
        sys.path.pop(0)
    return m05_run


def pair_counts(series):
    return int(sum(math.comb(int(n), 2) for n in series.value_counts()))


def compact_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def design(truth, membership, m05):
    """Quantify matching upper bounds without inferring exchangeability from counts."""
    db = read_csv(FROZEN / 'data_v6_final_frozen.csv').set_index('Record_ID')
    db_group = read_csv(FROZEN / 'Group_B_Final_Membership.csv').set_index('Record_ID')
    assert len(db) == len(db_group) == 599 and db.index.is_unique and db_group.index.is_unique
    original = read_csv(M05 / 'M05_Y_Group_Inventory.csv')
    r03 = read_csv(M09 / 'R03_Formal_Y_Scrambling_Status.csv')
    assert r03.set_index('Task').loc[TASKS].Formal_Repeats.eq('0').all()
    results, inventory = [], []
    for task in TASKS:
        local = truth.loc[truth.Task.eq(task)].copy()
        assert local.Record_ID.map(db_group.Group_B_ID).eq(local.Group_B_ID).all()
        local['Conditions'] = local.Conditions_JSON.map(lambda k: compact_json(json.loads(k or '{}')))
        for field in ('Curing_Agent', 'Loading_total_FR wt%', 'SMILES_main', 'SMILES_co',
                      'SMILES_Curing_Agent', 'Preparation_Method'):
            local[field] = local.Record_ID.map(db[field])
        local['Baseline_Presence'] = np.where(local.Baseline_Record_ID.ne(''), 'Named',
                                             np.where(local.Baseline_Value.ne(''), 'Value only', 'None'))
        local['Source'] = local.DOI.mask(local.DOI.eq(''), local.Reference)
        matched_frozen = membership.loc[(membership.Task.eq(task)) & membership.Split_Role.eq('outer_test')]
        matched_frozen = matched_frozen.set_index('Record_ID').Matched_Baseline_Record_ID
        local['Frozen_Matched_Baseline_ID'] = local.Record_ID.map(matched_frozen)
        assert local.Frozen_Matched_Baseline_ID.notna().all()
        fields = ['Source', 'Role', 'Conditions', 'Method_Label', 'Material_Class', 'Curing_Agent',
                  'Loading_total_FR wt%', 'Baseline_Presence', 'Preparation_Method']
        local['Matched_Recipe_Slot'] = local[fields].apply(lambda x: compact_json(list(x)), axis=1)
        local['Exact_Profile'] = local[[*fields, 'SMILES_main', 'SMILES_co', 'SMILES_Curing_Agent']].apply(
            lambda x: compact_json(list(x)), axis=1)
        local['Source_Role_Condition'] = local[['Source','Role','Conditions','Method_Label']].apply(
            lambda x: compact_json(list(x)), axis=1)
        task_inv = []
        for group, part in local.groupby('Group_B_ID'):
            exact = part.groupby('Exact_Profile').size()
            rec = dict(Task=task, Group_B_ID=group, Outer_Fold=part.Outer_Fold.iloc[0], Rows=len(part),
                       Sources=part.Source.nunique(), Source_Signature=compact_json(sorted(part.Source)),
                       Role_Count=part.Role.nunique(), Condition_Count=part.Conditions.nunique(),
                       Recipe_Slots=part.Matched_Recipe_Slot.nunique(),
                       Matching_Block_Signature=compact_json(sorted(part.Matched_Recipe_Slot)),
                       Exact_Profile_Rows_In_Duplicate_Clusters=int(exact[exact.gt(1)].sum()),
                       Baseline_Eligibility_Refs=part.loc[part.Baseline_Record_ID.ne(''), 'Baseline_Record_ID'].nunique(),
                       Baseline_Fold_Refs=part.loc[part.Frozen_Matched_Baseline_ID.ne(''), 'Frozen_Matched_Baseline_ID'].nunique(),
                       Baseline_Values_Without_ID=int(part.Baseline_Presence.eq('Value only').sum()))
            task_inv.append(rec)
        g = pd.DataFrame(task_inv)
        assert len(g) == local.Group_B_ID.nunique()
        old_g = original.loc[original.Task.eq(task)].set_index('Group_B_ID')
        assert g.Group_B_ID.map(old_g.Rows).astype(int).eq(g.Rows).all()
        loo = local.groupby('Source').Group_B_ID.nunique()
        rngs = [np.random.default_rng(m05.SEED + 1000*TASKS.index(task)+i) for i in range(1,1000)]
        patterns = [rng.choice([-1,1], size=len(g)) for rng in rngs]
        results.append(dict(Task=task, N=len(local), Group_B=len(g), Sources=local.Source.nunique(),
            Sources_Spanning_Multiple_Groups=int(loo.gt(1).sum()), Multi_Source_Groups=int(g.Sources.gt(1).sum()),
            Multi_Role_Groups=int(g.Role_Count.gt(1).sum()), Multi_Condition_Groups=int(g.Condition_Count.gt(1).sum()),
            Recipe_Condition_Count=local.Matched_Recipe_Slot.nunique(),
            Same_Size_Group_Pairs_Upper_Bound=pair_counts(g.Rows),
            Same_Source_Multiplicity_Pairs_Upper_Bound=pair_counts(g.Source_Signature),
            Same_Source_Role_Condition_Recipe_Baseline_Status_Pairs_Upper_Bound=pair_counts(g.Matching_Block_Signature),
            Within_Group_Hard_Condition_Pairs_Upper_Bound=sum(pair_counts(part.Source_Role_Condition)
                for _, part in local.groupby('Group_B_ID')),
            Exact_Input_Profile_Approximate_Duplicate_Rows=int(g.Exact_Profile_Rows_In_Duplicate_Clusters.sum()),
            Named_Baseline_Eligibility_Rows=int(local.Baseline_Record_ID.ne('').sum()),
            Named_Baseline_Fold_Rows=int(local.Frozen_Matched_Baseline_ID.ne('').sum()),
            Baseline_Value_Without_ID_Rows=int(local.Baseline_Presence.eq('Value only').sum()),
            Unique_Archived_Group_Sign_Patterns=len({y.tobytes() for y in patterns}),
            Validated_Group_Block_Assignments=0, Experimental_Randomization_Evidence='Missing_Evidence',
            Gate='Formal_Exchangeability_Not_Established'))
        inventory.extend(task_inv)
    slots = pd.DataFrame(inventory)
    # Signatures can remain in the full group inventory for independent reconstruction.
    write('M11A_Exchangeability_Group_Inventory.csv', slots)
    write('M11A_Exchangeability_Assessment.csv', results)
    return pd.DataFrame(results)


def freeze(protocol, assessment):
    locked = dict(Protocol='M11A_Fixed_Ridge_Pilot_And_Descriptive_M05_Reanalysis_v1',
        Technical_Pilot_Replicates=list(PILOT), Tasks=TASKS, Fold_Set='Primary_Group_B_Final',
        Input_SHA256_Receipt=sha(HERE / 'M11A_Consumed_Inputs_SHA256.csv'),
        Prespecified_Allowed_Predictors={t:protocol['Input_Order'][t] for t in TASKS},
        Regression_Statistic='Pooled outer OOF R2', Classification_Statistic='Pooled outer OOF macro-F1 at 0.5',
        Alpha=protocol['Ridge_Alpha'], Intercept='Train-target mean',
        Preprocessing=protocol['Training_Only_Preprocessing'], Legacy_Perturbation=protocol['Exploratory_Perturbation'],
        Learning_Curve_Method='Recompute fold/repeat summaries and match outer folds after averaging repeats',
        Null_Hypothesis='No predictive association under defensible design-constrained outcome reassignment after preserving experimentally relevant nuisance, block and pairing structure',
        Validated_Formal_Assignments={r.Task:r.Validated_Group_Block_Assignments for r in assessment.itertuples()},
        Formal_Repeats=0, Intended_Conditional_Family_Size=4, Adjustment='Holm conditional on valid tests; unavailable',
        Formal_Gate='Closed: archival associations and approximate matching do not establish invariance or symmetric errors',
        Closed_Gate_Leaves_P_Values_Missing=True,
        Technical_Numerical_Solves=20, Technical_Coefficient_Fits=80,
        Formal_Fits=0, Frozen_Released_Model_Fits=0)
    existing = HERE / 'M11A_Execution_Freeze.json'
    if existing.exists():
        assert locked == json_file(existing), 'Frozen diagnostic protocol changed'
    else:
        dump(existing.name, locked)


def pilot(m05, truth, membership, protocol, null, old_folds):
    x = m05.matrices()
    rows, pooled = [], []
    seconds = perf_counter()
    for task_idx, task in enumerate(TASKS):
        names = protocol['Input_Order'][task]
        assert names == list(x[task].columns)
        assert set(names) <= m05.CORE_FIELDS
        assert not any(fragment in name.casefold().replace('_','') for name in names for fragment in (
            'baseline','epmatrix','delta','target','recordid','groupb','doi','reference',
            'preparation','synergy','bde','thermalendpoint'))
        groups = sorted(truth.loc[truth.Task.eq(task), 'Group_B_ID'].unique())
        seeds = [m05.SEED + 1000*task_idx + rep for rep in PILOT]
        signs = pd.DataFrame(np.column_stack([np.ones(len(groups),dtype=np.int8)] +
            [np.random.default_rng(seed).choice([-1,1],size=len(groups)) for seed in seeds[1:]]), index=groups)
        y_pooled, p_pooled = [], []
        for fold, train, held in m05.check_folds(truth, membership, task):
            y = train.Target.to_numpy()
            sampled = m05.disturbances(task, y, signs.loc[train.Group_B_ID].to_numpy())
            assert np.allclose(sampled[:,0], y, rtol=0, atol=1e-12)
            sampled[:,0] = y
            start = perf_counter()
            pred = m05.ridge(x[task].loc[train.Record_ID], x[task].loc[held.Record_ID], sampled)
            elapsed = perf_counter() - start
            assert np.isfinite(pred).all()
            scores = m05.primary_many(task, held.Target.to_numpy(), pred)
            y_pooled.append(held.Target.to_numpy())
            p_pooled.append(pred)
            for idx, (rep, score, seed) in enumerate(zip(PILOT, scores, seeds)):
                archived = old_folds.loc[(task, int(fold), rep)]
                assert int(archived.Seed) == seed
                assert int(archived.Train_Records) == len(train) and int(archived.Held_Records) == len(held)
                assert np.isclose(float(archived.Primary), score, rtol=0, atol=1e-9)
                rows.append(dict(Task=task, Outer_Fold=int(fold), Replicate=rep, Seed=seed,
                    Train_Records=len(train), Train_Groups=train.Group_B_ID.nunique(), Held_Records=len(held),
                    Held_Groups=held.Group_B_ID.nunique(), Feature_Count=len(names),
                    Recomputed_Primary=score, Archived_Primary=float(archived.Primary),
                    Abs_Error=abs(score-float(archived.Primary)),
                    Distinct_Train_Labels=np.unique(sampled[:,idx]).size,
                    Train_Group_Overlap=0, Shared_Batch_Seconds=elapsed if rep==0 else None,
                    New_Coefficient_Fits=1, New_Preprocessor_Fits=int(rep==0), New_Batched_Solves=int(rep==0)))
        for rep, score in zip(PILOT, m05.primary_many(task, np.concatenate(y_pooled), np.vstack(p_pooled))):
            archived = float(null.loc[(task, rep)].Pooled_Primary)
            assert np.isclose(archived, score, rtol=0, atol=1e-9)
            pooled.append(dict(Task=task, Replicate=rep, Recomputed_Primary=score, Archived_Primary=archived,
                               Abs_Error=abs(score-archived)))
    table = pd.DataFrame(rows)
    assert (len(table), table.New_Preprocessor_Fits.sum(), table.New_Batched_Solves.sum()) == (80, 20, 20)
    write('M11A_Technical_Pilot_Fold_Results.csv', table)
    write('M11A_Technical_Pilot_Pooled_Results.csv', pooled)
    return table, perf_counter() - seconds


def archive_null():
    null = read_csv(M05 / 'M05_Y_Exploratory_Replicates.csv')
    folds = read_csv(M05 / 'M05_Y_Exploratory_By_Fold.csv')
    for table in (null, folds):
        table['Replicate'] = table.Replicate.astype(int)
    folds['Outer_Fold'] = folds.Outer_Fold.astype(int)
    assert len(null) == 4000 and not null.duplicated(['Task','Replicate']).any()
    assert len(folds) == 20000 and not folds.duplicated(['Task','Outer_Fold','Replicate']).any()
    assert set(null.Task) == set(folds.Task) == set(TASKS)
    assert null.groupby('Task').Replicate.apply(lambda s:set(s)==set(range(1000))).all()
    assert null.Formal_P_Value.eq('').all()
    null['Pooled_Primary'] = null.Pooled_Primary.astype(float)
    null['Metric'] = np.where(null.Task.eq('UL94_V0'), 'OOF_Macro_F1', 'OOF_R2')
    null['Display_Class'] = np.where(null.Replicate.eq(0), 'Observed diagnostic', 'Exploratory perturbation')
    null['Source_Path'] = (M05 / 'M05_Y_Exploratory_Replicates.csv').relative_to(ROOT).as_posix()
    write('M11A_YScrambling_Null_Distribution.csv', null)
    return null.set_index(['Task','Replicate']), folds.set_index(['Task','Outer_Fold','Replicate'])


def summary(null, assessment):
    archived = read_csv(M05 / 'M05_Y_Zero_Distribution_Summary.csv').set_index('Task')
    lb08 = read_csv(LB08 / 'R3_06_Exploratory_Y_Perturbation.csv').set_index('Task')
    rows = []
    for task, p in null.groupby(level='Task', sort=False):
        p = p.droplevel('Task')
        observed = p.loc[0, 'Pooled_Primary']
        exploratory = p.loc[1:, 'Pooled_Primary']
        assert len(exploratory) == 999
        lower, upper = exploratory.quantile([.025,.975])
        tail = exploratory.ge(observed).mean()
        metrics = [observed, exploratory.mean(), lower, upper, tail]
        for historical in (archived, lb08):
            observed_history = historical.loc[task, ['Observed_Primary','Perturbed_Mean','Perturbed_Q025',
                                        'Perturbed_Q975','Descriptive_Tail_Fraction_Not_P_Value']].astype(float)
            assert np.allclose(metrics, observed_history, atol=1e-12, rtol=0)
        rows.append(dict(Task=task, Model_ID=p.Model_ID.iloc[0], Metric=p.Metric.iloc[0],
            Observed_Primary=observed, Cohort_N=int(assessment.set_index('Task').loc[task,'N']),
            Exploratory_Repeats=999, Exploratory_Mean=exploratory.mean(), Exploratory_SD=exploratory.std(ddof=1),
            Exploratory_Q025=lower, Exploratory_Median=exploratory.median(), Exploratory_Q975=upper,
            Exploratory_Tail_Fraction_Not_P_Value=tail, Formal_Effective_Repeats=0,
            Formal_Null_Mean=None, Formal_Null_SD=None, Formal_Null_Q025=None, Formal_Null_Q975=None,
            Formal_P_Value=None, Holm_Adjusted_P_Value=None, New_Formal_Fits=0,
            Observed_Technical_Fits=5, Exploratory_Technical_Fits=15, Historical_Exploratory_Logical_Fits=4995,
            Audit_Status='Missing_Evidence', Reason='No defensible outcome exchangeability/randomization across or within Group-B'))
    write('M11A_YScrambling_P_Values.csv', rows)
    return pd.DataFrame(rows)


def learning(membership):
    runs = pd.read_csv(M05 / 'M05_Learning_Curve_Fold_Runs.csv', encoding='utf-8-sig')
    prior = pd.read_csv(M05 / 'M05_Learning_Curve_Summary.csv', encoding='utf-8-sig')
    members = read_csv(M05 / 'M05_Learning_Curve_Training_Membership.csv')
    members['Outer_Fold'] = members.Outer_Fold.astype(int)
    members['Repeat'] = members.Repeat.astype(int)
    members['Requested_Group_Fraction'] = members.Requested_Group_Fraction.astype(float)
    identity = ['Task', 'Outer_Fold', 'Requested_Group_Fraction', 'Repeat']
    valid = runs.loc[runs.Status.eq('Complete')].set_index(identity)
    assert len(valid) == 560 and valid.index.is_unique
    assert not members.duplicated(identity + ['Record_ID']).any()
    assert members.groupby(identity).Group_B_ID.nunique().eq(valid.Train_Group_Count).all()
    assert members.groupby(identity).size().eq(valid.Train_Records).all()
    held = membership.loc[membership.Split_Role.eq('outer_test'), ['Task','Outer_Fold','Group_B_ID']].drop_duplicates()
    held['Outer_Fold'] = held.Outer_Fold.astype(int)
    assert members.merge(held,on=['Task','Outer_Fold','Group_B_ID']).empty
    prior = prior.set_index(['Task','Requested_Group_Fraction'])
    rows, fold_rows = [], []
    for task, t in valid.reset_index().groupby('Task', sort=False):
        per_fold = t.groupby(['Outer_Fold', 'Requested_Group_Fraction']).agg(
            Train_Groups_Mean=('Train_Group_Count','mean'), Score_Mean=('Primary','mean'),
            Score_Repeat_SD=('Primary','std'), Repeats=('Primary','size')).reset_index()
        scores = per_fold.pivot(index='Outer_Fold',columns='Requested_Group_Fraction',values='Score_Mean')
        for row in per_fold.itertuples():
            fold_rows.append(dict(Task=task, Outer_Fold=row.Outer_Fold, Requested_Group_Fraction=row.Requested_Group_Fraction,
                Actual_Train_Groups=row.Train_Groups_Mean, Fold_Mean_Score=row.Score_Mean, Within_Fold_Repeat_SD=row.Score_Repeat_SD,
                Repeats=row.Repeats, Gain_From_Fraction_075=(row.Score_Mean-scores.loc[row.Outer_Fold,.75])
                if row.Requested_Group_Fraction==1. else None))
        for fraction, p in t.groupby('Requested_Group_Fraction'):
            prev = prior.loc[(task, fraction)]
            assert np.isclose(p.Primary.mean(),prev.Score_Mean) and np.isclose(p.Primary.std(),prev.Score_SD)
            gain = scores[1.] - scores[.75]
            rows.append(dict(Task=task, Requested_Group_Fraction=fraction,
                Primary_Metric='Macro-F1' if task=='UL94_V0' else 'R2',
                Actual_Train_Groups_Mean=p.Train_Group_Count.mean(), Actual_Train_Groups_Min=p.Train_Group_Count.min(),
                Actual_Train_Groups_Max=p.Train_Group_Count.max(), Actual_Train_Records_Mean=p.Train_Records.mean(),
                Score_Mean=p.Primary.mean(), Score_SD=p.Primary.std(),
                Between_Outer_Fold_SD=scores[fraction].std(), Outer_Folds=len(scores), Number_Of_Fold_Replicates=len(p),
                Last_Step_Signed_Gain=gain.mean() if fraction==1. else None,
                Last_Step_Gain_SD=gain.std() if fraction==1. else None,
                Last_Step_Positive_Outer_Folds=int(gain.gt(0).sum()) if fraction==1. else None,
                Interpretation='Descriptive SD across reused folds/groups; not a standard error or plateau test'))
    write('M11A_Learning_Curve_Evaluation.csv', rows)
    write('M11A_Learning_Curve_Foldwise_Summary.csv', fold_rows)
    return pd.DataFrame(rows)


def report(assessment, statistics, curve, pilot_results, duration):
    intro = '''# M11-A 置换可交换性与固定估计器诊断

正式可交换性门禁在本轮仍无法建立。正式置换、原始 p 值和 Holm 校正 p 值分别为 0 次、NA 和 NA。沿用 999 次每任务的探索性训练端扰动，保留其得分分布、均值、样本标准差、分位数及描述性尾部比例。

## 零假设与可交换性

候选零假设是在预先规定的材料、来源、配方与实测条件约束下，重分配结果不会改变联合分布，也不会提供可泛化的结构–条件预测信息。正式置换需要一个对零假设联合分布保不变的设计。Group-B 是防泄漏连接分量。它可以跨来源聚合相同主剂或共同对照，也可以把条件、加载量和材料不同的试样连起来，因而不能从其分组目的推导可交换性。

逐行打乱会拆解来源、实验系列、组内条件及基体依赖。组间整向量交换需要可比较且具有明确映射的测量设计、同角色和条件序列，以及整个响应向量的可交换性。组内交换需要相应配方分派或误差交换机制，不能仅因同源、同组或相同厚度而假定。条件残差置换或符号翻转还必须验证合适的干扰模型及条件误差分布对称性。冻结结构化字段缺少足以建立精确交换映射的物理试样、重复测量和分派合同。相同来源及配方指纹只用于计数近似匹配，不能证明独立或可交换。

现有 M05 每次为训练组抽一个符号。回归围绕对应外训记录加权均值反射，分类在同组整体互补 0/1。每折外测标签保持原值；回归反射不同折中心可不同，分类互补可改变先验，反射还可能生成物理范围之外的调试标签。这些计算回答固定诊断器对训练标签破坏的敏感性。对观察值的尾部比例只能描述这套扰动，不能作为 p 值。与正式检验相关的 19,980 次估计器预算未消耗。

如获得事先明确的可交换设计，可冻结合法变换群和评分统计量，按实际纳入的有效随机抽样数 B，以 (1 + 至少同等极端次数) / (1 + B) 计算 Monte Carlo p 值，并在四个预声明任务内进行 Holm 顺序校正。若可枚举全部合法变换，则应使用其确切离散参考分布。

## 冻结诊断与技术测试

复用 M05 低维 Pred-A 固定 Ridge（α=12），每个原冻结 Group-B 外折仅以外训拟合有限值中位数、中心和尺度。诊断预测量包括投料、合法理论元素、材料存在性、已知固化测试条件与固定 RDKit 描述符。固定白名单与实际矩阵序一致，目标、派生目标、基体实测量、DOI、试样 ID 和分组键均不进入模型。组和来源只用于划分与证据审查。回归统计量为合并外折 R²，UL94 为固定 0.5 阈值的宏 F1，诊断输出未经概率校准。

每任务复算原真标签与第一至第三个探索性扰动，共 20 次训练预处理、20 个多右端项线性系统求解以及 80 个逻辑系数拟合。其中 20 个为真实对照、60 个为技术扰动，归档的其他扰动没有重算。技术工作与正式科研模型拟合分开登记。四个评估队列均确认同一 Group-B 无外训/外测交叉。\n'''
    notes = [intro, f'80 个逐折得分与 16 个合并得分均匹配归档。逐折最大绝对差 '
             f'{pilot_results.Abs_Error.max():.3g}，本次诊断循环耗时 {duration:.3f} 秒。\n',
             '## 记录级证据\n']
    for r in assessment.itertuples():
        notes.append(f'- {r.Task} 共 {r.N} 条、{r.Group_B} 组和 {r.Sources} 个来源。'
            f'{r.Multi_Source_Groups} 组跨来源，{r.Multi_Condition_Groups} 组条件字段不一致，'
            f'{r.Sources_Spanning_Multiple_Groups} 个来源分布在多个 Group-B。只按相同组大小得到 '
            f'{r.Same_Size_Group_Pairs_Upper_Bound} 对，进一步要求同来源、角色、方法、已登记条件、固化剂、载量及基体证据状态后为 '
            f'{r.Same_Source_Role_Condition_Recipe_Baseline_Status_Pairs_Upper_Bound} 对。'
            f'这些是计数上界，未核实任何可推断的分派。999 次历史符号抽样中有 '
            f'{r.Unique_Archived_Group_Sign_Patterns} 个不同符号模式。')
    notes += ['\n[可交换性汇总](M11A_Exchangeability_Assessment.csv) · [逐组证据](M11A_Exchangeability_Group_Inventory.csv) · '
              '[拟合及检验明细](M11A_YScrambling_P_Values.csv)\n', '## 学习曲线\n',
              '继承固定 Ridge 的七项任务曲线。25%、50%、75% 各有五个组抽样重复，100% 使用每折全部外训组一次。'
              '曲线改用实际训练组均值，保留组数范围、训练样本数、合并重复 SD 和五个外折均值的 SD。'
              '最后一步以每个外折的 100% 得分减去该折 75% 的重复均值，五折差值只作描述。'
              '各级复用相同外测组，且训练集相互依赖，因此误差条不作为置信区间，也不以最后一步变化小断定平台。\n']
    for r in curve.loc[curve.Requested_Group_Fraction.eq(1.)].itertuples():
        notes.append(f'- {r.Task} 在全训练规模上平均 {r.Actual_Train_Groups_Mean:.1f} 组，'
            f'由 75% 到 100% 的配对外折均值变化 {r.Last_Step_Signed_Gain:+.4f}，'
            f'五折差值 SD {r.Last_Step_Gain_SD:.4f}。')
    notes += ['\n[学习曲线数据](M11A_Learning_Curve_Evaluation.csv) · '
              '[逐折学习曲线](M11A_Learning_Curve_Foldwise_Summary.csv) · '
              '[锁定合同](M11A_Execution_Freeze.json) · [输入哈希](M11A_Consumed_Inputs_SHA256.csv)\n']
    (HERE / 'M11A_Permutation_Protocol_And_Exchangeability_Report.md').write_text('\n'.join(notes), encoding='utf-8')


def main():
    protocol = verify_inputs()
    m05 = load_m05()
    truth, membership = m05.frozen_inputs()
    assessment = design(truth, membership, m05)
    freeze(protocol, assessment)
    null, old_folds = archive_null()
    with threadpool_limits(limits=1):
        trials, duration = pilot(m05, truth, membership, protocol, null, old_folds)
    stats = summary(null, assessment)
    curve = learning(membership)
    report(assessment, stats, curve, trials, duration)
    print('PASS frozen input receipts, actual frozen folds, input order and leakage guards')
    print(f'PASS {len(null)} pooled archive rows and {len(old_folds)} fold archive rows')
    print(f'PASS {len(trials)} pilot fits, 20 multi-RHS solves, 20 training-only preprocessors, 16 pooled metrics; {duration:.3f}s')
    print(f'PASS {len(curve)} learning-curve rows and 560 original complete runs')
    print('Formal effective permutations 0. Technical observed fits 20; technical exploratory fits 60. Released model fits 0.')
    print(assessment[['Task','Group_B','Same_Source_Role_Condition_Recipe_Baseline_Status_Pairs_Upper_Bound']].to_string(index=False))


if __name__ == '__main__':
    main()

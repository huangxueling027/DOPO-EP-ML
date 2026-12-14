"""Prepare M06 report, analytical figures and verified artifacts from saved predictions."""
import argparse

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from m06_common import HERE, P1, ROOT, STAGE, csv_in, csv_out, json_in, json_out, rel, sha


TASK_LABELS = {'LOI':'LOI', 'PHRR':'PHRR', 'THR':'THR', 'Tg':'DMA Tg', 'TS_MPa':'TS',
               'FS_MPa':'FS', 'Char_yield':'CY700', 'Delta_LOI':'ΔLOI', 'Delta_PHRR':'ΔPHRR',
               'Delta_THR':'ΔTHR', 'Delta_CY':'ΔCY'}
TASK_UNITS = {'LOI':'vol. percentage points','PHRR':'kW/m²','THR':'MJ/m²','Tg':'°C',
              'TS_MPa':'MPa','FS_MPa':'MPa','Char_yield':'mass percentage points',
              'Delta_LOI':'vol. percentage points','Delta_PHRR':'kW/m²','Delta_THR':'MJ/m²','Delta_CY':'mass percentage points'}


def protocol():
    rules = HERE/'M06_Deployment_Interval_Rules.csv'
    domain = STAGE/'M08_SHAP_Applicability_Domain'
    application = json_in(HERE/'M06_App_Fit_Preregistration.json')
    json_out(HERE/'M06_Uncertainty_Protocol.json', {
        'Nominal_Coverage':0.9, 'Alpha':0.1,
        'Residual':'Observed minus held-group original-scale point prediction; absolute value for interval width',
        'Weight':'Each residual weighted 1/n of its Group-B in calibration; every Group-B has equal total weight',
        'Half_Width':'Smallest observed absolute error attaining 0.9 of combined residual weight; at least 8 distinct calibration groups',
        'Interval':'Prediction +/- half width in original units; untruncated and symmetric',
        'Calibration_Separation':'Each evaluated outer interval width uses only group-held inner validation residuals of the matching outer training rows. Candidate or weight selection can still use those same inner predictions.',
        'Metrics':'PICP = row fraction inside inclusive limits; equal-group PICP = mean of group-level PICP; MPIW = row mean upper-minus-lower; Coverage error = PICP minus 0.9.',
        'Application_Assessment':'Same recipe as actual M02 released joblib. Frozen held-group refits with train-fold preprocessor and candidate, while candidate selected on same historical library.',
        'Research_Assessment':'Center = exactly registered historical outer OOF forecast; interval = matching native archive inner route when reconstruction is supported; no transfer of calibration residuals across routes.',
        'Reliability_Bins':'Ten equal-width bins [left,right), final bin right-inclusive; empty bins contribute zero; ECE weights by bin rows',
        'Classification_Historical_Threshold':0.5,
        'Intervals_Are_Empirical_Only':True,
        'Coverage_Guarantee':False,
        'Do_Not_Use': 'External outcome labels, alternate scenario widths, OOF bootstrap confidence limits as point intervals, Y clipping, post hoc width/threshold tuning',
        'Fit_Inputs_SHA256': application['Inputs'],
        'Additional_Input_SHA256': {rel(f):sha(f) for f in [
            P1/'P102_Research_Model_Scenario_Registry.csv', P1/'P108_Final_Research_OOF.csv',
            domain/'M08_AD_Per_Record.csv', domain/'M08_Applicability_Domain_Freeze.json']},
        'Runtime':{'Entry_Point':'m06_intervals.py:predict_with_interval(task,scene,payload)',
                   'Rules_SHA256':sha(rules), 'Raw_Resolver_SHA256':sha(P1/'p1_apply.py'),
                   'Acceptance':'Original P104 payload, release and hard range checks first; no cross-binding fallback',
                   'Model_Digest_Per_Binding':'M06_Deployment_Interval_Rules.csv',
                   'Report_AD_Separately':True, 'Guaranteed_Coverage':False}
    })


def reliability_plot():
    bins = csv_in(HERE/'M06_UL94_Reliability_Bins.csv')
    metrics = csv_in(HERE/'M06_UL94_Probability_Evaluation.csv').query('Outer_Fold == "Pooled"').iloc[0]
    pooled = bins[bins.Outer_Fold.eq('Pooled')]
    fig, (ax, bars) = plt.subplots(2,1,figsize=(5.8,6.3),sharex=True,gridspec_kw={'height_ratios':[3,1]},layout='constrained')
    for _, block in bins[bins.Outer_Fold.ne('Pooled')].groupby('Outer_Fold'):
        view = block[block.Rows.astype(int).gt(0)]
        ax.plot(view.Mean_Probability.astype(float),view.Observed_Fraction.astype(float),c='#a2afbd',lw=.8,alpha=.5)
    ax.plot([0,1],[0,1],'--',c='#626a73',lw=1,label='Perfect calibration')
    ax.plot(pooled.Mean_Probability.astype(float),pooled.Observed_Fraction.astype(float),'-o',c='#0d6685',
            linewidth=2,markersize=4,label='Pooled Group-B OOF')
    ax.set(xlim=(0,1),ylim=(0,1),ylabel='Observed V-0 fraction',
           title=f'UL94 V-0 reliability  |  n={metrics.Rows}, {metrics.Groups} groups')
    ax.legend(loc='upper left',frameon=False)
    ax.text(.97,.035,f'Brier {float(metrics.Brier):.3f}   ECE {float(metrics.ECE):.3f}',transform=ax.transAxes,ha='right',color='#303944')
    bars.bar(pooled.Lower.astype(float)+.05,pooled.Rows.astype(int),width=.089,color='#a6d5e1')
    bars.set(xlabel='Calibrated V-0 probability',ylabel='Rows',xticks=np.arange(0,1.01,.1))
    for extension in ('svg','pdf'):
        fig.savefig(HERE/f'M06_UL94_Reliability.{extension}')
    plt.close(fig)


def interval_plot(pooled):
    fig, (ax, breadth) = plt.subplots(1,2,figsize=(10.4,5.6),sharey=True,
                                      gridspec_kw={'width_ratios':[1.35,1]},layout='constrained')
    tasks = list(TASK_LABELS)
    styles = {
        'Research_Archive_Exact_Route':('Research archive','o','#266781',-.14),
        'Application_Fixed_Recipe':('Released recipe diagnostic','s','#bb642f',.14)}
    for category,(label,marker,color,offset) in styles.items():
        subset = pooled[pooled.Study.eq(category)].set_index('Task')
        keys = [task for task in tasks if task in subset.index]
        y = np.array([tasks.index(task) for task in keys])+offset
        records = subset.loc[keys]
        ax.scatter(records.PICP.astype(float),y,label=label,marker=marker,c=color,s=36)
        breadth.scatter(records.Scope_Fraction.astype(float),y,marker=marker,c=color,s=36)
    ax.axvline(.9,c='#596370',linestyle='--',lw=1)
    for panel in (ax,breadth):
        panel.grid(axis='y',color='#e1e7ec',linewidth=.7)
        panel.spines[['right','top']].set_visible(False)
    ax.set(yticks=range(len(tasks)),yticklabels=list(TASK_LABELS.values()),xlim=(.81,1.01),xlabel='Empirical PICP')
    ax.invert_yaxis()
    breadth.set(xlim=(0,1.03),xlabel='Evaluable share of formal cohort')
    ax.legend(loc='lower left',frameon=False,fontsize=8)
    fig.suptitle('Internal regression prediction intervals by protocol')
    for extension in ('svg','pdf'):
        fig.savefig(HERE/f'M06_Regression_Interval_Coverage.{extension}')
    plt.close(fig)


def build_budget():
    freeze = json_in(HERE/'M06_App_Fit_Preregistration.json')
    budget = []
    for task, plan in freeze['Tasks'].items():
        path = HERE/'App_Interval_Checkpoints'/task/'fit_units.jsonl'
        import json
        tape = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        checkpoints = list(path.parent.glob('outer_*_inner_*.json'))
        if not checkpoints:
            checkpoints = [file for file in path.parent.glob('*.json')]
        spent = sum(int(row['Fit_Units']) for row in tape)
        assert tape[-1]['Cumulative']==spent==plan['Maximum_Units']
        assert len({row['Partition'] for row in tape})==len(tape)==len(checkpoints)==30
        budget.append(dict(Task=task,Protocol='Application_Fixed_Recipe', Frozen_Partitions=30,
                           Complete_Partitions=len(checkpoints), Frozen_Fit_Units=plan['Maximum_Units'], Actual_Fit_Units=spent,
                           Selector=sum(row['Feature_Selector'] for row in tape), Estimator=sum(row['Estimator_Constituents'] for row in tape),
                           Target_Scaler=sum(row['Target_Scaler'] for row in tape), Scope='No reselection; seed 42', Ledger=rel(path)))
    for name in ('Native_UL94_Calibration','Research_Archive_Intervals','Delta_LOI_Delta_CY_Deployment_Inner_Archive'):
        budget.append(dict(Task='Multiple',Protocol=name,Actual_Fit_Units=0,Scope='Archive reuse or interval statistics only'))
    assert sum(row['Actual_Fit_Units'] for row in budget)==600
    csv_out('M06_Fit_Budget.csv',budget)


def report(pooled):
    measures = csv_in(HERE/'M06_UL94_Probability_Evaluation.csv').query('Outer_Fold == "Pooled"').iloc[0]
    deployment = csv_in(HERE/'M06_Deployment_Interval_Rules.csv')
    points = csv_in(HERE/'M06_Regression_Interval_OOF.csv')
    app = pooled[pooled.Study.eq('Application_Fixed_Recipe')].set_index('Task')
    research = pooled[pooled.Study.eq('Research_Archive_Exact_Route')].set_index('Task')
    rows = []
    for task, label in TASK_LABELS.items():
        a = app.loc[task] if task in app.index else None
        b = research.loc[task]
        summary = (f"- {label} 科研归档 {b.Records}/{b.Formal_Scope_Records} 条、{b.Groups} 组，"
                   f"覆盖率 {float(b.PICP):.1%}，平均宽度 {float(b.MPIW):.2f} {TASK_UNITS[task]}。")
        if a is not None:
            summary += (f" 发布配置诊断 {a.Records} 条、{a.Groups} 组，覆盖率 {float(a.PICP):.1%}，"
                        f"平均宽度 {float(a.MPIW):.2f} {TASK_UNITS[task]}。")
        else:
            summary += " 应用同型号只获得发布选型内的经验宽度，缺少另行外折区间评价。"
        rows.append(summary)
    content = f"""# M06 概率校准与回归预测不确定性

## UL94 概率

采用冻结科研协议 HC04 Selected Fusion 的原概率。逐个外折复核两条分类路径，原校准器使用该外训中的 Group-B 隔离预测对截尾 log-odds 拟合逻辑曲线。复算外折概率的逐记录合成，按保存权重合并。最终发布的 Pred-A 有独立的全队列重拟合校准工件，历史折外结果是同协议的内库开发评价。候选和融合权重此前已在此库开发。

580 条、120 组的合并 OOF 在固定阈值 0.5 时，Brier {float(measures.Brier):.4f}，ECE {float(measures.ECE):.4f}，ROC-AUC {float(measures.ROC_AUC):.4f}，AP {float(measures.Average_Precision):.4f}，Macro-F1 {float(measures.Macro_F1):.4f}，平衡准确率 {float(measures.Balanced_Accuracy):.4f}。混淆矩阵依序为 TN {measures.TN}、FP {measures.FP}、FN {measures.FN}、TP {measures.TP}。ECE 用 10 个等宽概率箱，按箱内记录数加权。逐折可靠性曲线可见差异，单个概率仍需结合适用域。

## 回归经验区间

区间以原量纲预测为中心，半宽取当前外训内组隔离误差绝对值的组等权 90% 加权分位数，每个 Group-B 的总权重相等。最低支持为 8 个校准组，科学报告保留原区间端点。PICP 使用包含端点的观测覆盖率，另报等组 PICP，MPIW 为行加权平均全宽，实际覆盖误差为 PICP 减 0.90。90% 是经验目标，现有训练间相关、候选选型及同库历史开发使覆盖率仍取决于预测场景、组归属和适用域。没有可交换的新分子保证。

科研区间中心使用实际冻结 OOF，校准残差使用同路径的原内训预测。合并 {len(points.query('Study == "Research_Archive_Exact_Route"')):,} 条可匹配记录。PHRR 为匹配基体路径，THR 为 Neat 路径，TS、FS 为匹配基体路径。ΔCY 一折全路径，其余仅匹配基体路径。档案不足的其他路由保留未评议状态。有些候选或融合权重依据这些内训预测选择，外折覆盖需据此解释。ΔLOI 的五折历史科研模型使用比较基体特征，450 条有实测基体历史来源支持，其中严格 39 条、历史条件 411 条。这一输入证据单列，应用 Pred-C 保持其无基体合同。

应用诊断额外运行 270 个既定分割的固定发布配置，没有新一轮候选选择。对每个外折使用该外训的五个内折估计半宽。发布配置来源于已经用过本库的开发，诊断中心来自同配置的留出组模型。后续真实输入由 P104 全库训练模型产生点预测，利用同配置组外误差加经验半宽。两种输出科学对象及拟合成员分开报告。

{chr(10).join(rows)}

## 场景、适用域及应用接口

两类区间分别按外折、M08 训练折适用域、基体可用性和有相关记录的热流分层。应用诊断另有训练数值支持代理，M08 结构和物理支持独立报告。按域跨模块绑定 Task、Model_ID、Outer_Fold、Record_ID，再核对模型、物理队列、Group-B 和冻结目标。ΔLOI 记载了旧注册的场景命名与实际比较基体依赖。热流只有数据支持时才解释，并结合数量，避免把历史热流比较解释为因果。

{int(deployment.Status.eq('Available_Empirical_Only').sum())} 个回归发布绑定可提供经验区间。9 个固定无基体发布配置有留出覆盖评价。优化发布 ΔLOI 和 ΔCY 使用精确发布方案的组隔离选型预测得到经验半宽，缺少独立区间 OOF 诊断。三个严格基体 Pred-B 发布绑定缺少同场景校准，不能使用其他绑定的半宽。

`m06_intervals.py:predict_with_interval(task,scene,payload)` 先由 P104 原始输入解析器验证任务、场景、物理及数值合同，再按原量纲结果添加精确 Model_ID 对应的经验区间。对缺失规则、有误哈希或不合格输入停止。模型和宽度规则均绑定 SHA-256。区间使用者仍应同时评价 M08 适用域；当前 M07 准入条件未满足，未读取外部结果调整概率、阈值或区间。

## 计算和复核

合计 600 个新增计数单位，包含 270 次折内预处理特征排序、270 个基础估计器和 60 次目标缩放。UL94、科研原路径及两个新增 Δ 部署区间复用已保存的受控预测，增加 0 次拟合。

图表数据见 `M06_UL94_Reliability_Bins.csv`、`M06_UL94_Probability_Evaluation.csv`、`M06_Regression_Interval_Figure_Data.csv` 与 `M06_Regression_Interval_Evaluation.csv`。运行合同见 `M06_Uncertainty_Protocol.json`，逐条审计见概率、区间、校准残差和模型路线登记表。
"""
    (HERE/'M06_Final_Report.md').write_text(content,encoding='utf-8')


def verify_hashes():
    path = HERE/'M06_Artifacts_SHA256.csv'
    entries = csv_in(path)
    for row in entries.itertuples():
        candidate = ROOT/row.Path
        assert candidate.resolve().is_relative_to(HERE) and str(candidate.stat().st_size)==row.Bytes
        assert sha(candidate)==row.SHA256
    return len(entries)


def manifest():
    rows = []
    for path in sorted(HERE.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts and path.name!='M06_Artifacts_SHA256.csv':
            assert path.resolve().is_relative_to(HERE) and path.suffix not in {'.pyc','.tmp'}
            rows.append(dict(Path=rel(path),Bytes=path.stat().st_size,SHA256=sha(path)))
    csv_out('M06_Artifacts_SHA256.csv',rows)
    return verify_hashes()


def publish():
    protocol()
    build_budget()
    pooled = csv_in(HERE/'M06_Regression_Interval_Evaluation.csv').query('Stratum == "Pooled"').copy()
    pooled['Scope_Fraction'] = pooled.Records.astype(float)/pooled.Formal_Scope_Records.astype(float)
    pooled['Unit'] = pooled.Task.map(TASK_UNITS)
    csv_out('M06_Regression_Interval_Figure_Data.csv',pooled)
    reliability_plot()
    interval_plot(pooled)
    report(pooled)
    print(f'M06 published figure and report data for {len(pooled)} task scopes')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',action='store_true')
    parser.add_argument('--verify',action='store_true')
    flags = parser.parse_args()
    if flags.verify:
        print('M06 SHA-256 matched:',verify_hashes())
    elif flags.manifest:
        print('M06 SHA-256 sealed and matched:',manifest())
    else:
        publish()

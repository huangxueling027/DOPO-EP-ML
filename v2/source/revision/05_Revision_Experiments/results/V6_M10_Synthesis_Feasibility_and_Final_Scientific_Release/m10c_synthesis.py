"""Publish and validate evidence-bounded route notes for the M10-A structures."""

from collections import Counter
import json
from pathlib import Path

from m10b_literature import FINAL, LB, MFD_NOTE, OUT, ROOT, TITLES, digest, records, write
from m10c_route_notes import DESIGNS, FAMILIES, LITERATURE_ROUTES, PARENT_REFERENCES


TRAINING_PDFS = ROOT / 'revision/03_Revision_Tracker/Literature_Repository/01_Training_Database_Papers'
AVAILABILITY = 'Supplier, stock and commercial availability unverified for proposed inputs.'


def checked_checkpoint(filename):
    data = json.loads((OUT / filename).read_text(encoding='utf-8-sig'))
    for path, expected in data['Files_SHA256'].items():
        assert digest(OUT / path) == expected


def make_proposal(source, note):
    cid, family, feasibility, sequence, problem, cure = note
    motif = FAMILIES[family].copy()
    if cid == 'CAND_013':
        motif['starting_materials'] = 'Terephthalaldehyde, DOPO, a position-defined aryl-boron-bearing DOPO P–H precursor, and diphenyl chlorophosphate.'
        motif['intermediate'] = 'Unsymmetrical bis(carbinol) with boron on only one of the two DOPO O-fused aryl rings.'
    return {
        'Feasibility': feasibility,
        'Route_Evidence_Status': 'Proposed_Analogue_Only' if feasibility != 'Evidence_Insufficient_For_Discrete_Graph' else 'Exact_Discrete_Route_Missing_Evidence',
        'Reference_IDs': motif['references'],
        'Route_Family': family,
        'Retrosynthetic_Disconnections': motif['disconnect'],
        'Identifiable_Potential_Inputs': motif['starting_materials'],
        'DOPO_Reaction_Type': motif['reaction_type'],
        'Key_Intermediate': motif['intermediate'],
        'Candidate_Specific_Proposed_Sequence_And_Connectivity': sequence,
        'Likely_Competition_And_Connectivity_Risk': f"{motif['competition']} {problem}",
        'Stereo_And_Purification': f"{source['Stereo_Unspecified']} RDKit potential stereo elements unspecified. {motif['purification']}",
        'Thermal_Stability_Hypothesis': motif['thermal'],
        'Epoxy_Reactivity_Hypothesis': cure,
        'Formulation_Compatibility_Hypothesis': motif['compatibility'],
        'Unresolved_Verification': 'Exact constitution, fraction/mixture identity, thermal handling window, cure participation and homogeneous formulation in the matched E-51/DDM context. No new data obtained.',
        'Commercial_Availability': AVAILABILITY,
        'Audit_Status': 'Missing_Evidence' if feasibility == 'Evidence_Insufficient_For_Discrete_Graph' else 'Potential_Risk',
        'Direct_Synthesis_Or_Performance_Evidence_For_Exact_Design': 'No',
    }


def make_literature(source, comparison):
    key = comparison['Source_ID']
    inputs, intermediate, sequence, locator = LITERATURE_ROUTES[key]
    is_mfd = key == 'EXT01'
    bound = ('Paper reports preparation and characterization for this benchmark constitution. Any unassigned isomer composition and performance transfer remain open.' if not is_mfd else MFD_NOTE)
    return {
        'Feasibility': 'Published_Route_Identity_Qualified' if is_mfd else 'Published_Route',
        'Route_Evidence_Status': 'Published_With_Constitutional_Drawing_Conflict' if is_mfd else 'Published_Benchmark_Own_Conditions',
        'Reference_IDs': f'PUB-{key}',
        'Route_Family': 'Published_Experimental_Route',
        'Retrosynthetic_Disconnections': 'See reported bond formation and corresponding source scheme.',
        'Identifiable_Potential_Inputs': inputs,
        'DOPO_Reaction_Type': sequence,
        'Key_Intermediate': intermediate,
        'Candidate_Specific_Proposed_Sequence_And_Connectivity': '',
        'Likely_Competition_And_Connectivity_Risk': bound,
        'Stereo_And_Purification': f"{source['Stereo_Unspecified']} RDKit potential stereo elements unspecified. See source procedure for reported isolation; no verified stereopure assignment is added.",
        'Thermal_Stability_Hypothesis': 'Use source thermal experiment and tested formulation with its own endpoint and temperatures.',
        'Epoxy_Reactivity_Hypothesis': comparison['Evidence_Detail'],
        'Formulation_Compatibility_Hypothesis': 'Source formulation only. M10-B specifies loading, role and test comparison boundaries.',
        'Unresolved_Verification': f'{locator}. {bound}',
        'Commercial_Availability': 'Historical procurement in publication is distinct from availability today.',
        'Audit_Status': 'Confirmed_Issue' if is_mfd else 'Confirmed_Compliant',
        'Direct_Synthesis_Or_Performance_Evidence_For_Exact_Design': 'Not_Applicable_Benchmark',
    }


def references(comparisons):
    for ref_id, (title, doi, url, locator, support, filename) in PARENT_REFERENCES.items():
        local = TRAINING_PDFS / filename if filename else None
        yield dict(Reference_ID=ref_id, Publication_Title=title, DOI=doi, Source_URL=url, Locator=locator,
                   Local_Path=local.relative_to(ROOT).as_posix() if local else '',
                   Local_SHA256=digest(local) if local else '', Evidence_Use='Published_Analogue_Only',
                   Evidence_Boundary=support)
    for key, comparison in comparisons.items():
        pdf = ROOT / comparison['PDF_Path']
        url = comparison['Publication_URL']
        yield dict(Reference_ID=f'PUB-{key}', Publication_Title=TITLES[key],
                   DOI=url.removeprefix('https://doi.org/') if url.startswith('https://doi.org/') else '',
                   Source_URL=url, Locator=LITERATURE_ROUTES[key][3], Local_Path=pdf.relative_to(ROOT).as_posix(),
                   Local_SHA256=digest(pdf), Evidence_Use='Published_Exact_Benchmark_Exposure' if key != 'EXT01' else 'Published_Route_User_Reconstructed_Identity',
                   Evidence_Boundary=comparison['Evidence_Detail'])


def notes(registry):
    lines = [
        '# M10-C 候选合成可行性', '',
        '这份评议沿用 M10-A 的登记结构与 M09 的性能排序。拟议路线用于说明官能团及键连通可怎样建立。没有实施合成、测量转化率、筛查供应商、测定候选性能或运行模型。', '',
        '中等表示有相近的成键先例和可识别的逆合成路径，仍需落实结构、立体组成和配方适用性。低表示特殊前体、选择性、分离或骨架保持存在显著证据缺口。离散结构证据不足表示已有化学只能支持低聚物类型，精确分子路线缺乏依据。', '',
        '立体数为冻结图经 RDKit 识别的潜在未定立体元素，不代表已测定或可分离的单一对映体。对称或伪不对称结构的稳定立体形态仍须另行确认。', '',
        '## 优先设计结构的拟议路线', '',
    ]
    for row in registry:
        if row['Direct_Synthesis_Or_Performance_Evidence_For_Exact_Design'] != 'No':
            continue
        lines.extend([
            f"### {row['Candidate_ID']} · {row['Candidate_Name']}", '',
            f"{row['Retrosynthetic_Disconnections']} {row['Identifiable_Potential_Inputs']} {row['Key_Intermediate']}", '',
            row['Candidate_Specific_Proposed_Sequence_And_Connectivity'], '',
            f"{row['Likely_Competition_And_Connectivity_Risk']} {row['Stereo_And_Purification']}", '',
            f"{row['Thermal_Stability_Hypothesis']} {row['Epoxy_Reactivity_Hypothesis']} {row['Formulation_Compatibility_Hypothesis']}", '',
            f"可行性为 `{row['Feasibility']}`。证据见 `{row['Reference_IDs']}`。", '',
        ])
    lines.extend(['## 文献对照的已发表路线', '', '下列实验工作由原论文报道。原配方和测试条件见 M10-B。', ''])
    for row in registry:
        if row['Direct_Synthesis_Or_Performance_Evidence_For_Exact_Design'] == 'No':
            continue
        lines.extend([
            f"### {row['Candidate_Name']}", '',
            f"{row['Identifiable_Potential_Inputs']}. {row['Key_Intermediate']}. {row['DOPO_Reaction_Type']}", '',
            f"{row['Unresolved_Verification']} 证据见 `{row['Reference_IDs']}`。", '',
        ])
    lines.append('各文献标题、DOI 或已可核实的非 DOI 标识及证据位置见 [M10C_Synthesis_Evidence_References.csv](M10C_Synthesis_Evidence_References.csv)。')
    return '\n'.join(lines) + '\n'


def main():
    checked_checkpoint('M10B_Checkpoint.json')
    checkpoint_inputs = {
        OUT / 'M10A_Priority_Structure_Identity_Registry.csv': 'Frozen priority identities and stereo review',
        OUT / 'M10B_Direct_And_Indirect_Evidence_Comparison.csv': 'Identity-specific limits and literature route provenance',
        OUT / 'M10B_Checkpoint.json': 'Verified M10-B outputs before M10-C',
        FINAL / 'M09A_Parent_And_Edit_Registry.csv': 'Exact D-AZ source identity and edits',
        LB / 'LB06_Experimental_Candidate_Registry.csv': 'Inherited literature canonical identities',
        Path(__file__): 'M10-C publishing and validation',
        OUT / 'm10c_route_notes.py': 'Candidate-specific chemical assessments and bibliography',
    }
    route_ids = {data[0]: data for data in DESIGNS}
    assert len(route_ids) == 26
    comparison = {r['Structure_ID']: r for r in records(OUT / 'M10B_Direct_And_Indirect_Evidence_Comparison.csv')}
    published = {row['Source_ID']: row for row in comparison.values() if row['Source_ID']}
    reference_rows = list(references(published))
    reference_ids = {r['Reference_ID'] for r in reference_rows}
    assert len(reference_rows) == len(reference_ids) == 21
    assert set(published) == set(LITERATURE_ROUTES)
    for row in reference_rows:
        if row['Local_Path']:
            checkpoint_inputs[ROOT / row['Local_Path']] = f"Raw paper verified for {row['Reference_ID']}"
    for row in published.values():
        if row['SI_Path']:
            checkpoint_inputs[ROOT / row['SI_Path']] = 'Source supplementary characterization or formulation evidence'
    parents = {r['Result_Candidate_ID']: r for r in records(FINAL / 'M09A_Parent_And_Edit_Registry.csv') if r['Result_Candidate_ID'] in {'V6M09A-0010', 'V6M09A-0024', 'V6M09A-0026'}}

    registry = []
    for source in records(OUT / 'M10A_Priority_Structure_Identity_Registry.csv'):
        identity = {k: source[k] for k in ('Structure_ID', 'Candidate_ID', 'Candidate_Name', 'Canonical_SMILES',
                                          'Priority_Reasons', 'Source_Class', 'Parent_IDs', 'External_PX_Bonds',
                                          'Stereo_Unspecified', 'Chemical_Role_Review')}
        cid, sid = source['Candidate_ID'], source['Structure_ID']
        if cid in parents:
            assert parents[cid]['Result_Structure_ID'] == sid
            identity['Frozen_Exact_Edit_Receipt'] = parents[cid]['Edit_ID']
        trial = make_proposal(source, route_ids[cid]) if cid in route_ids else make_literature(source, comparison[sid])
        assert set(trial['Reference_IDs'].split('|')) <= reference_ids
        assert not set(identity).intersection(trial)
        registry.append({**identity, **trial})

    assert len(registry) == len({r['Structure_ID'] for r in registry}) == 37
    assert set(comparison) == {r['Structure_ID'] for r in registry}
    assert sum(r['Direct_Synthesis_Or_Performance_Evidence_For_Exact_Design'] == 'No' for r in registry) == 26
    used = {item for row in registry for item in row['Reference_IDs'].split('|')}
    assert reference_ids == used
    outputs = ['M10C_Synthesis_Feasibility_Registry.csv', 'M10C_Proposed_Synthetic_Routes.md', 'M10C_Synthesis_Evidence_References.csv', 'M10C_Consumed_Inputs_SHA256.csv']
    write(outputs[0], registry)
    (OUT / outputs[1]).write_text(notes(registry), encoding='utf-8')
    write(outputs[2], reference_rows)
    write(outputs[3], [{'Path': p.relative_to(ROOT).as_posix(), 'SHA256': digest(p), 'Use': use} for p, use in checkpoint_inputs.items()])
    checkpoint = {'Stage': 'M10-C', 'Status': 'Route_Registry_And_Source_Trace_Verified',
                  'Structures': len(registry), 'Proposed_Design_Routes': 26, 'Designs_With_Verified_Exact_Synthesis': 0,
                  'Published_Comparison_Routes': 11, 'Identity_Qualified_Published_Routes': 1,
                  'Feasibility_Counts': dict(Counter(r['Feasibility'] for r in registry)),
                  'Independent_References': len(reference_rows), 'New_Model_Fits': 0, 'New_Prediction_Inference': 0,
                  'Wet_Lab_Work': 0, 'New_DFT': 0, 'Newly_Generated_Candidate_Identities': 0,
                  'Files_SHA256': {name: digest(OUT / name) for name in outputs}}
    (OUT / 'M10C_Checkpoint.json').write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

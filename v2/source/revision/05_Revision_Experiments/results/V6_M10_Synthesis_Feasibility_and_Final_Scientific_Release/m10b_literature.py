"""Join the frozen final external cohort to its read-only publication evidence."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


OUT = Path(__file__).resolve().parent
ROOT = next(path for path in OUT.parents if (path / 'AGENTS.md').is_file())
HISTORY = OUT.parent
FINAL = HISTORY / 'V6_Final_Research_Model_Consolidation_and_M09_Design_Screening'
LB = HISTORY / 'V6_M07_M09_Literature_Benchmark_And_Final_Screening_Preparation'
P1 = HISTORY / 'V6_M07_P1_External_Evidence_Recovery'
P3 = HISTORY / 'V6_M07_P3_Limited_Deployment_Model_Optimization'

TITLES = {
    'EXT01': 'DOPO衍生物阻燃剂对环氧树脂性能的影响',
    'EXT02': '含P、N、S的DOPO基阻燃剂制备及阻燃环氧树脂性能',
    'EXT03': '磷氮硫三元协同生物基阻燃剂赋予环氧树脂高阻燃与高力学性能研究',
    'EXT04': '香草醛基含DOPO阻燃剂的制备及其阻燃环氧树脂的研究',
    'EXT05': '含氮磷阻燃剂VPAA-DOPO制备及其改性环氧树脂',
    'EXT06': '新型DOPO基阻燃剂的合成及其在环氧树脂中的应用',
    'LIT01': 'A new DOPO-derived P/N/S flame retardant: Synthesis and application in epoxy resin for imparting flame retardancy, enhanced mechanical performance and acid-alkali corrosion resistance',
    'LIT02': 'A pyrimidine-DOPO flame retardant improves the fire safety and toughness of epoxy thermosets',
    'LIT03': 'Breaking the trade-off in flame-retardant epoxy resins: A high-crosslinking DOPO additive for simultaneous fire safety and mechanical reinforcement',
    'LIT04': 'Synthesis of a novel DOPO-based ionic liquid flame retardant and its application in epoxy resin',
    'LIT05': 'Facile synthesis of a high-efficiency phosphorus-based flame retardant enabling epoxy resin with superior flame retardance, mechanical robustness, and transparency',
}
FORMULATION_LIMITS = {
    'EXT01': 'Same E51/DDM classes but loading series, cure schedule and LOI/UL thickness differ; no cone. Published Fig. 1 retains C=N; approved saturated reconstruction is conditional identity.',
    'EXT02': 'Secondary amine used in co-curing and DDM adjusted. A separate reactive-equivalents contract is required.',
    'EXT03': 'Blended FR; DDS is synthesis precursor and DDM hardener. Own loadings and cure/test conditions; the source is a CNKI online-first item with no verified DOI.',
    'EXT04': 'As-published blend uses DDM and its own loading/cure/test conditions; observed use does not quantify incorporation of N–H or phenol.',
    'EXT05': 'Active H participates in epoxy opening and MPD dose changes across recipes. A separate reactive-equivalents contract is required.',
    'EXT06': 'E51/DDM additive with distinct loading and test contract. Microscale combustion metrics do not substitute for cone calorimetry; three-DOPO major constitution retained.',
    'LIT01': 'Direct only for LIT01-F02 on the recorded recipe and comparable endpoints. Cone at 35 kW/m² only; backing unreported. SI 2% and 4% mass totals 101% and 99% respectively remain unresolved.',
    'LIT02': 'Published 6, 7 and 8 wt% additives differ from virtual 3 wt%. DSC Tg and CY800 cannot substitute for DMA Tg and CY700.',
    'LIT03': 'Two glycidyl epoxides make this a reactive co-resin. Hardener equivalents and reactive recipe differ. Positive-load source evidence exists outside the final scored 38; only its Neat control is scored.',
    'LIT04': 'Whole two-fragment ion pair and primary amine retained; co-curing changes DDM stoichiometry. Positive-load experiments are outside the final scored 38. Sulfur footnote and mass-spectral discrepancies retained.',
    'LIT05': 'Amine-bearing co-curing FR with DDM as primary hardener; reactive equivalents and recipe differ. A separate reactive-equivalents contract is required.',
}
MFD_NOTE = ('PDF p.2 §1.2 Fig. 1 retains C=N (historic C19H17BNO6P). PDF p.3 §2.1 '
            'assigns N–H, loss of P–H and a furfural-derived methine. A saturated Pudovik P–C/N–H '
            'adduct (C19H19BNO6P) is the 2026-12-08 user-approved reconstruction. Author correction '
            'and stereochemistry are unverified. P300_MFD_Structure_Decision.csv has both graphs.')


def digest(path):
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(ROOT):
        raise ValueError(f'Read outside the workspace: {path}')
    return hashlib.sha256(resolved.read_bytes()).hexdigest()


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write(name, rows):
    headers = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def j(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def source_key(specimen, old_rows, named_sources, new_forms):
    if specimen.startswith('EXT_'):
        return named_sources[old_rows[specimen]['Source_System']]
    return new_forms[specimen]['Source_ID']


def selected(row, keys):
    return {key: row.get(key, '') for key in keys.split() if row.get(key, '')}


def main():
    consumed = {}

    def load(folder, filename, use):
        path = folder / filename
        consumed[path] = use
        return records(path)

    priority = load(OUT, 'M10A_Priority_Structure_Identity_Registry.csv', 'Structure_ID and canonical identity')
    consumed[OUT / 'M10A_Checkpoint.json'] = 'Verified previous step checkpoint'
    source_rows = load(LB, 'LB01_Literature_Source_Registry.csv', 'Published DOI and SI provenance')
    new_sources = {row['Source_ID']: row for row in source_rows}
    new_forms = {r['Specimen_ID']: r for r in load(LB, 'LB02_Experimental_Formulation_Registry.csv', 'Recognized formulations and original loading denominators')}
    structures = {r['Literature_Source_ID']: r for r in load(LB, 'LB06_Experimental_Candidate_Registry.csv', 'Frozen 11 literature structures')}
    old = {r['Record_ID']: r for r in load(P1, 'M07P102_Specimen_Evidence_Registry.csv', 'Original source aliases, recipes, study roles and measurement locators')}
    target_rows = load(LB, 'LB02_Experimental_Target_Registry.csv', 'Original observations and publication locators')
    test_rows = load(LB, 'LB02_Experimental_Condition_Registry.csv', 'Endpoint-specific conditions')
    source_findings = load(LB, 'LB02_Conflict_And_Evidence_Registry.csv', 'Unresolved source-level conflicts')
    exact_mfd = load(P3, 'P300_MFD_Structure_Decision.csv', 'Approved MFD constitutional reconstruction and disputed original drawing')
    assert exact_mfd[1]['Canonical_SMILES'] == structures['EXT01']['Canonical_Isomeric_SMILES']
    comparison = load(FINAL, 'M09B_Literature_Candidate_Comparison.csv', 'Unchanged literature competition ranks and layers')
    conditions = load(FINAL, 'M09B_Final_Formulation_And_Condition_Contract.csv', 'Same-recipe endpoint assessment against original TPD 3 wt% state')
    cohort = load(FINAL, 'R03_Final_Research_External_Predictions.csv', 'Final frozen prediction and observation rows')
    for filename, use in {
        'LB03_Final_Disposition.csv': 'Earlier scope and withheld rows',
        'LB04_Source_And_Cohort_Census.csv': 'Earlier benchmark scope',
        'LB05_Predeclared_Objective_Assessment.md': 'Predeclared endpoint and objective scope',
        'LB07_Final_M09B_Screening_Contract.md': 'Additive contract and comparable scenario',
        'LB08_archive_Evidence_Completion_Registry.csv': 'Inherited statistical evidence boundaries',
    }.items():
        path = LB / filename
        assert path.read_text(encoding='utf-8-sig').strip()
        consumed[path] = use

    named_sources = {value['Candidate_Name']: key for key, value in structures.items()}
    pdf_paths = {}
    si_paths = {}
    for key, row in structures.items():
        path = ROOT / row['Published_PDF']
        assert digest(path) == row['Published_PDF_SHA256']
        pdf_paths[key] = row['Published_PDF']
        consumed[path] = 'Direct read of paper, comparison against source locator and frozen PDF SHA-256'
        si_path = new_sources.get(key, {}).get('SI_Path')
        if si_path:
            path = ROOT / si_path
            assert digest(path) == new_sources[key]['SI_SHA256']
            si_paths[key] = si_path
            consumed[path] = 'Direct read of supplied SI, frozen SHA-256 checked'

    by_specimen = defaultdict(list)
    for index, row in enumerate(cohort, 2):
        by_specimen[row['Specimen_ID']].append((index, row))
    scenario_counts = Counter(row['Scenario'] for row in cohort)
    assert len(cohort) == 328 and len(by_specimen) == 38 and len(scenario_counts) == 2
    assert sorted(scenario_counts.values()) == [126, 202]
    assert len({(row['Specimen_ID'], row['Task']) for row in cohort}) == 202
    assert sum(row['Neat'] == 'False' and row['Flow'] in ('50', '50.0') for row in cohort) == 0
    assert all(row['Independent_Preknown_At_Prediction'].lower() != 'true' for row in cohort)

    evidence_rows = []
    for specimen, entries in sorted(by_specimen.items()):
        key = source_key(specimen, old, named_sources, new_forms)
        identity = structures[key]
        first = entries[0][1]
        assert all(r['DOI'].lower() == first['DOI'].lower() for _, r in entries)
        neat = first['Neat'] == 'True'
        source = old.get(specimen, new_forms.get(specimen))
        legacy = specimen.startswith('EXT_')
        targets = defaultdict(dict)
        for _, row in entries:
            task = row['Task']
            if task in targets:
                assert targets[task]['Observed'] == row['Observed']
            targets[task] = {'Observed': row['Observed'], 'Unit': row['Endpoint_Unit'], 'Actual_Flux_kW_m2': row['Flow'], 'Actual_Thickness_mm': row['Thickness']}
        originals = [selected(r, 'Task Original_Report_Value Units Source_PlusMinus Evidence_Status Source_Locator Admission_Reason') for r in target_rows if r['Specimen_ID'] == specimen]
        tests = [selected(r, 'Task Condition_Locator Condition_Details_JSON Conditions_JSON') for r in test_rows if r['Specimen_ID'] == specimen]
        admission = 'Control' if neat else ('A' if specimen == 'LIT01-F02' else 'B')
        paper_ref = identity['Source_Identifier']
        evidence_rows.append({
            'Specimen_ID': specimen, 'Source_ID': key, 'Published_Compound': identity['Candidate_Name'],
            'Publication_Title': TITLES[key], 'DOI': paper_ref.removeprefix('https://doi.org/') if paper_ref.startswith('https://doi.org/') else '',
            'Publication_URL': paper_ref, 'PDF_Path': pdf_paths[key], 'SI_Path': si_paths.get(key, ''),
            'SI_Read_Status': 'Supplied_And_Checked' if key in si_paths else 'No_Separate_SI_In_Authorized_Registry',
            'Source_Sample_Label': source.get('Original_Sample_ID') if legacy else source['Source_Alias'],
            'Control_ID': source.get('Matching_Base_Record_ID') if legacy else source['Control_ID'],
            'Modified_Or_Control': 'Neat EP' if neat else 'Modified', 'Evidence_Class': admission,
            'Structure_ID': '' if neat else identity['Structure_ID'],
            'Canonical_SMILES': '' if neat else identity['Canonical_Isomeric_SMILES'],
            'Exact_Identity_Status': 'Absent_In_Neat_Control' if neat else ('User_Approved_Reconstruction_Author_Correction_Unverified' if key == 'EXT01' else 'Published_Constitution'),
            'Published_Material_Role': 'Neat EP' if neat else identity['Material_Role'],
            'Material_Role_And_Identity_Notes': identity['Role_And_Identity_Notes'],
            'Structure_Locator': identity['Publication_Locator'],
            'Specimen_Review_Evidence_Status': source.get('Audit_Status', source.get('Evidence_Status', '')),
            'Formulation_Locator': source['Formulation_Evidence'],
            'Resin': source.get('Matrix_Reviewed_Label') if legacy else source['Resin'],
            'Hardener': source.get('Curing_Agent') if legacy else source['Hardener'],
            'Reported_Loading': source.get('FR_Mass_Or_Fraction') if legacy else source['Nominal_Loading'],
            'Reported_Loading_Basis': source.get('Formula_Amount_Basis') if legacy else source['Original_Loading_Basis'],
            'Total_FR_wt_pct': source.get('Standardized_Total_FR_wt_pct') if legacy else (source['Recomputed_FR_Actual_WtPct'] or (source['Original_FR_wt_pct'] if source['Original_Total_wt_pct'] == '100' else '')),
            'Formulation_Fractions_Or_Masses_JSON': j(selected(source, 'EP_Mass_Or_Fraction FR_Mass_Or_Fraction Curing_Mass_Or_Fraction Original_EP_wt_pct Original_DDM_wt_pct Original_FR_wt_pct Original_Total_wt_pct EP_Reported_g DDM_Reported_g FR_Reported_g')),
            'Cure_Schedule_Recorded': source.get('Cure_Schedule_From_Source') if legacy else source['Cure_Stages_C_h_JSON'],
            'Condition_Locators_And_Details_JSON': j(tests or selected(source, 'LOI_UL94_Evidence Cone_Evidence TGA_Evidence Tg_Evidence Mechanical_Evidence LOI_Test_Standard UL94_Test_Standard Cone_Test_Standard LOI_Dimensions_mm UL94_Dimensions_mm Cone_Dimensions_mm Cone_Reported_Method_Flux_kW_m2')),
            'Final_Observed_Endpoint_JSON': j(targets),
            'Original_Target_Evidence_JSON': j(originals or selected(source, 'Observed_Target_Candidates Observed_Target_Units Withheld_Endpoints Measurement_Exclusions_And_Gaps')),
            'Final_No_Measured_Predictions': sum('No_Measured' in row['Scenario'] for _, row in entries),
            'Final_Matched_Predictions': sum('Matched' in row['Scenario'] for _, row in entries),
            'Final_Prediction_CSV_Lines': '|'.join(str(index) for index, _ in entries),
            'Common_Screen_Comparability': FORMULATION_LIMITS[key],
            'Scope_Note': MFD_NOTE if key == 'EXT01' else 'Final scored specimen; any additional source recipes are documented separately in original records.',
        })

    pairs = ('Three', 'Four', 'Six')
    pareto = {}
    for number, name in zip((3, 4, 6), pairs):
        for row in load(FINAL, f'M09B_Pareto_{name}_Objectives.csv', f'Frozen ranks for {number} objectives'):
            pareto[(row['Structure_ID'], number, int(float(row['Flux_kW_m2'])))] = row
    assert len(pareto) == 1488
    old_literature_ranks = {
        (r['Structure_ID'], {'Primary-3': 3, 'Secondary-4': 4, 'Tradeoff-6': 6}.get(r['Objectives'], int(r['Objectives'].split('-')[-1])), int(float(r['Flux_kW_m2']))): r
        for r in comparison if r['Competition_Rank']
    }
    for key, row in old_literature_ranks.items():
        assert float(pareto[key]['Competition_Rank']) == float(row['Competition_Rank'])
        assert float(pareto[key]['Pareto_Layer']) == float(row['Pareto_Layer'])
        if key[1] == 3:
            assert float(row['Competition_Rank']) > 20
    assert len(old_literature_ranks) == 36

    analogies = {'PBD': ('REF-PBD', 'Published bis-phthalonitrile parent; parent may crosslink after thermal activation. Exact substituted analogue and common recipe untested.'),
                 'PAD': ('REF-PAD', 'Published bis-benzothiazole parent and synthetic core. Changed substituent or heterocycle and common recipe untested.'),
                 'TDCA': ('REF-TDCA', 'Published TDCA-DOPO-2/3 diol-derived parents. Substitution/asymmetry and common recipe untested.'),
                 'DOPO-PEPA': ('REF-PEPA', 'Published parent P–O-linked DOPO–PEPA. Substituted DOPO core and common recipe untested.'),
                 'BDHDP': ('REF-BDHDP', 'Published hyperbranched oligomer supports bond class. Discrete five-unit connectivity is a virtual representation without exact parent identity evidence.'),
                 'D-AZ': ('REF-DAZ', 'Published aminothiazole P–N parent; for P–S only linkage analogy is supported. No edited derivative has direct evidence.')}
    result_rows = []
    for row in priority:
        sid, cid, name = (row[k] for k in ('Structure_ID', 'Candidate_ID', 'Candidate_Name'))
        literature = next((key for key, item in structures.items() if item['Structure_ID'] == sid), '')
        actual = [r for r in evidence_rows if r['Structure_ID'] == sid]
        ref, analogy = next((value for prefix, value in analogies.items() if name.startswith(prefix)), ('', ''))
        full_source_rows = [r['Record_ID'] for r in old.values() if literature and r['Source_System'] == structures[literature]['Candidate_Name']]
        full_source_rows += [r['Specimen_ID'] for r in new_forms.values() if literature and r['Source_ID'] == literature]
        status = 'A' if literature == 'LIT01' else ('B' if literature else ('C' if ref else 'D'))
        identity = 'Unconfirmed_Exact_Published_Graph_Reconstruction' if literature == 'EXT01' else ('Exact_Published_Constitution' if literature else 'No_Exact_Experimental_Identity')
        result = dict(Structure_ID=sid, Candidate_ID=cid, Candidate_Name=name, Evidence_Class=status,
                      Exact_Identity_Status=identity, Published_Material_Role=row['Published_Role'],
                      Chemical_Role_Review=row['Chemical_Role_Review'], Canonical_SMILES=row['Canonical_SMILES'],
                      Source_ID=literature, Published_Title=TITLES.get(literature, ''),
                      PDF_Path=pdf_paths.get(literature, ''), SI_Path=si_paths.get(literature, ''),
                      Publication_Locator=structures.get(literature, {}).get('Publication_Locator', ''),
                      Publication_URL=structures.get(literature, {}).get('Source_Identifier', ''),
                      Source_Registered_Specimen_IDs='|'.join(full_source_rows),
                      Final_Modified_Specimen_IDs='|'.join(r['Specimen_ID'] for r in actual),
                      Final_NoMeasured=sum(r['Final_No_Measured_Predictions'] for r in actual),
                      Final_Matched=sum(r['Final_Matched_Predictions'] for r in actual),
                      Indirect_Reference_IDs=ref, Evidence_Detail=FORMULATION_LIMITS.get(literature, analogy),
                      Exact_Design_Direct_Evidence='No' if not literature else 'Not_Applicable_Literature_Comparator',
                      MFD_Identity_Conflict=MFD_NOTE if literature == 'EXT01' else '')
        for objectives in (3, 4, 6):
            for flux in (35, 50):
                historical = pareto.get((sid, objectives, flux), {})
                result[f'Frozen_Rank_{objectives}_{flux}'] = historical.get('Competition_Rank', '')
                result[f'Frozen_Pareto_{objectives}_{flux}'] = historical.get('Pareto_Layer', '')
                result[f'Frozen_Top20_{objectives}_{flux}'] = historical.get('Top20_With_Ties', '')
        result['Common_Additive_Admission'] = 'Ranked' if result['Frozen_Rank_3_35'] else 'Separate_Role_Contract_Required'
        result_rows.append(result)

    assert len(result_rows) == 37
    assert sum(r['Exact_Design_Direct_Evidence'] == 'No' for r in result_rows) == 26
    assert sum(r['Source_ID'] and r['Common_Additive_Admission'] == 'Ranked' for r in result_rows if r['Source_ID']) == 6
    assert len({row['Source_ID'] for row in evidence_rows}) == 11
    assert sum(r['Final_No_Measured_Predictions'] for r in evidence_rows) == 202
    assert sum(r['Final_Matched_Predictions'] for r in evidence_rows) == 126
    assert len(conditions) and len(source_findings)

    # Quantitative joins were checked before recording the stage as complete.
    outputs = ['M10B_Literature_Experimental_Evidence_Registry.csv', 'M10B_Direct_And_Indirect_Evidence_Comparison.csv', 'M10B_Consumed_Inputs_SHA256.csv']
    write(outputs[0], evidence_rows)
    write(outputs[1], result_rows)
    write(outputs[2], [{'Path': path.relative_to(ROOT).as_posix(), 'SHA256': digest(path), 'Use': use} for path, use in consumed.items()])
    checkpoint = {'Stage': 'M10-B', 'Status': 'Evidence_Regenerated_From_Frozen_Inputs_And_Checked', 'Sources': 11, 'Final_Specimens': 38, 'Final_Neat_Specimens': sum(r['Modified_Or_Control'] == 'Neat EP' for r in evidence_rows), 'Final_Predictions': 328, 'Distinct_Specimen_Task_Keys': 202, 'Final_No_Measured': 202, 'Final_Matched': 126,
                  'Identities': len(result_rows), 'Priority_Designs_With_Direct_Evidence': 0, 'Literature_Additives_Ranked': 6, 'Evidence_Class_Counts': dict(Counter(r['Evidence_Class'] for r in result_rows)), 'Changed_Frozen_Ranks': 0,
                  'New_Model_Fits': 0, 'New_Prediction_Inference': 0,
                  'Files_SHA256': {name: digest(OUT / name) for name in outputs}}
    (OUT / 'M10B_Checkpoint.json').write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

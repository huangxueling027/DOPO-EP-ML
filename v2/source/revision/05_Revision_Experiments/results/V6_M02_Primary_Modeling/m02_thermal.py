"""Restore source-qualified DMA Tg and CY700 targets without changing Group-B."""
import csv
import hashlib
import json
import os
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

import xlrd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FINAL = HERE.with_name('V6_Final_Modeling_Preparation')
HISTORY = HERE.with_name('V6_Historical_Admission')
MINIMAL = HERE.with_name('V6_Minimal_Revision')
AP13 = HERE.with_name('AP13_M03_EF')
P1 = HERE.with_name('M03_CD_P1_Batch02')
P0 = HERE.with_name('M03_CD_20261126T222630305606_UTC8') / 'M03-CD'
PREVIOUS_LEDGER = FINAL / 'V6_Task_Admission_And_Exclusion.csv'
GROUPS = FINAL / 'Group_B_Final_Membership.csv'
DMA_EVIDENCE = FINAL / 'V6_DMA_Admission_Evidence.csv'
IDENTITY = P0 / 'canonical_identity.csv'
REGISTRY = P1 / 'Target_Evidence_Registry.csv'
LINEAGE = HISTORY / 'Workbook_Row_Lineage.csv'
PROOF = HISTORY / 'V6_Input_Proof.json'
FROZEN_CSV = ROOT / 'data/DOPO_EP_new.csv'
DERIVED = AP13 / 'data_v6_ap13_derived.csv'
TRAINING_PAPERS = ROOT / 'revision/03_Revision_Tracker/Literature_Repository/01_Training_Database_Papers'
M03_EVIDENCE = ROOT / 'revision/03_Revision_Tracker/M03_Data_Evidence'
TASK_FIELDS = {'Tg': 'Tg_℃', 'Char_yield': 'Char_yield_％_700C'}
STRATUM = {'Tg': 'DMA_tan_delta_peak_as_reported', 'Char_yield': 'CY700_N2_as_reported'}
CONDITION_FIELDS = {'Tg': ('criterion', 'frequency_Hz', 'ramp_C_min', 'mode'),
                    'Char_yield': ('temperature_C', 'atmosphere', 'ramp_C_min')}
VIEWS = 'Conditions-only|Combined|Molecular-only'

# Each item binds the method and the displayed series values to specific ledger rows.
# A skipped specimen may have been measured in the paper but lacks a frozen Group-B key.
CY_PAPERS = (
    ('FPD.pdf', '10.1007/s11595-025-3132-6', 'PDF p.3 §2.4.2 and p.4 Table 3', 20, 1,
     ('16.5', '22.6', '24.7', '24.6'), 'FPD/EP-0, -3, -5 and -7; TGA under nitrogen.'),
    ('MDOP.pdf', '10.1016/j.jaap.2017.10.025', 'PDF p.2 §2.4 and p.5 Table 3', 10, 216,
     ('17.0', '19.5', '19.2', '18.6', '17.7'), 'EP and MDOP 1.25, 2.5, 5 and 10; nitrogen residue column.'),
    ('HLD.pdf', '10.1016/j.polymdegradstab.2023.110595', 'PDF p.3 §2.4 and p.6 Fig. 5 / Table 3', 10, 494,
     ('13.97', '17.13', '17.92', '18.32'), 'EP and EP/HLD3, 5 and 7 in the nitrogen TGA series.'),
    ('ATZ.pdf', '10.1016/j.jaap.2019.01.015', 'PDF p.3 §2.4 and p.5 Fig. 4 / Table 2', 10, 560,
     ('16.6', '20.1', '21.6', '23.4'), 'EP, EP/ATZ3, 6 and 9; nitrogen TGA table.'),
    ('PBO.pdf', '10.1002/pat.5804', 'PDF p.3 §2.4 and p.6 Table 3', 10, 589,
     ('13.7', '16.9', '17.17', '21.54'), 'Neat EP and EP/PBO-0.5, -0.75 and -1.0; TGA under nitrogen.'),
    ('FA-bis-DOPO.pdf', '10.1039/d1ra05709j', 'PDF p.3 §2.4 and p.7 Table 4', 20, 597,
     ('14.0', '14.9', '17.5'), 'EP and FA-bis-DOPO-2.5 and -5.0; nitrogen residue column.'),
)


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def keyed(rows, *fields):
    indexed = {tuple(row[field] for field in fields): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f'Duplicate key for {fields}')
    return indexed


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value):
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() else None


def physical(task, value):
    parsed = number(value)
    if parsed is None:
        return False
    return parsed > Decimal('-273.15') if task == 'Tg' else 0 <= parsed <= 100


def dumps(conditions):
    return json.dumps(conditions, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def workbook_values():
    manifest = json.loads(PROOF.read_text(encoding='utf-8-sig'))['Sources']
    source, expected = next((name, expected) for name, expected in manifest.items()
                            if name.endswith('DOPO+EP.xls'))
    path = Path(source)
    if any(getattr(os.lstat(p), 'st_file_attributes', 0) & 1024 for p in (path, *path.parents)):
        raise ValueError('Workbook source path contains a Windows reparse point')
    if digest(path) != expected or digest(FROZEN_CSV) != manifest[str(FROZEN_CSV)]:
        raise ValueError('Workbook or frozen CSV differs from accepted historical evidence')
    book = xlrd.open_workbook(str(path), on_demand=True)
    try:
        sheet = book.sheet_by_name('Sheet1')
        columns = {field: sheet.row_values(0).index(field)
                   for field in [*TASK_FIELDS.values(), 'Reference', 'Loading_total_FR wt%']}
        bound = {}
        for lineage in read(LINEAGE):
            row = int(lineage['Excel_Row']) - 1
            if lineage['Worksheet'] != 'Sheet1' or sheet.cell_value(row, columns['Reference']) != lineage['Reference']:
                raise ValueError(f'Workbook source binding mismatch for {lineage["Record_ID"]}')
            bound[lineage['Record_ID']] = (lineage, {field: sheet.cell_value(row, index) for field, index in columns.items()})
        if len(bound) != 599 or sheet.nrows != 600:
            raise ValueError('Workbook must retain all 599 accepted keys')
        return bound
    finally:
        book.release_resources()


def directed_sources():
    findings = {}
    for name, doi, location, ramp, start, values, note in CY_PAPERS:
        path = TRAINING_PAPERS / name
        source_hash = digest(path)
        for n, value in enumerate(values, start):
            findings[f'DOPO_EP_{n:04}', 'Char_yield'] = dict(
                DOI=doi, Value=value, Locator=location, Note=note, Class='Local_Source_Table_Rechecked',
                Asset_Path=path.relative_to(ROOT).as_posix(), Asset_SHA256=source_hash,
                Conditions={'temperature_C': 700, 'atmosphere': 'N2', 'ramp_C_min': ramp})

    path = M03_EVIDENCE / '02_Shared_Baseline_Papers/0568_DOPO_Curing_Agents_2016.pdf'
    source_hash = digest(path)
    for n in range(568, 572):
        findings[f'DOPO_EP_{n:04}', 'Char_yield'] = dict(
            DOI='10.1007/s10973-016-5604-6', Value='', Locator='PDF p.5 Fig. 5; M03-LIT-B010',
            Note='N2 and 20 C/min identify the shared sample series at 700 C. Exact chart ordinate is the historical extraction.',
            Class='Historical_Target_With_Source_Protocol', Asset_Path=path.relative_to(ROOT).as_posix(),
            Asset_SHA256=source_hash, Conditions={'temperature_C': 700, 'atmosphere': 'N2', 'ramp_C_min': 20})

    path = TRAINING_PAPERS / 'BADO.pdf'
    source_hash = digest(path)
    for n in range(502, 506):
        findings[f'DOPO_EP_{n:04}', 'Char_yield'] = dict(
            DOI='10.1002/app.54890', Value='', Locator='PDF p.5 §3.3; p.6 Table 1 and adjacent body text',
            Note='The same series is attributed to 700 and 750 C. Hold the published temperature ambiguity.',
            Class='Local_Source_Temperature_Conflict', Asset_Path=path.relative_to(ROOT).as_posix(),
            Asset_SHA256=source_hash, Conditions={'atmosphere': 'N2', 'ramp_C_min': 10})
    return findings


def source_fields(row, dma, observations, directed):
    details = dict(Class='', Asset_Path='', Asset_SHA256='', Locator='', Note='', Value='')
    conditions = json.loads(row['Conditions_JSON'] or '{}')
    if dma:
        details.update(Class='Prior_Directed_DMA_Source_Review', Asset_Path=dma['Asset_Path'],
                       Asset_SHA256=dma['Asset_SHA256'], Locator=dma['Evidence_Locator'], Note=dma['Evidence'])
        for name, field in zip(CONDITION_FIELDS['Tg'], ('Criterion', 'Frequency_Hz', 'Ramp_C_min', 'Mode'), strict=True):
            if dma[field]:
                conditions[name] = dma[field]
    elif observations:
        eligible = [e for e in observations
                    if (e['State'] in {'Usable', 'Existing_Verified'}
                        and number(e['Value']) == number(row['AP13_Raw_Target']))
                    or (e['State'] == 'Candidate_Only' and not row['AP13_Raw_Target'])]
        if eligible:
            best = next((e for e in eligible if e['Resolution'] == 'Approved_Source_Choice'), eligible[0])
            details.update(Class=f'Prior_Target_Registry_{best["State"]}', Asset_Path=best['Asset_Path'],
                           Asset_SHA256=best['Asset_SHA256'], Locator='; '.join(filter(None, (best['Locator'], best['Method_Locator']))),
                           Value=best['Value'], Note=f'{best["Evidence_ID"]}; {best["Method"]}; {best["Grade"]}')
            # Candidate-only metadata describes the candidate measurement, even when its value is held.
            conditions = {**json.loads(best['Conditions_JSON'] or '{}'), **conditions}
    if directed:
        if row['DOI'] != directed['DOI']:
            raise ValueError(f'Directed evidence source mismatch for {row["Record_ID"]}')
        if directed['Value'] and number(directed['Value']) != number(row['AP13_Raw_Target']):
            raise ValueError(f'Directed evidence value mismatch for {row["Record_ID"]}')
        details = {**directed, 'Conditions': None}
        conditions.update(directed['Conditions'])
    return conditions, details


def material_role(row, identity, raw, xls):
    if row['Actual_Role_Confirmed'] == 'Yes' and row['Role'] in {'Neat', 'Modified'}:
        return row['Role']
    dose = number(raw['Loading_total_FR wt%'])
    if dose == 0 and number(xls['Loading_total_FR wt%']) == 0 and identity['Record_Identity_State'] == 'No_Actual_Main_Neat':
        return 'Neat'
    if (dose is not None and dose > 0 and identity['Record_Identity_State'] == 'Reliable_Encoded_Actual_Main'
            and identity['Actual_Main_Structure_ID']):
        return 'Modified'
    return ''


def decision(row, context):
    current = row['AP13_Raw_Target']
    condition = context['conditions']
    task = row['Task']
    if row['Formal_Admission'] == 'Yes':
        return 'Prior_Thermal_Evidence_Kept', 'Confirmed_Compliant', True, True
    if context['details']['Class'] == 'Local_Source_Temperature_Conflict':
        return 'BADO_700_vs_750_C_Source_Temperature_Conflict', 'Confirmed_Issue', False, False
    if row['Target_Evidence_State'] in {'Confirmed_Conflict_Or_Hold', 'Candidate_Observation_Not_Applied'}:
        reason = context['minimal']['Exclusion_Or_Review_Reason']
        if 'DSC_Separate_From_DMA' in reason or condition.get('criterion') == 'DSC_second_heating':
            return 'DSC_Separate_From_DMA', 'Confirmed_Issue', False, False
        if 'CY800_Not_CY700' in reason:
            return 'CY800_Not_CY700', 'Confirmed_Issue', False, False
        if 'Deferred_By_User' in reason or row['Target_Evidence_State'] == 'Candidate_Observation_Not_Applied':
            return reason, 'Pending_Authorization', False, False
        if row['Final_DMA_Source_State'] == 'Hold':
            return 'Prior_Directed_DMA_Target_Value_Conflict', 'Confirmed_Issue', False, False
        return reason or 'Prior_Directed_DMA_Target_Value_Conflict', 'Confirmed_Issue', False, False
    if not current:
        return 'No_Observed_AP13_Target', 'Not_Applicable', False, False
    if not physical(task, current):
        return 'Unsupported_or_Nonphysical_Observed_Value', 'Confirmed_Issue', False, False
    if not context['unique']:
        return 'Workbook_NonOutcome_Sample_Anchors_Ambiguous', 'Missing_Evidence', False, False
    if not context['concordant']:
        return 'Workbook_Frozen_CSV_AP13_Target_Disagreement', 'Confirmed_Issue', False, False
    if row['Admission_Route'] == 'Material_Outside_DOPO_Adjusted_Formulation_Domain':
        return row['Admission_Route'], 'Not_Applicable', True, False
    if not row['Group_B_ID']:
        return 'No_Frozen_Group_B_Link_For_Historical_Specimen', 'Missing_Evidence', True, False
    if not context['role']:
        return 'Actual_Material_Identity_Or_Loading_Role_Unresolved', 'Missing_Evidence', True, False
    if task == 'Tg':
        if condition.get('criterion') != 'tan_delta_peak':
            return 'Historical_DMA_Extract_Operational_Criterion_Unconfirmed', 'Missing_Evidence', True, False
        return 'Historical_DMA_Tan_Delta_EndPoint', 'Confirmed_Compliant', True, True
    if condition.get('atmosphere') != 'N2':
        if condition.get('atmosphere'):
            return 'CY700_Non_N2_Atmosphere_Separate_Description', 'Not_Applicable', True, False
        return 'CY700_Historical_Extract_Atmosphere_Unconfirmed', 'Missing_Evidence', True, False
    if number(condition.get('temperature_C')) != 700:
        return 'CY700_Source_Temperature_Not_Confirmed', 'Missing_Evidence', True, False
    return 'Historical_CY700_With_N2_Source_Protocol', 'Confirmed_Compliant', True, True


def build():
    prior_rows = [row for row in read(PREVIOUS_LEDGER) if row['Task'] in TASK_FIELDS]
    context = dict(workbook=workbook_values(), groups=keyed(read(GROUPS), 'Record_ID'),
                   raw=keyed(read(DERIVED), 'Record_ID'), frozen=keyed(read(FROZEN_CSV), 'Record_ID'),
                   identities=keyed(read(IDENTITY), 'Record_ID'), directed=directed_sources(),
                   minimal=keyed(read(MINIMAL / PREVIOUS_LEDGER.name), 'Record_ID', 'Task'),
                   dma=keyed(read(DMA_EVIDENCE), 'Record_ID'), observations={})
    for item in read(REGISTRY):
        key = item['Record_ID'], item['Task']
        if item['Task'] in TASK_FIELDS:
            context['observations'].setdefault(key, []).append(item)
    rows, evidence = zip(*(restore(row, context) for row in prior_rows), strict=True)
    if len(keyed(rows, 'Record_ID', 'Task')) != 1198:
        raise ValueError('Thermal ledger must cover each of 599 records for both tasks')
    return list(rows), list(evidence)


def restore(old, context):
    rid, task = key = old['Record_ID'], old['Task']
    raw, frozen = (context[name][(rid,)] for name in ('raw', 'frozen'))
    source, workbook = context['workbook'][rid]
    field = TASK_FIELDS[task]
    if (old['AP13_Raw_Target'] != raw[field] or old['Original_Reference'] != source['Reference'] or
            old['Group_B_ID'] != context['groups'][(rid,)]['Group_B_ID'] or frozen['Reference'] != source['Reference']):
        raise ValueError(f'Prior evidence or Group-B mismatch at {key}')
    if number(old['Historical_Workbook_Value']) != number(workbook[field]):
        raise ValueError(f'Historical workbook target mismatch at {key}')
    dma = context['dma'].get((rid,)) if task == 'Tg' else None
    directed = context['directed'].get(key)
    conditions, details = source_fields(old, dma, context['observations'].get(key), directed)
    actual_role = material_role(old, context['identities'][(rid,)], raw, workbook)
    concordant = number(raw[field]) == number(workbook[field]) == number(frozen[field])
    reason, status, candidate, admit = decision(old, dict(
        conditions=conditions, details=details, minimal=context['minimal'][key],
        unique=source['Row_Match'] == 'Unique_NonOutcome_Anchors', concordant=concordant, role=actual_role))
    row = dict(old)
    if task == 'Char_yield' and candidate and 'temperature_C' not in conditions:
        conditions['temperature_C'] = 700
    row['Conditions_JSON'] = dumps(conditions)
    if old['Formal_Admission'] != 'Yes':
        if candidate and not details['Class']:
            details['Class'] = 'Historical_Workbook_And_Frozen_CSV_Extract'
        row.update(Target_Observation_Candidate='Yes' if candidate else 'No', Admission_Route=reason)
        if details['Locator']:
            row['Method_Evidence'] = details['Locator']
        if details['Asset_SHA256'] and directed:
            row['Evidence_IDs'] = '|'.join(filter(None, (row['Evidence_IDs'], details['Asset_SHA256'])))
        if admit:
            row.update(Formal_Admission='Yes', Pred_A='Yes', Pred_B_Conditional='No', Pred_C='No',
                       Role=actual_role, Actual_Role_Confirmed='Yes', Target_Usable=raw[field],
                       Target_Evidence_State=details['Class'], Protocol_Scope='Historical_As_Reported_With_Condition_Metadata',
                       View_Eligibility=VIEWS, Disposition='Proposed_Formal', Exclusion_Or_Review_Reason='')
        else:
            evidence_state = old['Target_Evidence_State']
            if reason == 'BADO_700_vs_750_C_Source_Temperature_Conflict':
                evidence_state = 'Confirmed_Conflict_Or_Hold'
            elif candidate and not details['Asset_SHA256'] and evidence_state == 'No_Traceable_Endpoint_Extraction':
                evidence_state = 'Historical_Workbook_And_Frozen_CSV_Extract'
            row.update(Target_Evidence_State=evidence_state, Exclusion_Or_Review_Reason=reason, Disposition=reason)
    if admit:
        row['Condition_Stratum'] = STRATUM[task]
    evidence = dict(
        Record_ID=rid, Task=task, Group_B_ID=row['Group_B_ID'], Source_DOI=row['DOI'], Source_Reference=source['Reference'],
        Worksheet=source['Worksheet'], Excel_Row=source['Excel_Row'], Target_Field=field,
        Frozen_CSV_Value=frozen[field], Workbook_Value=old['Historical_Workbook_Value'], AP13_Value=raw[field],
        Approved_Field_Revision=old['Approved_Field_Revision'], Row_Binding=source['Row_Match'],
        Workbook_CSV_AP13_Value_Concordant='Yes' if concordant else 'No', Evidence_Class=details['Class'] or old['Target_Evidence_State'],
        Previous_Target_Evidence_State=old['Target_Evidence_State'], Prior_Admission=old['Formal_Admission'],
        Previous_Exact_Stratum=old['Condition_Stratum'], Primary_Cohort=STRATUM[task] if admit else '',
        Prior_Review_State=dma['State'] if dma else '', Prior_Evidence_IDs=old['Evidence_IDs'],
        Asset_Path=details['Asset_Path'], Asset_SHA256=details['Asset_SHA256'], Evidence_Locator=details['Locator'],
        Source_Observation=details['Value'], Notes=details['Note'], Conditions_JSON=row['Conditions_JSON'],
        Unknown_Condition_Fields='|'.join(name for name in CONDITION_FIELDS[task] if not conditions.get(name)),
        Reported_Candidate_Rates=dma['Reported_Ramp_Values_C_min'] if dma else '', Historical_Observation_Candidate=row['Target_Observation_Candidate'],
        Formal_Admission=row['Formal_Admission'], Audit_Status=status, Decision=reason)
    return row, evidence


def write_csv(name, rows):
    path = HERE / name
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if read(path) != rows:
        raise ValueError(f'CSV round-trip failed: {name}')


def main():
    rows, evidence = build()
    write_csv('M02_Thermal_Ledger.csv', rows)
    write_csv('M02_Thermal_Evidence.csv', evidence)
    for task in TASK_FIELDS:
        subset = [row for row in evidence if row['Task'] == task]
        primary = [row for row in subset if row['Formal_Admission'] == 'Yes']
        print(task, len(primary), len({row['Group_B_ID'] for row in primary}),
              Counter(row['Decision'] for row in subset))


if __name__ == '__main__':
    main()

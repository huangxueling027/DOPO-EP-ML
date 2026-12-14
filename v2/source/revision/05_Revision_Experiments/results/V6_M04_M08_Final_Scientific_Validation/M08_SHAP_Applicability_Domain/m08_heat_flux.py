"""Measure one-factor heat-flux responses on the predeclared explanation probes."""
from copy import deepcopy
from pathlib import Path
import sys

MODULE = Path(__file__).resolve().parent
sys.path.insert(0, str(MODULE.parent))
from validation_common import FROZEN, HC05, P1, application_bindings, j, read, save, sha
from m08_domain import CONTRACT, assess_application_input


def run():
    sys.path.insert(0, str(P1))
    sys.path.insert(0, str(HC05))
    import hc05_input_fixtures as fixtures
    from p1_apply import predict_raw

    root = read(MODULE / 'M08_Application_SHAP_Local.csv')
    selection = root[root.Task.isin({'PHRR', 'THR'})][['Task', 'Record_ID', 'Model_ID', 'Group_B_ID']].drop_duplicates()
    fixture_data, schema, structures = fixtures.source_data()
    values = fixture_data.set_index(['Task', 'Record_ID'], verify_integrity=True)
    digest = sha(CONTRACT)
    support = read(P1 / 'P107_Heat_Flux_Training_Support.csv')
    release = application_bindings().query('Scenario == "Pred-A"').set_index('Task')
    output = []
    for row in selection.itertuples():
        assert release.at[row.Task, 'Model_ID'] == row.Model_ID
        payload = fixtures.to_payload(row.Task, values.loc[row.Task, row.Record_ID], structures)
        current = {'Task': row.Task, 'Record_ID': row.Record_ID, 'Group_B_ID': row.Group_B_ID,
                   'Model_ID': row.Model_ID, 'Scenario': 'Pred-A', 'Cohort_ID': 'M08_Physical_Explanation_Probes',
                   'Protocol_ID': 'M08.HeatFlux_Change_Only_35_50.1', 'Thickness_mm': payload['conditions']['thickness_mm']}
        for value in (35, 50):
            case = deepcopy(payload)
            case['conditions']['flux_kW_m2'] = float(value)
            try:
                ad = assess_application_input(row.Model_ID, case, contract_sha=digest)
                score = predict_raw(row.Task, 'Pred-A', case)[0]
                assert score['Model_ID'] == row.Model_ID
                current[f'Prediction_{value}'] = score['Prediction']
                current[f'Scientific_Domain_{value}'] = ad['Domain']
            except (ValueError, KeyError, OSError) as err:
                current[f'Hard_Refusal_{value}'] = str(err)
        current['Effect_50_minus_35'] = (current['Prediction_50'] - current['Prediction_35']
                                        if 'Prediction_50' in current and 'Prediction_35' in current else None)
        output.append(current)
    save(MODULE / 'M08_Heat_Flux_Probe_Responses.csv', output)
    save(MODULE / 'M08_Heat_Flux_Training_Support_Inherited.csv', support)
    print(f'{len(output)} frozen existing formulation probes; no fits or outcome reads.')


if __name__ == '__main__':
    run()

"""Result-reader tests: exact pairing, unknown coverage, and incomplete inputs."""
import json

import pytest

from outputs.protected_force_20261109.contact_ablation.report import (
    build_report, markdown, paired, size_band, size_ratio,
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


@pytest.fixture
def panel(tmp_path):
    cases = [dict(seed=index, object_type='cup', object_dimensions=dict(radius=size, height=size))
             for index, size in enumerate((.8, 1., 1.2), 1)]
    setup = tmp_path / 'setup.json'
    write(setup, dict(cases=cases, environment=dict(objects=dict(cup=dict(dimensions=dict(radius=1., height=1.))))))
    runs = {name: tmp_path / 'runs' / name for name in ('reference', 'approach', 'contacts')}
    evaluations = {name: tmp_path / 'evaluations' / name for name in runs}
    for name, path in runs.items():
        states = (True, False, False) if name == 'reference' else (False, True, False)
        rows = [dict(step=5 * (index + 1), case=case, success=success,
                     status='complete' if success else 'missed_pickup')
                for index, (case, success) in enumerate(zip(cases, states))]
        lines(path / 'episodes.jsonl', rows)
        lines(path / 'updates.jsonl', [dict(step=20, optimization={}, metrics={})])
        checkpoint = path / 'checkpoints/step_000000020/policy.zip'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'presence check only; never loaded by report')
        for row in rows:
            write(evaluations[name] / f"{row['case']['seed']}.json", row)
        write(evaluations[name] / 'summary.json', dict(policies=dict(policy=dict(count=3, successes=1))))
    return dict(run_paths=runs, evaluation_paths=evaluations, setup_path=setup, steps=20)


def test_complete_panel_pairs_rescues_and_losses_without_inventing_physics(panel):
    result = build_report(**panel)
    assert result['status'] == 'complete'
    pair = result['final_evaluation_pairs']['approach']
    assert pair['rescued_seeds'] == [2]
    assert pair['lost_seeds'] == [1]
    assert pair['net_success_change'] == 0
    measured = result['final_evaluation']['reference']['physical']['overall']['measurements']
    assert measured['physical_pickup'] == dict(true=0, false=0, unknown=3)
    assert '0 rescues' not in markdown(result)
    assert result['final_evaluation']['reference']['episodes']['failure_counts']['missed_pickup'] == 2


def test_equal_step_budget_does_not_claim_equal_training_scene_counts(panel):
    path = panel['run_paths']['contacts'] / 'episodes.jsonl'
    original = [json.loads(line) for line in path.read_text().splitlines()]
    lines(path, original[:2])
    result = build_report(**panel)
    matched = result['scene_matched_training']['contacts']
    assert matched['episodes'] == 2
    assert matched['unmatched_reference_episodes'] == 1
    assert matched['unmatched_candidate_episodes'] == 0
    assert matched['candidate_last_step'] == matched['reference_last_step'] == 10


def test_missing_evaluation_cannot_become_zero_failure_complete_panel(panel):
    path = panel['evaluation_paths']['contacts']
    (path / '3.json').unlink()
    (path / 'summary.json').unlink()
    result = build_report(**panel)
    assert result['status'] == 'incomplete'
    assert result['final_evaluation']['contacts']['missing_seeds'] == [3]
    assert not result['final_evaluation']['contacts']['summary_present']
    assert 'contacts' not in result['final_evaluation_pairs']


def test_evaluation_scene_metadata_mismatch_is_incompatible(panel):
    path = panel['evaluation_paths']['approach'] / '1.json'
    row = json.loads(path.read_text())
    row['case']['object_dimensions']['radius'] = .7
    write(path, row)
    result = build_report(**panel)
    assert result['status'] == 'incompatible'
    assert 'approach' not in result['final_evaluation_pairs']


def test_training_pairing_stops_at_first_full_case_mismatch(panel):
    path = panel['run_paths']['approach'] / 'episodes.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1]['case']['object_dimensions']['radius'] = .7
    lines(path, rows)
    result = build_report(**panel)
    paired_rows = result['scene_matched_training']['approach']
    assert paired_rows['episodes'] == 1
    assert paired_rows['first_case_mismatch']['episode_index'] == 1


def test_size_bands_use_all_nominal_dimensions_and_keep_unknown_explicit():
    nominal = dict(cup=dict(dimensions=dict(radius=2., height=4.)))
    case = dict(object_type='cup', object_dimensions=dict(radius=1., height=8.))
    assert size_ratio(case, nominal) == pytest.approx(1.)
    assert size_band(case, nominal) == 'at_or_above_nominal'
    assert size_band(dict(object_type='cup'), nominal) == 'unknown'
    with pytest.raises(ValueError):
        paired([dict(case=case, success=True)], [], nominal)


def test_terminal_telemetry_reports_per_object_medians_and_missing_coverage(panel):
    path = panel['run_paths']['approach'] / 'episodes.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    metrics = [dict(row, ablation_metrics=dict(
        physical_pickup_observed=True, pre_closure_tilt=dict(samples=10, peak_degrees=value),
        all_three_inner_pads_loaded_fraction=.8, mean_relative_linear_speed_m_s=.01))
        for row, value in zip(rows[:2], (10., 20.))]
    lines(panel['run_paths']['approach'] / 'episode_metrics.jsonl', metrics)
    lines(panel['evaluation_paths']['approach'] / 'physical_episodes.jsonl', metrics)
    result = build_report(**panel)
    for source in (result['step_matched_training'], result['final_evaluation']):
        measured = source['approach']['telemetry']['by_object']['cup']
        assert measured['telemetry_records'] == 2
        assert measured['missing_telemetry'] == 1
        assert measured['episode_distributions']['pre_closure_peak_tilt_degrees']['median'] == 15.
        assert measured['episode_distributions']['holding_samples']['median'] is None
        assert source['reference']['telemetry']['overall']['telemetry_records'] == 0


def test_duplicate_terminal_telemetry_is_an_explicit_error(panel):
    row = json.loads((panel['run_paths']['approach'] / 'episodes.jsonl').read_text().splitlines()[0])
    lines(panel['run_paths']['approach'] / 'episode_metrics.jsonl', [row, row])
    with pytest.raises(ValueError, match='Duplicate terminal telemetry seed'):
        build_report(**panel)

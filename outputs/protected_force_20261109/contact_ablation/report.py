"""Read saved ablation results and write a comparison; never simulate or train.

Equal decision budgets and equal scene prefixes are reported separately.
Final rescues/losses require the complete, identical setup evaluation panel.
Missing physical fields remain unknown through the existing comparison helpers.
"""
import json
import math
from pathlib import Path
from statistics import geometric_mean, mean, median

from outputs.protected_force_20261109.coordinated_training_report import records, outcomes
from outputs.protected_force_20261109.task_priority.comparison import (
    physical_rows, physical_summary, paired_physical,
)


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[2]
STEPS = 50176
SETUP = WORKSPACE / 'outputs/cup_no_carton_fresh50k_20261110/settings.json'
RUNS = {
    'reference': WORKSPACE / 'runs/merged_split_loss_fresh50k_20261112',
    'approach': WORKSPACE / 'runs/merged_approach_reward_fresh50k_20261112',
    'contacts': WORKSPACE / 'runs/merged_contact_inputs_fresh50k_20261112',
}
EVALUATIONS = {name: ROOT / 'evaluations' / name for name in RUNS}
SIZE_DEFINITION = (
    'Per-family geometric mean of every recorded object dimension divided by its '
    'configured nominal value. Bands are below nominal (<1) and at/above nominal '
    '(>=1), not fitted thresholds. This dimension index includes wall/neck/thickness '
    'parameters and is not volume or a proven grasp-difficulty threshold. Actual '
    'dimension ranges are reported separately.'
)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def normalized(rows):
    return [dict(row, status=(row.get('terminal_failure_reason') or row.get('reason')
                             or row.get('status') or 'unspecified')) for row in rows]


def size_ratio(case, nominal):
    dimensions = case.get('object_dimensions')
    expected = nominal.get(case.get('object_type'), {}).get('dimensions')
    if not dimensions or not expected or set(dimensions) != set(expected):
        return None
    ratios = [dimensions[key] / expected[key] for key in sorted(expected)
              if expected[key] > 0 and dimensions[key] > 0]
    if len(ratios) != len(expected) or not all(math.isfinite(value) for value in ratios):
        return None
    return float(geometric_mean(ratios))


def size_band(case, nominal):
    ratio = size_ratio(case, nominal)
    return 'unknown' if ratio is None else ('below_nominal' if ratio < 1. else 'at_or_above_nominal')


def dimension_ranges(rows):
    names = sorted({key for row in rows for key in row['case'].get('object_dimensions', {})})
    result = {}
    for name in names:
        values = [row['case']['object_dimensions'][name] for row in rows
                  if name in row['case'].get('object_dimensions', {})]
        result[name] = dict(count=len(values), minimum=min(values), median=median(values), maximum=max(values))
    return result


def grouped(rows, nominal):
    """Outcome counts retain raw reasons; size groups are always within family."""
    rows = normalized(rows)
    result = outcomes(rows)
    result['failure_counts'] = {key: result['failures'].get(key, 0)
                                for key in ('missed_pickup', 'object_lost', 'timeout')}
    result['by_object'] = {}
    for kind in sorted({row['case']['object_type'] for row in rows}):
        selected = [row for row in rows if row['case']['object_type'] == kind]
        entry = outcomes(selected)
        entry.pop('by_object')
        entry['dimension_ranges_metres'] = dimension_ranges(selected)
        entry['size_bands'] = {}
        for band in ('below_nominal', 'at_or_above_nominal', 'unknown'):
            subset = [row for row in selected if size_band(row['case'], nominal) == band]
            if subset:
                summary = outcomes(subset)
                summary.pop('by_object')
                summary['dimension_ranges_metres'] = dimension_ranges(subset)
                entry['size_bands'][band] = summary
        result['by_object'][kind] = entry
    return result


TELEMETRY_FIELDS = {
    'pre_closure_peak_tilt_degrees': ('pre_closure_tilt', 'peak_degrees'),
    'pre_pickup_peak_tilt_degrees': ('pre_pickup_tilt', 'peak_degrees'),
    'first_pickup_seconds': ('first_pickup_seconds',),
    'holding_samples': ('holding_samples',),
    'all_three_inner_pads_loaded_fraction': ('all_three_inner_pads_loaded_fraction',),
    'all_three_to_fewer_loaded_transitions': ('all_three_to_fewer_loaded_transitions',),
    'mean_relative_linear_speed_m_s': ('mean_relative_linear_speed_m_s',),
    'peak_relative_linear_speed_m_s': ('peak_relative_linear_speed_m_s',),
    'mean_relative_angular_speed_rad_s': ('mean_relative_angular_speed_rad_s',),
    'peak_relative_angular_speed_rad_s': ('peak_relative_angular_speed_rad_s',),
}


def telemetry_summary(path, rows):
    """Join terminal metadata exactly; reference training may have no telemetry."""
    logged = records(path)
    indexed = {row['case']['seed']: row for row in logged}
    if len(indexed) != len(logged):
        raise ValueError(f'Duplicate terminal telemetry seed in {path}')
    joined = []
    for row in rows:
        saved = indexed.get(row['case']['seed'])
        if saved is not None and (saved['case'] != row['case'] or saved['success'] != row['success']):
            raise ValueError(f'Terminal telemetry differs from episode: {row["case"]["seed"]}')
        metrics = saved.get('ablation_metrics') if saved is not None else None
        joined.append((row, metrics if isinstance(metrics, dict) else None))

    def summary(group):
        values = {}
        for field, route in TELEMETRY_FIELDS.items():
            observed = []
            for _, metrics in group:
                value = metrics
                for key in route:
                    value = value.get(key) if isinstance(value, dict) else None
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                    observed.append(float(value))
            values[field] = dict(count=len(observed), missing_or_inapplicable=len(group) - len(observed),
                minimum=min(observed) if observed else None, median=median(observed) if observed else None,
                mean=mean(observed) if observed else None, maximum=max(observed) if observed else None)
        picked = [(metrics or {}).get('physical_pickup_observed') for _, metrics in group]
        return dict(episodes=len(group), telemetry_records=sum(metrics is not None for _, metrics in group),
            missing_telemetry=sum(metrics is None for _, metrics in group),
            pickup_observed=dict(true=sum(value is True for value in picked),
                false=sum(value is False for value in picked), unknown=sum(value is None for value in picked)),
            episode_distributions=values)

    return dict(source=str(path), source_present=Path(path).exists(), overall=summary(joined),
        by_object={kind: summary([(row, metrics) for row, metrics in joined
            if row['case']['object_type'] == kind]) for kind in sorted({row['case']['object_type'] for row in rows})},
        definition='Distributions of per-episode policy-endpoint summaries. Missing or inapplicable measurements '
            'remain null, including holding statistics for episodes without a measured holding interval. '
            'Fractions and episode means are not pooled across unequal episode lengths.')


def _training(path, steps, nominal):
    path = Path(path)
    episode_path, update_path = path / 'episodes.jsonl', path / 'updates.jsonl'
    rows = normalized([row for row in records(episode_path) if row['step'] <= steps])
    updates = [row for row in records(update_path) if row['step'] <= steps]
    checkpoint = path / f'checkpoints/step_{steps:09d}/policy.zip'
    physical = physical_rows(path / 'physical_episodes.jsonl', rows)
    latest = updates[-1]['step'] if updates else None
    acquisition_present = sum(isinstance(row.get('acquisition_summary'), dict) for row in rows)
    summary = dict(path=str(path), present=episode_path.exists(),
        completed_budget=latest == steps and checkpoint.is_file(),
        latest_complete_update=latest, final_checkpoint_present=checkpoint.is_file(),
        episodes=grouped(rows, nominal), physical=physical_summary(physical),
        last_completed_episode_step=rows[-1]['step'] if rows else None,
        acquisition_summary_records=acquisition_present,
        telemetry=telemetry_summary(path / 'episode_metrics.jsonl', rows),
        missing_files=[str(p) for p in (episode_path, update_path, checkpoint) if not p.exists()])
    if updates:
        summary['optimizer_accounting'] = updates[-1].get('optimization')
        summary['final_logged_metrics'] = updates[-1].get('metrics')
    return summary, rows, physical


def _evaluation(path, cases, nominal):
    path = Path(path)
    rows, missing, errors = [], [], []
    for case in cases:
        source = path / f"{case['seed']}.json"
        if not source.exists():
            missing.append(case['seed'])
            continue
        saved = read(source)
        if 'case' in saved and saved['case'] != case:
            errors.append(f"Scene differs from setup: {case['seed']}")
        if not isinstance(saved.get('success'), bool):
            errors.append(f"Missing boolean success: {case['seed']}")
            continue
        rows.append(dict(saved, case=case))
    rows = normalized(rows)
    summary_path = path / 'summary.json'
    summary = read(summary_path) if summary_path.exists() else None
    if summary is not None:
        policy = summary.get('policies', {}).get('policy', {})
        if policy.get('count') != len(cases):
            errors.append('Evaluation summary count differs from the setup panel')
        if not missing and policy.get('successes') != sum(row['success'] for row in rows):
            errors.append('Evaluation summary successes differ from individual records')
    physical = physical_rows(path / 'physical_episodes.jsonl', rows)
    return dict(path=str(path), complete=not missing and not errors and summary is not None,
        expected_cases=len(cases), recorded_cases=len(rows), missing_seeds=missing,
        summary_present=summary is not None, integrity_errors=errors,
        episodes=grouped(rows, nominal), physical=physical_summary(physical),
        telemetry=telemetry_summary(path / 'physical_episodes.jsonl', rows)), rows, physical


def paired(candidate, reference, nominal):
    """Exact full-case pairing, never pairing merely by family or seed."""
    if len(candidate) != len(reference) or any(a['case'] != b['case'] for a, b in zip(candidate, reference)):
        raise ValueError('Paired rows must contain the same complete cases in the same order')
    pairs = list(zip(candidate, reference))

    def summary(selected):
        rescues = [a['case']['seed'] for a, b in selected if a['success'] and not b['success']]
        losses = [a['case']['seed'] for a, b in selected if b['success'] and not a['success']]
        return dict(episodes=len(selected), candidate_successes=sum(a['success'] for a, _ in selected),
            reference_successes=sum(b['success'] for _, b in selected),
            rescued_seeds=rescues, lost_seeds=losses, net_success_change=len(rescues) - len(losses))

    result = summary(pairs)
    result['by_object'] = {}
    for kind in sorted({a['case']['object_type'] for a, _ in pairs}):
        selected = [(a, b) for a, b in pairs if a['case']['object_type'] == kind]
        entry = summary(selected)
        entry['size_bands'] = {band: summary([(a, b) for a, b in selected
            if size_band(a['case'], nominal) == band]) for band in
            ('below_nominal', 'at_or_above_nominal', 'unknown')
            if any(size_band(a['case'], nominal) == band for a, _ in selected)}
        result['by_object'][kind] = entry
    return result


def build_report(run_paths=None, evaluation_paths=None, setup_path=SETUP, steps=STEPS):
    paths = RUNS if run_paths is None else {key: Path(value) for key, value in run_paths.items()}
    eval_paths = EVALUATIONS if evaluation_paths is None else {key: Path(value) for key, value in evaluation_paths.items()}
    if set(paths) != {'reference', 'approach', 'contacts'} or set(eval_paths) != set(paths):
        raise ValueError('Exactly reference, approach and contacts paths are required')
    setup = read(setup_path)
    cases, nominal = setup['cases'], setup['environment']['objects']
    if len({case['seed'] for case in cases}) != len(cases):
        raise ValueError('Setup evaluation seeds must be unique')
    training, train_rows, train_physical = {}, {}, {}
    evaluation, eval_rows, eval_physical = {}, {}, {}
    for name, path in paths.items():
        training[name], train_rows[name], train_physical[name] = _training(path, steps, nominal)
        evaluation[name], eval_rows[name], eval_physical[name] = _evaluation(eval_paths[name], cases, nominal)
    scene_matched, eval_pairs = {}, {}
    reference = train_rows['reference']
    for name in ('approach', 'contacts'):
        candidate = train_rows[name]
        count = 0
        for left, right in zip(candidate, reference):
            if left['case'] != right['case']:
                break
            count += 1
        result = paired(candidate[:count], reference[:count], nominal)
        result.update(candidate_last_step=candidate[count - 1]['step'] if count else None,
            reference_last_step=reference[count - 1]['step'] if count else None,
            unmatched_candidate_episodes=len(candidate) - count,
            unmatched_reference_episodes=len(reference) - count,
            first_case_mismatch=None if count == min(len(candidate), len(reference)) else dict(
                episode_index=count, candidate=candidate[count]['case'], reference=reference[count]['case']),
            physical=paired_physical(train_physical[name][:count], train_physical['reference'][:count]))
        scene_matched[name] = result
        if evaluation[name]['complete'] and evaluation['reference']['complete']:
            eval_pairs[name] = paired(eval_rows[name], eval_rows['reference'], nominal)
            eval_pairs[name]['physical'] = paired_physical(eval_physical[name], eval_physical['reference'])
    complete = all(row['completed_budget'] for row in training.values()) and all(row['complete'] for row in evaluation.values())
    incompatible = any(row['integrity_errors'] for row in evaluation.values())
    return dict(status='incompatible' if incompatible else ('complete' if complete else 'incomplete'),
        steps_per_arm=steps, expected_evaluation_cases=len(cases), setup=str(setup_path),
        size_definition=SIZE_DEFINITION, step_matched_training=training,
        scene_matched_training=scene_matched, final_evaluation=evaluation,
        final_evaluation_pairs=eval_pairs,
        limitations=[
            'One training seed and a reused development panel; no unseen-object generalization claim.',
            'Equal steps may complete different episode counts. Exact training scene prefixes can occur at different update numbers and use different exploration draws.',
            'Training terminal labels alone do not distinguish transport drops from opening outside containment; physical fields remain unknown when absent.',
            'A successful final placement need not imply stable three-finger acquisition or retention.',
            'No raw training-return comparison is used across changed reward definitions.',
            'Initialization, checkpoint and production-integrity validation are performed by the runner; this result reader does not infer that they passed.',
        ])


def markdown(report):
    lines = ['# Approach reward and contact-input ablations', '',
        f"Status: **{report['status']}**. Budget: {report['steps_per_arm']:,} decisions per arm; "
        f"evaluation panel: {report['expected_evaluation_cases']} identical setup cases.", '',
        'Approach adds the existing disturbance cost only. Contacts adds measured patch inputs only. '
        'The saved split-loss reference supplies the common initialization and comparison.', '',
        '| Arm | Training successes / completed episodes | Last update | Evaluation successes / recorded cases | Evaluation complete |',
        '|---|---:|---:|---:|---|']
    for name, training in report['step_matched_training'].items():
        train, evaluation = training['episodes'], report['final_evaluation'][name]
        score = evaluation['episodes']
        lines.append(f"| {name} | {train['successes']}/{train['episodes']} | "
            f"{training['latest_complete_update']} | {score['successes']}/{score['episodes']} | {evaluation['complete']} |")
    lines.extend(['', 'Training comparisons at equal steps include different completed scene counts. '
        'The exact common scene prefixes below are separate stochastic comparisons, not frozen-policy evaluations.', '',
        '| Candidate | Matched training scenes | Candidate / reference successes | Unmatched candidate / reference |',
        '|---|---:|---:|---:|'])
    for name, row in report['scene_matched_training'].items():
        lines.append(f"| {name} | {row['episodes']} | {row['candidate_successes']}/{row['reference_successes']} | "
                     f"{row['unmatched_candidate_episodes']}/{row['unmatched_reference_episodes']} |")
    lines.extend(['', 'Final evaluation counts include every recorded failure, including planning failures. '
        'Paired rescues/losses appear only after both complete panels are available.', '',
        '| Arm | Missed pickup | Object lost | Timeout | Other failures |', '|---|---:|---:|---:|---:|'])
    for name, row in report['final_evaluation'].items():
        failure = row['episodes']['failures']
        values = [failure.get(key, 0) for key in ('missed_pickup', 'object_lost', 'timeout')]
        lines.append(f"| {name} | {values[0]} | {values[1]} | {values[2]} | {sum(failure.values()) - sum(values)} |")
    for name, row in report['final_evaluation_pairs'].items():
        lines.extend(['', f"**{name}:** {len(row['rescued_seeds'])} rescues, {len(row['lost_seeds'])} lost successes; "
            f"net {row['net_success_change']:+d}. Rescued seeds: {row['rescued_seeds']}. Lost seeds: {row['lost_seeds']}."])
    lines.extend(['', '| Object / size band | Reference | Approach | Contacts |', '|---|---:|---:|---:|'])
    kinds = sorted({kind for row in report['final_evaluation'].values() for kind in row['episodes']['by_object']})
    for kind in kinds:
        for band in (None, 'below_nominal', 'at_or_above_nominal', 'unknown'):
            cells, present = [], False
            for name in ('reference', 'approach', 'contacts'):
                row = report['final_evaluation'][name]['episodes']['by_object'].get(kind, {})
                if band is not None:
                    row = row.get('size_bands', {}).get(band, {})
                present |= bool(row)
                cells.append(f"{row['successes']}/{row['episodes']}" if row else '—')
            if present:
                lines.append(f"| {kind}{' / ' + band if band else ''} | {' | '.join(cells)} |")
    lines.extend(['', report['size_definition'], '',
        '| Arm / object | Telemetry episodes | Median pre-closure peak tilt (degrees) | Median three-pad holding fraction | Median episode-mean relative speed (m/s) |',
        '|---|---:|---:|---:|---:|'])
    for name, row in report['final_evaluation'].items():
        for kind, measured in row['telemetry']['by_object'].items():
            values = measured['episode_distributions']
            cells = []
            for field in ('pre_closure_peak_tilt_degrees', 'all_three_inner_pads_loaded_fraction',
                          'mean_relative_linear_speed_m_s'):
                value = values[field]
                cells.append(f"{value['median']:.4g} (n={value['count']})" if value['count'] else '—')
            lines.append(f"| {name} / {kind} | {measured['telemetry_records']}/{measured['episodes']} | {' | '.join(cells)} |")
    lines.extend(['', 'Telemetry values are per-episode endpoint summaries; sample coverage is shown. '
        'Missing holding intervals do not become zero slip or perfect retention.', '',
        'Dimension minima/medians/maxima, per-object failure labels, physical measurement coverage '
        'and all paired physical transitions are in `comparison.json`. Unknown measurements are never filled from success labels.', '',
        'Incomplete inputs:'])
    missing = []
    for name, row in report['step_matched_training'].items():
        if not row['completed_budget']:
            missing.append(f"- {name} training has not supplied the final completed update and checkpoint.")
    for name, row in report['final_evaluation'].items():
        if not row['complete']:
            missing.append(f"- {name} evaluation: {len(row['missing_seeds'])} missing scene files; "
                f"summary present={row['summary_present']}; integrity errors={row['integrity_errors']}.")
    lines.extend(missing or ['None.'])
    lines.extend(['', *[f'- {item}' for item in report['limitations']]])
    return '\n'.join(lines) + '\n'


def main():
    report = build_report()
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (ROOT / 'REPORT.md').write_text(markdown(report), encoding='utf-8')
    print(json.dumps(dict(status=report['status'], steps=report['steps_per_arm'],
        evaluation={name: dict(complete=row['complete'], recorded=row['recorded_cases'])
                    for name, row in report['final_evaluation'].items()})))


if __name__ == '__main__':
    main()

"""Read-only, equal-budget training comparison; this is not an evaluation."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median


CANDIDATE = Path('runs/merged_coordinated_acquisition_fresh12k_20261112')
REFERENCE = Path('runs/merged_terminal_failure_corrected_fresh50k_20261111')
STEPS = 12288


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def outcomes(rows):
    return dict(episodes=len(rows), successes=sum(row['success'] for row in rows),
                success_rate=mean(row['success'] for row in rows) if rows else None,
                failures=dict(Counter(row.get('terminal_failure_reason', row['status'])
                                      for row in rows if not row['success'])),
                by_object={kind: dict(episodes=sum(row['case']['object_type'] == kind for row in rows),
                    successes=sum(row['success'] and row['case']['object_type'] == kind for row in rows))
                    for kind in sorted({row['case']['object_type'] for row in rows})})


def training(rows, updates):
    windows = {f'{lo}-{hi}': outcomes([row for row in rows if lo < row['step'] <= hi])
               for lo, hi in ((0, 4096), (4096, 8192), (8192, STEPS))}
    rolling = [dict(through_step=rows[i-1]['step'], successes=sum(row['success'] for row in rows[i-20:i]))
               for i in range(20, len(rows)+1)]
    last = updates[-1]
    return dict(overall=outcomes(rows), step_windows=windows,
                first20=outcomes(rows[:20]), last20=outcomes(rows[-20:]),
                rolling20=rolling, peak20=max(rolling, key=lambda item: item['successes']) if rolling else None,
                before_first_update=outcomes([row for row in rows if row['step'] <= 1024]),
                last_completed_episode_step=rows[-1]['step'] if rows else None,
                optimizer_accounting=last['optimization'],
                final_metrics={name: last['metrics']['train/'+name] for name in
                    ('learning_rate', 'approx_kl', 'clip_fraction', 'explained_variance', 'std', 'value_loss')},
                maximum_kl=max(row['metrics']['train/approx_kl'] for row in updates),
                median_kl=median(row['metrics']['train/approx_kl'] for row in updates))


def compare(candidate=CANDIDATE, reference=REFERENCE):
    paths = dict(candidate=candidate, reference=reference)
    manifests = {name: json.loads((path/'manifest.json').read_text()) for name, path in paths.items()}
    episodes = {name: [row for row in records(path/'episodes.jsonl') if row['step'] <= STEPS]
                for name, path in paths.items()}
    updates = {name: [row for row in records(path/'updates.jsonl') if row['step'] <= STEPS]
               for name, path in paths.items()}
    if (manifests['candidate']['status'] not in ('complete', 'training_complete_screen_pending')
            or any(not rows or rows[-1]['step'] != STEPS for rows in updates.values())
            or not (candidate/f'checkpoints/step_{STEPS:09d}/policy.zip').exists()):
        return dict(status='incomplete', required_steps=STEPS,
                    latest_complete_updates={name: rows[-1]['step'] if rows else 0 for name, rows in updates.items()},
                    completed_episodes={name: len(rows) for name, rows in episodes.items()})
    configs = {name: json.loads((path/'configuration.json').read_text()) for name, path in paths.items()}
    for config in configs.values():
        config.pop('total_timesteps', None)
    checks = dict(environment_matches=manifests['candidate']['resolved_environment'] == manifests['reference']['resolved_environment'],
                  controller_matches=manifests['candidate']['resolved_controller'] == manifests['reference']['resolved_controller'],
                  settings_except_budget_match=configs['candidate'] == configs['reference'],
                  terminal_settings_match=json.loads((candidate/'terminal_failure.json').read_text()) ==
                                          json.loads((reference/'terminal_failure.json').read_text()),
                  initial_weights_match_reference=json.loads((candidate/'contracts.json').read_text())['initial_weights_match_reference'])
    if not all(checks.values()):
        return dict(status='incompatible', checks=checks)
    left, right = episodes['candidate'], episodes['reference']
    prefix = 0
    for new, old in zip(left, right):
        if new['case'] != old['case']:
            break
        prefix += 1
    matched = list(zip(left[:prefix], right[:prefix]))
    rescues = [new['case']['seed'] for new, old in matched if new['success'] and not old['success']]
    losses = [new['case']['seed'] for new, old in matched if old['success'] and not new['success']]
    paired = dict(episodes=prefix, full_cases_match=True, candidate=outcomes(left[:prefix]),
                  reference=outcomes(right[:prefix]), rescued_seeds=rescues, lost_seeds=losses,
                  net_success_change=len(rescues)-len(losses),
                  candidate_last_step=left[prefix-1]['step'] if prefix else None,
                  reference_last_step=right[prefix-1]['step'] if prefix else None,
                  by_object={})
    for kind in sorted({new['case']['object_type'] for new, _ in matched}):
        pairs = [(new, old) for new, old in matched if new['case']['object_type'] == kind]
        paired['by_object'][kind] = dict(episodes=len(pairs),
            rescued_seeds=[new['case']['seed'] for new, old in pairs if new['success'] and not old['success']],
            lost_seeds=[new['case']['seed'] for new, old in pairs if old['success'] and not new['success']])
    return dict(status='complete', steps_per_arm=STEPS, checks=checks,
                runs={name: str(path) for name, path in paths.items()},
                training={name: training(episodes[name], updates[name]) for name in paths},
                exact_case_prefix=paired,
                first_case_mismatch=None if prefix == min(len(left), len(right)) else
                    dict(episode_index=prefix, candidate=left[prefix]['case'], reference=right[prefix]['case']),
                unmatched_completed_episodes={name: len(rows)-prefix for name, rows in episodes.items()},
                interpretation='Stochastic training outcomes, not deterministic evaluation. Equal steps may finish '
                    'different episode counts. Matched scenes can occur at different optimizer updates and use '
                    'different exploration draws. Initial warm-up/controller success is not proof of PPO learning.')


if __name__ == '__main__':
    report = compare()
    print(json.dumps(report, indent=2))
    if report['status'] == 'complete':
        (CANDIDATE/'training_comparison.json').write_text(json.dumps(report, indent=2))
    else:
        raise SystemExit(2)

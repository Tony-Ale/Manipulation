"""Evaluate one controller on the configured scenes."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from environment.cases import prepare_sampling, validate_sampling_domain
from environment.config import ROOT, load_yaml, write_json
from environment.visualization.session import ViewerClosed
from .splits import digest, native_provenance, prepare_cases, source_hashes
from .checkpoint import policy_checkpoint
from .records import record_episode, record_summary


def _outcomes(results):
    count = len(results)
    successes = sum(bool(row["success"]) for row in results)
    planned = [row for row in results if row["plan_available"]]
    contacts = [row["collision_seconds"] for row in results if "collision_seconds" in row]
    return {"count": count, "successes": successes, "success_rate": successes / count,
            "mean_collision_seconds": float(np.mean(contacts)) if contacts else None,
            "completed": sum(bool(row["completed"]) for row in results),
            "planning_failures": count - len(planned),
            "conditional_on_plan": {
                "count": len(planned), "successes": sum(bool(row["success"]) for row in planned),
                "success_rate": (sum(bool(row["success"]) for row in planned) / len(planned)
                                 if planned else None)}}


def summarize(rows):
    """Report each policy separately; never pool repeated scenes as independent."""
    if not rows:
        raise ValueError("Evaluation requires at least one case")
    names = tuple(rows[0]["policies"])
    if any(tuple(row["policies"]) != names for row in rows):
        raise ValueError("Every case must contain the same policy runs")
    paired = "baseline" in rows[0]
    if any(("baseline" in row) != paired for row in rows):
        raise ValueError("Every case must use the same comparison protocol")
    baseline = [row["baseline"] for row in rows] if paired else None
    policies = {}
    for name in names:
        results = [row["policies"][name] for row in rows]
        policies[name] = _outcomes(results)
        if paired:
            improved = sum(not old["success"] and new["success"] for old, new in zip(baseline, results))
            worsened = sum(old["success"] and not new["success"] for old, new in zip(baseline, results))
            policies[name].update(paired_improvement=(improved-worsened)/len(rows),
                                  improved_cases=improved, worsened_cases=worsened)
    summary = {"policies": policies}
    if paired:
        summary["baseline"] = _outcomes(baseline)
    kinds = sorted({row["case"]["object_type"] for row in rows
                    if "case" in row and "object_type" in row["case"]})
    if len(kinds) > 1:
        # Reuse the same paired statistics rather than maintain a second scorer.
        summary["by_object_type"] = {
            kind: summarize([row for row in rows if row["case"].get("object_type") == kind])
            for kind in kinds}
    return summary


def format_eval_result(summary, policy):
    def scores(group):
        return group["baseline"] if policy == "baseline" else group["policies"][policy]

    total = scores(summary)
    parts = [f"{total['successes']}/{total['count']} successes ({total['success_rate']:.0%})",
             f"planning failures {total['planning_failures']}"]
    for kind, group in summary.get("by_object_type", {}).items():
        result = scores(group)
        parts.append(f"{kind} {result['successes']}/{result['count']}")
    return " | ".join(parts)


def rollout(make_env, case, predict=None, *, policy_outputs=True, compute_reward=False):
    """Score physical placement. Request reward terms explicitly for diagnostics."""
    if predict is not None and not policy_outputs:
        raise ValueError('Policy evaluation requires policy observations')
    env, plan_available, phase = None, False, "reset"
    try:
        env = make_env(case)
        env.policy_outputs = policy_outputs
        observation, info = env.reset(seed=int(case["seed"]), compute_reward=compute_reward)
        plan_available = bool(info["plan_available"])
        phase = "execution"
        while True:
            if predict is not None and plan_available:
                phase = "prediction"
                action = predict(observation)
                phase = "execution"
            else:
                action = np.zeros(env.action_space.shape, dtype=np.float32)
            observation, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                return {**info, "plan_available": plan_available,
                        "terminated": bool(terminated), "truncated": bool(truncated)}
    except ViewerClosed:
        raise
    except Exception as error:
        if phase == "prediction":
            raise RuntimeError(f"PPO prediction failed for seed {case['seed']}: {error}") from error
        if not isinstance(error, (ValueError, RuntimeError, FloatingPointError)):
            raise
        plan_available = bool(getattr(env, "plan_available", plan_available))
        status = "invalid_numerics" if isinstance(error, FloatingPointError) else "planning_or_solver_error"
        return {"completed": False, "success": False, "plan_available": plan_available,
                "status": status, "error_phase": phase, "error": str(error)}
    finally:
        if env is not None:
            env.close()


def evaluate_cases(make_env, cases, output, manifest, *, policy="baseline", predict=None):
    """Run the selected controller once per scene and record each outcome."""
    if not cases:
        raise ValueError("Provide at least one case")
    baseline = policy == "baseline"
    if baseline != (predict is None):
        raise ValueError("Only checkpoint evaluation takes a policy predictor")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", {**manifest, "case_sha256": digest(cases)})
    label = "baseline" if baseline else f"PPO ({policy})"
    print(f"Evaluating {label} on {len(cases)} scenes", flush=True)
    rows = []
    successes = 0
    for index, case in enumerate(cases, start=1):
        outcome = rollout(make_env, case, predict, policy_outputs=not baseline)
        row = {"case": case, "policies": {}}
        if baseline:
            row["baseline"] = outcome
        else:
            row["policies"][policy] = outcome
        rows.append(row)
        record_episode(output, manifest.get("training_steps", ""), row)
        successes += int(outcome["success"])
        if index % 10 == 0 and index < len(cases):
            print(f"Eval {index}/{len(cases)} scenes | {successes}/{index} successes", flush=True)
    result = {"status": "complete", **summarize(rows), "cases": rows}
    record_summary(output, manifest.get("training_steps", ""), result)
    print(f"Eval complete | {format_eval_result(result, policy)}\nResults: {output}", flush=True)
    return result


def main():
    """Evaluate the selected controller on test or validation scenes."""
    from .config import load_config
    from .seated_env import SeatedFeedbackEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", default="configs/environment.yaml")
    parser.add_argument("--controller", default="configs/controller.yaml")
    parser.add_argument("--config", default="configs/rl.yaml")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--policy", help="Override test.policy with 'baseline', a run folder or a checkpoint")
    parser.add_argument("--output")
    args = parser.parse_args()
    environment, controller, config = load_yaml(args.environment), load_yaml(args.controller), load_config(args.config)
    environment["viewer"]["mode"] = "off"
    settings = config[args.split]
    environment = prepare_sampling(environment)
    validate_sampling_domain(environment)
    cases = prepare_cases(environment, settings)
    case_source = {"method": "object_balanced_seeds" if settings["balance_objects"] else "sequential_seeds",
                   "seed": settings["seed"], "count": len(cases)}

    selected = config["test"]["policy"] if args.policy is None else args.policy
    output = ROOT / (args.output or config["test"]["output"])
    manifest = {"split": args.split, "case_source": case_source, "policy": selected,
                "environment": environment, "controller": controller, "rl": config,
                "source_sha256": source_hashes(), "native_helper": native_provenance(), "policies": {}}
    if selected == "baseline":
        def baseline_env(case):
            return SeatedFeedbackEnv(environment, controller, config, case=case, learned_force=False)

        manifest["policy_mode"] = "analytical baseline"
        evaluate_cases(baseline_env, cases, output, manifest)
        return

    from .training import load_agent, checkpoint_metadata

    path = policy_checkpoint(ROOT / selected)
    saved_config, _ = checkpoint_metadata(path)
    model, normalized = load_agent(
        path, lambda: SeatedFeedbackEnv(environment, controller, config, case=cases[0]), device=config["device"])
    try:
        if args.split == "test" and model.num_timesteps == 0:
            raise ValueError("Do not consume final tests with an untrained policy")

        def policy_env(case):
            return SeatedFeedbackEnv(
                environment, controller, config, case=case, learned_force=True)

        def predict(observation):
            return model.predict(normalized.normalize_obs(observation), deterministic=True)[0]

        artifacts = [path / "policy.zip", path / "normalization.pkl"]
        manifest["policies"][str(path)] = {
            "directory": str(path), "seed": saved_config["seed"], "timesteps": model.num_timesteps,
            "artifact_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                                for f in artifacts}}
        manifest["policy_mode"] = "deterministic; observation normalization frozen; reward normalization disabled"
        evaluate_cases(policy_env, cases, output, manifest, policy=str(path), predict=predict)
    finally:
        normalized.close()


if __name__ == "__main__":
    main()

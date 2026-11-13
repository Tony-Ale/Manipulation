"""Paired, deterministic PPO versus zero-residual baseline on identical scenes."""

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np

from environment.cases import prepare_sampling, validate_sampling_domain
from environment.config import ROOT, load_yaml, write_json
from environment.visualization.session import ViewerClosed
from .splits import digest, prepare_validation_cases, prepare_test_cases, source_hashes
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


def rollout(make_env, case, predict=None, *, policy_outputs=True):
    """Keep pre-action planning failures in the denominator; never call a policy on them."""
    if predict is not None and not policy_outputs:
        raise ValueError('Policy evaluation requires policy observations')
    env, plan_available, phase = None, False, "reset"
    try:
        env = make_env(case)
        if hasattr(env, "policy_outputs"):
            env.policy_outputs = policy_outputs
        observation, info = env.reset(seed=int(case["seed"]))
        plan_available = bool(info["plan_available"])
        phase = "execution"
        while True:
            action = (np.zeros(env.action_space.shape, dtype=np.float32)
                      if predict is None or not plan_available else predict(observation))
            observation, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                return {**info, "plan_available": plan_available,
                        "terminated": bool(terminated), "truncated": bool(truncated)}
    except ViewerClosed:
        raise
    except (ValueError, RuntimeError, FloatingPointError) as error:
        plan_available = bool(getattr(env, "plan_available", plan_available))
        status = "invalid_numerics" if isinstance(error, FloatingPointError) else "planning_or_solver_error"
        return {"completed": False, "success": False, "plan_available": plan_available,
                "status": status, "error_phase": phase, "error": str(error)}
    finally:
        if env is not None:
            env.close()


def evaluate_cases(make_env, cases, policies, output, manifest, *, policy_environments=None):
    """Write each completed pair immediately, retaining every recorded case and failure."""
    if not cases:
        raise ValueError("Provide at least one case")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", {**manifest, "case_sha256": digest(cases)})
    # Short terminal labels; saved results retain the full policy identities.
    labels = {name: "PPO" if len(policies) == 1 else f"PPO {index}"
              for index, name in enumerate(policies, start=1)}
    for name, label in labels.items():
        print(f"{label} checkpoint: {name}", flush=True)
    rows = []
    for index, case in enumerate(cases, start=1):
        row = {"case": case, "baseline": rollout(make_env, case, policy_outputs=False), "policies": {}}
        for name, predict in policies.items():
            factory = (policy_environments or {}).get(name, make_env)
            row["policies"][name] = rollout(factory, case, predict)
        rows.append(row)
        record_episode(output, manifest.get("training_steps", ""), row)
        outcomes = [f"Baseline: {'SUCCESS' if row['baseline']['success'] else 'FAIL'}"]
        outcomes.extend(f"{labels[name]}: {'SUCCESS' if result['success'] else 'FAIL'}"
                        for name, result in row["policies"].items())
        print(f"Evaluation {index}/{len(cases)} | seed {case['seed']} | "
              + " | ".join(outcomes), flush=True)
    result = {"status": "complete", **summarize(rows), "cases": rows}
    record_summary(output, manifest.get("training_steps", ""), result)
    return result


def main():
    """Evaluate the configured test checkpoint; optionally select validation scenes."""
    from .config import load_config
    from .env import ResidualEnv
    from .training import load_agent, checkpoint_metadata

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", default="configs/environment.yaml")
    parser.add_argument("--controller", default="configs/controller.yaml")
    parser.add_argument("--config", default="configs/rl.yaml")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--policy", action="append",
                        help="Policy bundle directory; repeat to compare runs or checkpoints")
    parser.add_argument("--output")
    parser.add_argument("--baseline-only", action="store_true", help="Benchmark without loading a PPO checkpoint")
    args = parser.parse_args()
    environment, controller, config = load_yaml(args.environment), load_yaml(args.controller), load_config(args.config)
    environment = deepcopy(environment)
    environment["viewer"]["mode"] = "off"
    settings = config[args.split]
    prepare = prepare_test_cases if args.split == "test" else prepare_validation_cases
    environment = prepare_sampling(environment)
    validate_sampling_domain(environment)
    cases = prepare(environment, config)
    case_source = {"method": "sequential_seeds" if args.split == "test" else "private_rng",
                   "seed": settings["seed"], "count": settings["episodes"]}

    def make_env(case):
        return ResidualEnv(environment, controller, config, case=case, learned_force=False)

    policies, metadata, normalizers, factories = {}, {}, [], {}
    try:
        for name in ([] if args.baseline_only else args.policy or [config["test"]["policy"]]):
            path = (ROOT / name).resolve()
            key = str(path)
            if any(path == Path(existing) for existing in policies):
                raise ValueError(f"Policy bundle supplied more than once: {path}")
            saved_config, training = checkpoint_metadata(path)
            if training["status"] != "complete":
                raise ValueError(f"Policy bundle is incomplete: {path}")
            # Evaluate the explicitly selected current settings. The output records
            # them; historical checkpoint metadata is neither enforced nor rewritten.
            model, normalized = load_agent(path, lambda: make_env(cases[0]), device=config["device"])
            normalizers.append(normalized)
            if args.split == "test" and model.num_timesteps == 0:
                raise ValueError("Do not consume final tests with an untrained policy")
            normalized.training, normalized.norm_reward = False, False

            def predict(observation, model=model, normalized=normalized):
                return model.predict(normalized.normalize_obs(observation), deterministic=True)[0]

            policies[key] = predict
            factories[key] = lambda case, model=model: ResidualEnv(
                environment, controller, config, case=case,
                grasp_network=getattr(model, 'grasp_generator', None),
                learned_force=hasattr(model, 'grasp_generator'))
            if hasattr(model, 'grasp_generator'):
                teacher_key = key+' [analytical grasps]'
                policies[teacher_key] = predict
                factories[teacher_key] = lambda case: ResidualEnv(
                    environment, controller, config, case=case)
            metadata[key] = {"directory": str(path), "seed": saved_config["seed"],
                             "timesteps": model.num_timesteps,
                             "artifact_sha256": {file: hashlib.sha256((path / file).read_bytes()).hexdigest()
                                                 for file in ("policy.zip", "normalization.pkl")}}
        manifest = {"split": args.split, "case_source": case_source,
                    "environment": environment, "controller": controller, "rl": config,
                    "source_sha256": source_hashes(), "policies": metadata,
                    "policy_mode": "deterministic; observation normalization frozen; reward normalization disabled"}
        evaluate_cases(make_env, cases, policies, ROOT / (args.output or config["test"]["output"]), manifest,
                       policy_environments=factories)
    finally:
        for normalized in normalizers:
            normalized.close()


if __name__ == "__main__":
    main()

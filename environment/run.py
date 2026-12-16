"""Run a seeded scene with the selected controller and shared viewer."""

import argparse
from copy import deepcopy

from environment.cases import prepare_sampling, sample_case_geometry, validate_sampling_domain
from environment.config import ROOT, load_yaml, new_output, require_keys
from environment.visualization.config import VisualizationConfig
from environment.visualization.session import ViewerClosed
from rl.checkpoint import policy_checkpoint
from rl.config import load_config
from rl.seated_env import SeatedFeedbackEnv
from rl.evaluate import rollout
from rl.training import checkpoint_metadata, load_agent


def run(environment, controller, config):
    """Run baseline/PPO independently from one fixed case, without updating statistics."""
    settings = environment["run"]
    require_keys(settings, "seed controller checkpoint compare")
    if type(settings["seed"]) is not int or not 0 <= settings["seed"] < 2**32:
        raise ValueError("run.seed must be an integer in [0, 2^32 - 1]")
    if settings["controller"] not in ("baseline", "baseline_ppo"):
        raise ValueError("run.controller must be baseline or baseline_ppo")
    if type(settings["compare"]) is not bool:
        raise ValueError("run.compare must be boolean")
    viewer = VisualizationConfig(**environment["viewer"])
    environment = prepare_sampling(environment)
    validate_sampling_domain(environment)
    case, geometry = sample_case_geometry(environment, settings["seed"])
    modes = ("baseline", "baseline_ppo") if settings["compare"] else (settings["controller"],)
    normalized = None
    results = {}
    try:
        if "baseline_ppo" in modes:
            if not isinstance(settings["checkpoint"], str) or not settings["checkpoint"].strip():
                raise ValueError("run.checkpoint must name a policy directory")
            path = policy_checkpoint(ROOT / settings["checkpoint"])
            saved_config, _ = checkpoint_metadata(path)
            # Researchers may deliberately compare revised controllers/scene
            # settings with a frozen policy. Loading still checks model spaces.
            if config["episode"] != saved_config["episode"]:
                raise ValueError("Replay episode timing differs from the checkpoint")
            # This environment only supplies spaces to the loader; never reset it.
            headless = deepcopy(environment)
            headless["viewer"]["mode"] = "off"
            model, normalized = load_agent(path, lambda: SeatedFeedbackEnv(
                headless, controller, config, case=case), device=config["device"])
            print(f"PPO checkpoint: {path}", flush=True)

            def predict(observation):
                return model.predict(normalized.normalize_obs(observation), deterministic=True)[0]

        output = new_output(environment["output"]) if viewer.recording else None
        for mode in modes:
            print(f"Replay | seed {case['seed']} | {mode.upper()}", flush=True)
            destination = None if output is None else output / mode
            learned = mode == "baseline_ppo"
            result = rollout(lambda fixed_case: SeatedFeedbackEnv(
                environment, controller, config, case=fixed_case, case_geometry=geometry, output=destination,
                learned_force=learned),
                case, predict if learned else None, policy_outputs=learned)
            results[mode] = result
            print_result(mode, result)
        if output is not None:
            print(f"Recordings: {output}", flush=True)
        return results
    finally:
        if normalized is not None:
            normalized.close()


def print_result(mode, result):
    """Display recorded placement checks without creating another result artifact."""
    print(f"{mode.upper()}: {'SUCCESS' if result['success'] else 'FAIL'}", flush=True)
    for key in ("plan_available", "final_graph_match", "stable_seconds", "error"):
        if key in result:
            print(f"  {key}: {result[key]}", flush=True)
    for key, value in result.get("metrics", {}).items():
        print(f"  {key}: {value:.4g}" if isinstance(value, float) else f"  {key}: {value}", flush=True)


def main():
    """Read execution and viewer choices from the environment YAML, not test settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", default="configs/environment.yaml")
    parser.add_argument("--controller", default="configs/controller.yaml")
    parser.add_argument("--config", default="configs/rl.yaml")
    args = parser.parse_args()
    try:
        run(load_yaml(args.environment), load_yaml(args.controller), load_config(args.config))
    except (ViewerClosed, KeyboardInterrupt):
        print("Replay interrupted.", flush=True)


if __name__ == "__main__":
    main()

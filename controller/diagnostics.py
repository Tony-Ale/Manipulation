"""Full-resolution controller traces for regression diagnostics, not a second CLI."""


import numpy as np
from scipy.spatial.transform import Rotation

from environment.config import write_json
from environment.scene import Scene
from environment.visualization.config import VisualizationConfig
from environment.visualization.session import Visualizer, ViewerClosed
from .pipeline import Controller, generate_live_graph, graph_matches


def execute(scene, controller, viewer):
    """Observe -> controller command -> physics -> diagnostics; no task abort gates."""
    plan = controller.plan
    dt = scene.config["controller_timestep"]
    first, last = plan.demonstration.times[[0, -1]]
    end = plan.duration_seconds
    trace = {name: [] for name in ("time", "source_time", "object_pose", "hand_pose", "target_pose", "ctrl", "qpos", "grasp_drift")}
    stable, peak_force, penetration, collision_seconds = 0., 0., 0., 0.
    for step in range(int(np.ceil(end / dt))):
        viewer.before_step()
        command, target = controller.command(float(first + (step + 1) * dt))
        source_time = controller.source_time
        feedback = (lambda: controller.feedback(command)) if controller.feedback_required() else None
        scene.step(command, feedback=feedback)
        collision_seconds += scene.unwanted_contact_seconds
        metrics = scene.metrics()
        stable = stable + dt if metrics["placed"] else 0.
        relative = np.linalg.inv(scene.pose("carton")) @ scene.pose("grasp")
        anchor = plan.grasp["object_to_hand"]
        drift = [float(np.linalg.norm(relative[:3, 3] - anchor[:3, 3])),
                 float(Rotation.from_matrix(anchor[:3, :3].T @ relative[:3, :3]).magnitude())]
        row = (float(scene.data.time), float(source_time), scene.pose("carton"), scene.pose("grasp"),
               target, command, scene.data.qpos.copy(), drift)
        for key, value in zip(trace, row):
            trace[key].append(value)
        peak_force = max(peak_force, float(np.abs(scene.data.qfrc_actuator).max()))
        penetration = max(penetration, max((-contact.dist for contact in scene.data.contact), default=0.))
        viewer.update({"demo_s": round(float(source_time), 2), "placed": metrics["placed"]})
    observed = generate_live_graph(scene.observe())
    final_match = graph_matches(plan.demonstration.graphs[-1], observed)
    return {"completed": True, "success": bool(final_match and stable >= scene.config["evaluation"]["stable_seconds"] - np.finfo(float).eps * len(trace["time"])),
            "final_graph_match": final_match, "stable_seconds": stable, "metrics": scene.metrics(),
            "simulation_seconds": float(scene.data.time), "peak_actuator_force": peak_force,
            "maximum_contact_penetration": float(penetration), "final_grasp_drift": drift,
            "collision_seconds": collision_seconds,
            "warnings": [int(w.number) for w in scene.data.warning]}, trace


def run(environment_config, controller_config, output, case=None):
    """One complete trial; record failed planning without replacing or hiding cases."""
    scene = Scene(environment_config, case)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "configuration.json", {"environment": environment_config, "controller": controller_config,
                                               "case": case, "resolved_scene": scene.parameters})
    (output / "scene.xml").write_text(scene.xml, encoding="utf-8")
    viewer = Visualizer(scene.model, scene.data, VisualizationConfig(**environment_config["viewer"]), output)
    try:
        controller = Controller(scene, controller_config)
        write_json(output / "plan.json", {"demonstration_sha256": controller.plan.demonstration.source_hash,
                                         "warp": controller.plan.warp_report,
                                         "object_to_hand": controller.plan.grasp["object_to_hand"].tolist(),
                                         "grasp_candidates": controller.plan.grasp["diagnostics"],
                                         "reaching_joints": controller.plan.reaching.joints.tolist(),
                                         "reaching_progress": controller.plan.reaching.progress.tolist(),
                                         "acquisition_pose": controller.plan.acquisition_pose.tolist(),
                                         "approach_pose": controller.plan.approach_pose.tolist(),
                                         "metric_reconstruction_valid": False})
        result, trace = execute(scene, controller, viewer)
        np.savez_compressed(output / "trace.npz", **{key: np.asarray(value) for key, value in trace.items()})
    except ViewerClosed:
        result = {"completed": False, "success": False, "status": "interrupted_by_user"}
    except FloatingPointError as error:
        result = {"completed": False, "success": False, "status": "invalid_numerics", "error": str(error)}
    except (ValueError, RuntimeError) as error:
        result = {"completed": False, "success": False, "status": "planning_or_solver_error", "error": str(error)}
    finally:
        viewer.close()
    write_json(output / "result.json", result)
    return result



"""Read-only, 20 Hz contact metrics; no control, stepping, LP, or 6-D hull.

Koenig et al., arXiv:2109.11234v2, II-A separates force and moment hull
margins; II-B measures actual force distance from the friction boundary.
https://arxiv.org/html/2109.11234v2
This implementation adapts those ideas: unit-force native pyramidal rays,
moments divided by the object diagonal, and measured native friction slack.
The geometric mean below is our bounded experimental score, not their reward.

The optional SVD calculation bounds *changes* around measured contact forces
at fixed normal load. It is a conservative friction-reserve diagnostic, not
force closure or a controller-feasibility certificate. No actuator/joint limits,
finger inertia, contact compliance, or future contact migration are modeled.
Separate 3-D hulls do not prove simultaneous 6-D wrench feasibility.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.spatial import ConvexHull, QhullError


# Per finger: COM-relative centroid metres (3), inward normal (3), measured
# force newtons (3), normal load newtons (1), summed tangential-force magnitude
# newtons (1), valid patch (1). Vectors are in the supplied object frame.
# Missing fingers have twelve zeros. Policy features do not use mass, friction,
# or adaptive normalization. Reward metrics separately use native weight and
# friction; those privileged parameters must not leak into the policy features.
PATCH_DIM = 36
PATCH_FIELDS = ("centroid_metres", "normal", "force_newtons", "normal_load_newtons",
                "tangential_force_newtons", "valid")
LIMITATIONS = (
    "Measured accepted inner contacts only; separate hull margins are not simultaneous "
    "wrench closure. Fixed-normal friction reserve omits actuator/joint limits, "
    "finger inertia, compliance, contact migration, and dynamic recoverability."
)


def _bounded(value, scale):
    return value / (scale + np.abs(value))


def _hull_margin(points):
    """Origin-centered insphere radius, or zero outside/at a deficient hull."""
    points = np.asarray(points, dtype=float)
    if len(points) < 4 or np.linalg.matrix_rank(points - points[0], tol=1e-10) < 3:
        return 0.
    try:
        hull = ConvexHull(points)
    except QhullError:
        return 0.
    # Qhull normals have unit length. An origin outside any facet gives zero.
    return float(max(0., -np.max(hull.equations[:, 3])))


def _minimum_singular(matrix):
    if matrix.shape[1] < matrix.shape[0]:
        return 0.
    values = np.linalg.svd(matrix, compute_uv=False)
    return float(values[-1]) if len(values) == matrix.shape[0] else 0.


def _tangent_reserve(normal, tangential, friction, cone):
    """Return native utilization and a conservative 2-D tangent disk radius (N).

    For the pyramidal cone the nearest diamond edge gives the exact disk
    radius. For an elliptic cone, min(mu) times normalized radial slack is a
    conservative radius (exact for isotropic friction). Zero friction leaves
    no full two-dimensional disk. Only condim=3 contacts are supported.
    """
    if np.any(friction <= 0.):
        supported = np.abs(tangential[friction <= 0.]) <= 1e-12
        positive = friction > 0.
        used = np.abs(tangential[positive] / friction[positive])
        value = np.sum(used) if cone == "pyramidal" else np.linalg.norm(used)
        return (float(value / normal) if np.all(supported) else 1.), 0.
    scaled = tangential / friction
    used = np.sum(np.abs(scaled)) if cone == "pyramidal" else np.linalg.norm(scaled)
    slack = max(0., normal - used)
    radius = (slack / np.linalg.norm(1. / friction) if cone == "pyramidal"
              else np.min(friction) * slack)
    return float(used / normal), float(radius)


def _read_contact(row):
    """Validate one explicit inner contact without silently inventing forces."""
    if not row.get("inner_contact", True):
        return None
    finger = row.get("finger")
    if isinstance(finger, bool) or finger not in (0, 1, 2):
        return None
    point = np.asarray(row.get("point", row.get("position")), dtype=float)
    frame = np.asarray(row.get("frame", row.get("frame_into_object")), dtype=float)
    force = np.asarray(row.get("force_world"), dtype=float)
    friction = np.asarray(row.get("friction"), dtype=float)
    normal = float(row.get("normal_force", 0.))
    dimension = int(row.get("dimension", 3))
    if (point.shape != (3,) or frame.shape != (3, 3) or force.shape != (3,)
            or friction.ndim != 1 or len(friction) < 2 or dimension != 3
            or not np.isfinite(normal) or normal <= 0.
            or not all(np.all(np.isfinite(v)) for v in (point, frame, force, friction))
            or np.any(friction[:2] < 0.)
            or not np.allclose(frame @ frame.T, np.eye(3), atol=1e-7, rtol=0.)):
        return None
    # Signed frames can be improper rotations when the object is geom1. Their
    # rows still form an orthonormal force basis, exactly as contact_state does.
    local = frame @ force
    if not np.isclose(local[0], normal, atol=1e-8, rtol=1e-6):
        return None
    return dict(finger=int(finger), point=point.copy(), frame=frame.copy(),
                force_world=force.copy(), normal_force=normal, friction=friction[:2].copy(),
                tangential=local[1:].copy())


def _valid_contacts(contacts):
    valid = []
    for row in contacts:
        try:
            contact = _read_contact(row)
        except (ValueError, TypeError, KeyError):
            contact = None
        if contact is not None:
            valid.append(contact)
    return valid


def _patches(valid, centre, rotation):
    """Shared measured patch aggregation; optional reserve fields are metadata."""
    features = np.zeros((3, 12))
    patches = []
    for finger in range(3):
        rows = [row for row in valid if row["finger"] == finger]
        load = sum(row["normal_force"] for row in rows)
        if not rows:
            patches.append(dict(finger=finger, contact_count=0, normal_load_n=0.,
                centroid_world=np.zeros(3), normal_world=np.zeros(3), force_world=np.zeros(3),
                friction_reserve_n=0., friction_utilization=0.))
            continue
        weights = np.array([row["normal_force"] / load for row in rows])
        centroid = weights @ np.array([row["point"] for row in rows])
        normal = weights @ np.array([row["frame"][0] for row in rows])
        force = np.sum([row["force_world"] for row in rows], axis=0)
        reserve = float(weights @ [row.get("friction_reserve_n", 0.) for row in rows])
        utilization = float(weights @ [row.get("friction_utilization", 0.) for row in rows])
        tangent_load = float(sum(np.linalg.norm(row["tangential"]) for row in rows))
        features[finger] = np.r_[(centroid - centre) @ rotation,
            normal @ rotation, force @ rotation, load, tangent_load, 1.]
        patches.append(dict(finger=finger, contact_count=len(rows), normal_load_n=float(load),
            centroid_world=centroid, normal_world=normal, force_world=force,
            friction_reserve_n=reserve, friction_utilization=utilization))
    return features.ravel(), patches


def contact_patch_features(contacts: Sequence[Mapping], *, centre, object_rotation=None):
    """Return the existing 36 measured inputs without mechanical-score work.

    Native units and accepted-contact validation match contact_metrics. No
    force/length normalization, friction reserve, hull, or SVD is computed.
    """
    centre = np.asarray(centre, dtype=float)
    rotation = np.eye(3) if object_rotation is None else np.asarray(object_rotation, dtype=float)
    if (centre.shape != (3,) or not np.all(np.isfinite(centre))
            or rotation.shape != (3, 3) or not np.all(np.isfinite(rotation))
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0.)):
        raise ValueError("finite centre and orthonormal object rotation required")
    features, _ = _patches(_valid_contacts(contacts), centre, rotation)
    return features


def contact_metrics(contacts: Sequence[Mapping], *, centre, length_scale: float,
                    force_scale: float, cone: str = "pyramidal", object_rotation=None,
                    required_wrench=None, diagnostics=False):
    """Summarize accepted inner contacts with finite, dimensionally explicit values.

    Rows use contact_state's point/frame/friction/normal_force/finger fields,
    plus actual force_world. position/frame_into_object aliases accept saved
    diagnostic traces. Callers must supply inner-contact provenance; all-hand
    traces must not be silently presented as accepted-inner measurements.

    required_wrench, if supplied, is the required TOTAL hand wrench about centre
    in world coordinates [N, Nm]. Subtract measured hand wrench once. In flight
    actual forces already support gravity: never add gravity a second time.
    Local SVD diagnostics run only with diagnostics=True or required_wrench.
    All three fingers contribute softly to score via load/(load+weight/3);
    a missing finger makes the score zero, with no effect on execution.
    """
    if cone not in ("pyramidal", "elliptic"):
        raise ValueError("cone must be pyramidal or elliptic")
    centre = np.asarray(centre, dtype=float)
    rotation = np.eye(3) if object_rotation is None else np.asarray(object_rotation, dtype=float)
    if (centre.shape != (3,) or not np.all(np.isfinite(centre))
            or rotation.shape != (3, 3) or not np.all(np.isfinite(rotation))
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0.)
            or not np.isfinite(length_scale) or length_scale <= 0.
            or not np.isfinite(force_scale) or force_scale <= 0.):
        raise ValueError("finite centre, orthonormal rotation and positive length/force scales required")
    if required_wrench is not None:
        required_wrench = np.asarray(required_wrench, dtype=float)
        if required_wrench.shape != (6,) or not np.all(np.isfinite(required_wrench)):
            raise ValueError("required_wrench must contain six finite values [N, Nm]")

    valid = _valid_contacts(contacts)
    compute_diagnostics = bool(diagnostics or required_wrench is not None)
    forces, moments, reserve_columns = [], [], []
    hand_wrench = np.zeros(6)
    for contact in valid:
        normal, first, second = contact["frame"]
        mu1, mu2 = contact["friction"]
        rays = np.array([normal + mu1 * first, normal - mu1 * first,
                         normal + mu2 * second, normal - mu2 * second])
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        lever = contact["point"] - centre
        forces.extend(rays)
        moments.extend(np.cross(lever / length_scale, rays))
        utilization, reserve = _tangent_reserve(contact["normal_force"],
            contact["tangential"], contact["friction"], cone)
        contact.update(friction_utilization=utilization, friction_reserve_n=reserve)
        if compute_diagnostics:
            tangent_changes = reserve * contact["frame"][1:].T
            reserve_columns.append(np.vstack((tangent_changes,
                np.cross(lever / length_scale, tangent_changes.T).T)))
        hand_wrench += np.r_[contact["force_world"], np.cross(lever, contact["force_world"])]

    features, patches = _patches(valid, centre, rotation)

    force_geometry = _hull_margin(forces) if forces else 0.
    torque_geometry = _hull_margin(moments) if moments else 0.
    coverage = float(np.prod([_bounded(p["normal_load_n"], force_scale / 3.)
                              for p in patches]) ** (1. / 3.))
    weakest_reserve = min(p["friction_reserve_n"] for p in patches)
    reserve_score = float(_bounded(weakest_reserve, force_scale))
    # Unit-force rays bound epsilon_f by one. epsilon_tau/L is clipped only in
    # case the caller's physical length scale is smaller than its contact span.
    geometry = min(1., force_geometry) * min(1., torque_geometry)
    score = float(np.clip(coverage * (geometry * reserve_score) ** (1. / 3.), 0., 1.))

    result = dict(score=score, features=features, patches=patches,
        valid_contact_count=len(valid), rejected_contact_count=len(contacts) - len(valid),
        finger_coverage=coverage, force_geometry=force_geometry,
        torque_geometry=torque_geometry, friction_reserve_score=reserve_score,
        weakest_patch_friction_reserve_n=float(weakest_reserve),
        measured_hand_wrench=hand_wrench, length_scale_m=float(length_scale),
        force_scale_n=float(force_scale), limitations=LIMITATIONS)
    if compute_diagnostics:
        matrix = np.hstack(reserve_columns) if reserve_columns else np.zeros((6, 0))
        force_part, torque_part = matrix[:3], matrix[3:]
        if matrix.shape[1]:
            # Null the other wrench component, rather than treating force and
            # torque projections as independently achievable perturbations.
            pure_force = force_part - force_part @ np.linalg.pinv(torque_part) @ torque_part
            pure_torque = torque_part - torque_part @ np.linalg.pinv(force_part) @ force_part
            isotropic_reserve = _minimum_singular(matrix)
            force_reserve = _minimum_singular(pure_force)
            torque_reserve = length_scale * _minimum_singular(pure_torque)
        else:
            isotropic_reserve = force_reserve = torque_reserve = 0.
        result.update(local_pure_force_reserve_n=float(force_reserve),
            local_pure_torque_reserve_nm=float(torque_reserve),
            local_scaled_wrench_reserve_n=float(isotropic_reserve))
    if required_wrench is not None:
        residual = required_wrench - hand_wrench
        residual[3:] /= length_scale
        solution = np.linalg.pinv(matrix) @ residual if matrix.shape[1] else np.zeros(0)
        unmet = float(np.linalg.norm(residual - matrix @ solution))
        used = float(np.linalg.norm(solution))
        # A residual outside the span cannot be assigned a positive certificate.
        tolerance = 1e-9 * max(force_scale, float(np.linalg.norm(residual)))
        margin = isotropic_reserve * max(0., 1. - used) if unmet <= tolerance else 0.
        result.update(required_wrench=required_wrench.copy(),
            task_reserve_budget_used=used, task_unrepresented_residual_n=unmet,
            task_scaled_wrench_reserve_n=float(margin))
    return result


def _native_rows(scene):
    """One native contact-force read per relevant contact, with exact object sign."""
    import mujoco

    rows = []
    fingers = getattr(scene, "_contact_mechanics_fingers", None)
    if fingers is None:
        fingers = {}
        for geom, name in enumerate(scene.geom_names):
            for finger, prefix in enumerate(("thumb", "index", "middle")):
                if name.startswith("right_hand_" + prefix + "_"):
                    fingers[geom] = finger
                    break
        scene._contact_mechanics_fingers = fingers
    local = np.empty(6)
    for index, contact in enumerate(scene.data.contact):
        first, second = int(contact.geom1), int(contact.geom2)
        if contact.efc_address < 0:
            continue
        if first in scene.object_geoms and second in fingers:
            other, object_geom, sign = second, first, -1.
        elif second in scene.object_geoms and first in fingers:
            other, object_geom, sign = first, second, 1.
        else:
            continue
        mujoco.mj_contactForce(scene.model, scene.data, index, local)
        frame = sign * contact.frame.reshape(3, 3).copy()
        rows.append(dict(finger=fingers[other], geom=other, object_geom=object_geom,
            point=contact.pos.copy(), frame=frame, friction=contact.friction[:2].copy(),
            normal_force=max(0., float(local[0])), force_world=frame.T @ local[:3],
            dimension=int(contact.dim)))
    return rows


def _accepted_rows(scene, grasp, spatial):
    """Read solved forces once and reuse the existing native inner-pad classifier."""
    from controller.finger_pads import FingerPads

    rows = _native_rows(scene)
    pads = FingerPads(scene, grasp["opening"], grasp["closing"])
    accepted = pads.support_contacts(scene.data, rows, spatial)
    if any(row["dimension"] != 3 for row in accepted):
        raise ValueError("contact metric supports native condim=3 inner contacts only")
    return accepted, len(rows)


def measure_patch_features(scene, grasp, spatial):
    """Read one decision endpoint's native features without reward diagnostics."""
    accepted, _ = _accepted_rows(scene, grasp, spatial)
    body = scene.body_ids["carton"]
    return contact_patch_features(accepted, centre=scene.data.xipos[body],
        object_rotation=scene.data.xmat[body].reshape(3, 3))


def measure(scene, grasp, spatial, *, required_wrench=None, diagnostics=False):
    """Read a 20 Hz endpoint; classify native inner pads once, with no physics calls.

    The caller controls sampling frequency. Uses current solved contact forces,
    not another forward/step. Captures all relevant forces once and reuses the
    rows for native pad classification. Normal native pad metadata may be cached
    by FingerPads, as in the existing measurement path; dynamics are unchanged.
    """
    import mujoco

    accepted, raw_count = _accepted_rows(scene, grasp, spatial)
    body = scene.body_ids["carton"]
    weight = float(scene.model.body_mass[body] * np.linalg.norm(scene.model.opt.gravity))
    if weight <= 0.:
        raise ValueError("contact metric requires positive object weight as force scale")
    cone = ("pyramidal" if scene.model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
            else "elliptic")
    result = contact_metrics(accepted, centre=scene.data.xipos[body],
        length_scale=float(np.linalg.norm(scene.geometry.size)), force_scale=weight,
        cone=cone, object_rotation=scene.data.xmat[body].reshape(3, 3),
        required_wrench=required_wrench, diagnostics=diagnostics)
    result.update(contacts=accepted, raw_contact_count=raw_count,
                  inner_contact_provenance="FingerPads.support_contacts", cone=cone)
    return result

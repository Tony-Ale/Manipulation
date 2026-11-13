"""Shared grasp measurements for PPO observations and reward; no command filtering."""

import mujoco
import numpy as np

from controller.acquisition import contact_state, upward_capacity
from controller.finger_pads import FingerPads


def empty_grasp_feedback():
    """A failed plan has no selected grasp or contact-feedback features."""
    return {"features": np.zeros(33), "alignment": np.zeros(3),
            "contacts": np.zeros(3), "relative_velocity": np.zeros(6), "pad_approach": np.zeros(3),
            "inner_load": np.zeros(3), "load_support": 0., "geometry_error": np.zeros((3, 4)),
            "pads_valid": False}


def measure_grasp(scene, grasp, spatial, observation):
    """Measure three inner-face contacts and object motion relative to the hand.

    Reuse the baseline's native pad classifier. Alignment is force-weighted,
    normalized by total finger load: increasing squeeze alone earns no credit.
    Relative velocity removes the common motion of a rigidly carried object.
    """
    data, model = scene.data, scene.model
    obj, hand = observation['carton'], observation['grasp']
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jacp, jacr, scene.body_ids['carton'])
    velocity, omega = jacp @ data.qvel, jacr @ data.qvel
    mujoco.mj_jacSite(model, data, jacp, jacr, scene.grasp_site)
    hand_velocity, hand_omega = jacp @ data.qvel, jacr @ data.qvel
    relative = np.r_[
        (velocity-hand_velocity-np.cross(hand_omega, obj[:3, 3]-hand[:3, 3])) @ hand[:3, :3],
        (omega-hand_omega) @ hand[:3, :3]]
    contacts = contact_state(scene)
    pads = FingerPads(scene, grasp['opening'], grasp['closing'])
    inner = pads.support_contacts(data, contacts, spatial)
    aligned, touching, approach, inner_load, features = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), []
    scale = np.linalg.norm(scene.geometry.size)
    object_geoms = sorted(scene.object_geoms)
    segment = np.empty(6)
    geometry_error = []
    for finger in range(3):
        load = sum(c['normal_force'] for c in contacts if c['finger'] == finger)
        supported = [c for c in inner if c['finger'] == finger]
        inner_load[finger] = sum(c['normal_force'] for c in supported)
        touching[finger] = bool(supported)
        if load > 0.:
            aligned[finger] = sum(c['normal_force'] * np.clip(
                pads.world(data, finger, c['geom'])[1] @ c['frame'][0], 0., 1.)
                for c in supported) / load
        point, normal = pads.world(data, finger)
        # Continuous geometric guidance before a loaded contact exists. Use the
        # native collision surface, not the selected grasp's nominal contact.
        nearest = None
        for part, geom in enumerate(object_geoms):
            distance = mujoco.mj_geomDistance(model, data, pads.pads[finger]['geom'], geom, np.inf, segment)
            if nearest is None or distance < nearest[0]:
                nearest = distance, segment[3:].copy(), part
        distance, surface, part = nearest
        local = (surface-obj[:3, 3]) @ obj[:3, :3]
        inward = -obj[:3, :3] @ scene.geometry.normal_at(local, part,
            direction=-obj[:3, :3].T @ normal, tolerance=spatial)
        displacement = (surface-point) @ obj[:3, :3]
        cosine = float(normal @ inward)
        approach[finger] = .5*(1.+np.clip(cosine, -1., 1.))/(1.+np.linalg.norm(displacement)/scale)
        geometry_error.append(np.r_[displacement, cosine])
        # Explicit pad orientation remains visible before first contact. Object
        # slip uses the shared relative twist; native joint velocities are core state.
        features.extend(np.r_[(point-obj[:3, 3]) @ obj[:3, :3], normal @ obj[:3, :3],
                              load, touching[finger], aligned[finger]])
    gravity = model.opt.gravity
    weight = model.body_mass[scene.body_ids['carton']]*np.linalg.norm(gravity)
    support = (float(np.clip(upward_capacity(inner, -gravity/np.linalg.norm(gravity))/weight, 0., 1.))
               if weight > 0. else float(bool(inner)))
    return {'features': np.r_[features, relative], 'alignment': aligned,
            'contacts': touching, 'relative_velocity': relative, 'pad_approach': approach,
            'inner_load': inner_load, 'load_support': support,
            'geometry_error': np.asarray(geometry_error),
            'pads_valid': bool(np.all(touching))}

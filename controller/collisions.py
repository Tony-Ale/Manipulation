"""Native collision geometry shared by approach, carrying and withdrawal IK."""
import mink
import mujoco
import numpy as np
from .native import geom_distances


def _normalize3_rows(vectors):
    """Batch mju_normalize3's arithmetic and degenerate-vector convention."""
    x, y, z = vectors.T
    length = np.sqrt(x*x+y*y+z*z)
    small = length < mujoco.mjMINVAL
    vectors *= np.divide(1., length, out=np.zeros_like(length), where=~small)[:, None]
    vectors[small] = (1., 0., 0.)


class DisplacementCollisionLimit(mink.CollisionAvoidanceLimit):
    """Use delta-q units and the model's explicit body-pair exclusions.

    Installed Mink divides a displacement bound by dt; using a unit interval
    corrects that upstream bug without changing the simulation timestep.
    https://github.com/kevinzakka/mink/blob/main/CHANGELOG.md
    """

    def __init__(self, *args, resolution=1., recover_penetration=False, controlled_dofs=None, **kwargs):
        self.controlled_dofs = None if controlled_dofs is None else set(controlled_dofs)
        self.resolution = resolution
        self.recover_penetration = recover_penetration
        super().__init__(*args, **kwargs)
        self._pairs = np.asarray(self.geom_id_pairs, dtype=np.int64).reshape(-1, 2)
        self._bodies, self._body_indices = np.unique(
            self.model.geom_bodyid[self._pairs], return_inverse=True)
        self._body_indices = self._body_indices.reshape(-1, 2)
        self._body_jacp = np.empty((len(self._bodies), 3, self.model.nv))
        self._body_jacr = np.empty_like(self._body_jacp)
        # Reuse output views; each query still reads the current geometry.
        self._witnesses = np.empty((len(self._pairs), 6))
        self._witness_rows = tuple(self._witnesses)
        self._common_motion_mask = np.array([p in self.common_motion for p in self.geom_id_pairs], dtype=bool)

    def _construct_geom_id_pairs(self, geom_pairs):
        pairs = super()._construct_geom_id_pairs(geom_pairs)
        excluded = set(self.model.exclude_signature)
        def chain(geom):
            body, active = int(self.model.geom_bodyid[geom]), set()
            while body:
                start = self.model.body_jntadr[body]
                for joint in range(start, start+self.model.body_jntnum[body]):
                    low = self.model.jnt_dofadr[joint]
                    high = self.model.jnt_dofadr[joint+1] if joint+1 < self.model.njnt else self.model.nv
                    active.update(set(range(low, high)) & self.controlled_dofs)
                body = int(self.model.body_parentid[body])
            return active
        chains = ({geom: chain(geom) for geom in {g for pair in pairs for g in pair}}
                  if self.controlled_dofs is not None else None)
        # A common rigid motion cannot change the pair's distance. Frozen-finger
        # self-contact belongs to native dynamics/finger control, not arm-only IK.
        self.common_motion = {(a,b) for a,b in pairs if chains is not None and chains[a] == chains[b]}
        return [(a, b) for a, b in pairs if (
            min(self.model.geom_bodyid[a], self.model.geom_bodyid[b]) << 16
            | max(self.model.geom_bodyid[a], self.model.geom_bodyid[b])) not in excluded]


    def _distance_constraints(self, data):
        # Many geom pairs share the same rigid bodies. Compute each body's
        # Jacobian once, then shift it to each exact native distance witness.
        # This is the same point-Jacobian identity as mj_jac, without two
        # complete kinematic-chain traversals for every pair.
        distances = np.empty(len(self._pairs))
        witnesses = self._witnesses
        detection_distance = self.collision_detection_distance
        geom_distances(self.model, data, self._pairs, detection_distance, distances, witnesses,
                       witness_rows=self._witness_rows)
        normals = witnesses[:, 3:]-witnesses[:, :3]
        _normalize3_rows(normals)
        for i, body in enumerate(self._bodies):
            mujoco.mj_jacBody(self.model, data, self._body_jacp[i], self._body_jacr[i], body)
        left, right = self._body_indices.T
        body_left, body_right = self._bodies[left], self._bodies[right]
        lever_left = witnesses[:, :3]-data.xpos[body_left]
        lever_right = witnesses[:, 3:]-data.xpos[body_right]
        rows = np.einsum('ij,ijk->ik', normals, self._body_jacp[right]-self._body_jacp[left])
        rows += np.einsum('ij,ijk->ik', np.cross(lever_right, normals), self._body_jacr[right])
        rows -= np.einsum('ij,ijk->ik', np.cross(lever_left, normals), self._body_jacr[left])
        rows *= np.where(distances >= 0., -1., 1.)[:, None]
        bounds = self.gain*np.maximum(distances-self.minimum_distance_from_collisions, 0.)+self.bound_relaxation
        return mink.Constraint(G=rows, h=bounds), distances

    def compute_qp_inequalities(self, configuration, dt):
        if np.isfinite(self.collision_detection_distance):
            # Keep Mink's sentinel/broadphase handling for finite-distance users.
            constraint = super().compute_qp_inequalities(configuration, 1.)
            distances = None
        else:
            constraint, distances = self._distance_constraints(configuration.data)
        # Installed Mink clamps negative gaps to zero, merely preventing deeper
        # penetration. A zero-clearance constraint must also resolve an existing
        # native contact, otherwise startup recovery can remain stuck forever.
        indices = np.flatnonzero(constraint.h == self.bound_relaxation) if self.recover_penetration else ()
        for index in indices:
            a, b = self.geom_id_pairs[index]
            distance = (distances[index] if distances is not None else
                mujoco.mj_geomDistance(self.model, configuration.data, a, b, np.inf, self._fromto))
            if distance < self.minimum_distance_from_collisions:
                constraint.h[index] = self.gain*(distance-self.minimum_distance_from_collisions)+self.bound_relaxation
        # Conditioning only: the feasible geometry is unchanged. Expressing
        # gaps at the configured pose resolution avoids metre-scale solver
        # tolerances swallowing the last few micrometres of collision recovery.
        # Preserve identical feasible QPs. Only an already violated, structurally
        # uncontrollable pair is omitted; native dynamics still resolves contact.
        keep = ~self._common_motion_mask | (constraint.h >= self.bound_relaxation)
        G,h = (constraint.G, constraint.h) if keep.all() else (constraint.G[keep],constraint.h[keep])
        return mink.Constraint(G=G/self.resolution, h=h/self.resolution)


def robot_collision_groups(model):
    """Active native robot geoms, with the commanded arm as the moving group."""
    from environment.model import ARM_NAMES
    roots = model.body('pelvis').id, model.joint(ARM_NAMES[0]).bodyid[0]
    groups = []
    for root in roots:
        bodies = {root}
        for body in range(root+1, model.nbody):
            if model.body_parentid[body] in bodies:
                bodies.add(body)
        groups.append([g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies
                       and (model.geom_contype[g] or model.geom_conaffinity[g])])
    robot, moving = groups
    return [(moving, robot)]


def collision_limit(model, pairs, *, resolution=1., recover_penetration=False, controlled_dofs=None):
    """Zero penetration; no added clearance or changed native contact parameters."""
    return DisplacementCollisionLimit(model, pairs, gain=1.,
        minimum_distance_from_collisions=0., collision_detection_distance=np.inf,
        resolution=resolution, recover_penetration=recover_penetration, controlled_dofs=controlled_dofs)


def penetrations(model, data, pairs):
    """Use the same signed-distance oracle for IK and endpoint validation.

    Native contact manifolds and mj_geomDistance can disagree at floating-point
    contact boundaries. No clearance or penetration allowance is introduced.
    """
    candidates = {tuple(sorted((int(c.geom1), int(c.geom2)))) for c in data.contact if c.dist < 0.}
    segment = np.empty(6)
    return [(a, b, distance) for a,b in candidates if (a,b) in pairs
            if (distance := mujoco.mj_geomDistance(model, data, a, b, np.inf, segment)) < 0.]

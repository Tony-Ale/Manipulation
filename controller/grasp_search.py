"""Select a balanced, supported pinch and its first feasible approach."""

from dataclasses import dataclass

import numpy as np

from .finger_pads import touch_posture
from .grasp import GraspFits, MAX_APPROACHES, clear_closure
from .grasp_refinement import PinchRefinement
from .grasp_support import COMPARABLE, MIN_SUPPORT, PAD_ANGLE, Contacts, PadSupport


def grasp_key(grasp):
    """Compare the exact posture and closure, even when rediscovered by a different fit."""
    quality = grasp['contact_quality']
    touch = touch_posture(quality, grasp['opening'], grasp['closing'])
    values = (
        grasp['pose'],
        grasp['pregrasp'],
        grasp['joints'],
        grasp['opening'],
        grasp['closing'],
        touch,
        quality.get('touch_waypoint', touch),
        grasp['withdrawal_delay_fraction'],
    )
    return tuple(np.asarray(v, dtype='<f8').tobytes() for v in values)


@dataclass(eq=False)
class Candidate:
    grasp: dict
    contacts: Contacts
    gap: float
    rank: tuple

    def similar(self, other, tolerance):
        """Compare the locations and orientations of the supported pads."""
        a, b = self.contacts, other.contacts
        if a.fingers != b.fingers:
            return False
        fingers = list(a.fingers)
        distance = np.linalg.norm(a.points[fingers] - b.points[fingers], axis=1)
        alignment = np.sum(a.normals[fingers] * b.normals[fingers], axis=1)
        return distance.max() <= 4 * tolerance and alignment.min() >= np.cos(PAD_ANGLE)


class SupportedSearch:
    """Find a supported pinch and keep its matching, collision-checked arm path."""

    def __init__(self, scene, config):
        self.tolerance = config['ik']['position_tolerance']
        self.heading = 1.0 + 2.0 * np.cos(4.0 * config['ik']['orientation_tolerance'])
        self.object_from_world = np.linalg.inv(scene.pose('object'))
        self.support = PadSupport(scene, self.tolerance)
        self.refinement = PinchRefinement(scene, config, self.support)
        self.fits = GraspFits(scene, config, self.refinement)
        self.wrist = scene.pose('grasp')[:3, :3].copy()
        self.pool = {}
        self.checked = []

    def collect(self, grasp):
        if not clear_closure(grasp['contact_quality']):
            return None
        key = grasp_key(grasp)
        if key not in self.pool:
            contacts = self.support.inspect(grasp)
            if not contacts.pairs:
                return None
            grip = dict(grasp, object_to_hand=self.object_from_world @ grasp['pose'])
            self.pool[key] = self.candidate(grip, contacts)
        return self.pool[key]

    def candidate(self, grasp, contacts):
        """Measure horizontal distance from the centre of mass to the thumb-to-finger segment."""
        fingers = list(contacts.fingers)
        thumb, *others = contacts.points[fingers]
        xy = self.support.rotation[:2]
        axis = xy @ (np.mean(others, axis=0) - thumb)
        delta = xy @ (self.support.centre - thumb)
        fraction = np.clip(delta @ axis / max(axis @ axis, 1.e-15), 0., 1.)
        gap = np.linalg.norm(delta - fraction * axis)

        # Choose a representative for each patch before comparing balance across patches.
        area = self.support.coverage(grasp, contacts)[fingers]
        opposition = np.mean(list(contacts.pairs.values()))
        turn = np.sum(self.wrist * grasp['pose'][:3, :3])
        rank = (
            round((1. - area.sum() / 3.) / COMPARABLE),
            round(gap / self.tolerance),
            round((1. - opposition) / COMPARABLE),
            np.arccos(np.clip((turn - 1.) / 2., -1., 1.)),
        )
        return Candidate(grasp, contacts, gap, rank)

    def duplicate(self, candidate):
        """Skip a failed wrist path while allowing another reach to the same patch."""
        return any(
            all(
                np.linalg.norm(candidate.grasp[k][:3, 3] - prior.grasp[k][:3, 3]) <= 4 * self.tolerance
                and np.trace(candidate.grasp[k][:3, :3].T @ prior.grasp[k][:3, :3]) >= self.heading
                for k in ('pose', 'pregrasp')
            )
            for prior in self.checked
        )

    def fit(self, *, extra=False):
        start = len(self.fits.aligned)
        batch = self.fits.batch(extra=extra)
        aligned = set()
        for grasp in self.fits.aligned[start:]:
            aligned.add(id(grasp))
            self.collect(grasp)
        if self.fits.repaired is not None:
            self.collect(self.fits.repaired)
            self.fits.repaired = None
        # Ranked fits are already aligned. Only approximate fits can be new here.
        for grasp in batch:
            if id(grasp) not in aligned:
                self.collect(grasp)
        return bool(batch or aligned)

    def proposals(self):
        """Use alternate reaches to a tried contact patch only after distinct options."""
        for _ in range(MAX_APPROACHES):
            more = self.fit()
            if not self.fits.uniform and self.fits.examined < self.fits.limit:
                options = (c for c in self.pool.values() if c not in self.checked)
                top = min(options, key=lambda c: c.rank, default=None)
                if top and len(top.contacts.fingers) == 2 and top.gap > self.tolerance:
                    self.fit(extra=True)
            repeat = []
            for candidate in sorted(self.pool.values(), key=lambda c: c.rank):
                if candidate in self.checked:
                    continue
                if any(candidate.similar(prior, self.tolerance) for prior in self.checked):
                    repeat.append(candidate)
                else:
                    yield candidate
            for candidate in repeat:
                if not self.duplicate(candidate):
                    yield candidate
            if not more:
                break
        yield from self.reseat()
        for grasp in self.refinement.external_pinches():
            candidate = self.collect(grasp)
            if candidate is not None and candidate not in self.checked and not self.duplicate(candidate):
                yield candidate

    def reseat(self):
        """Move poorly supported pads away from an edge using the existing arm fit."""
        options = []
        for grasp in self.fits.aligned:
            if not clear_closure(grasp['contact_quality']):
                continue
            contacts = self.support.contacts(grasp)
            if not contacts.pairs:
                continue
            fractions = self.support.coverage(grasp, contacts)
            for finger in contacts.pairs:
                weaker = min(fractions[0], fractions[finger])
                if weaker < MIN_SUPPORT:
                    options.append((weaker, grasp, contacts, finger))
        seen = set()
        for _, grasp, contacts, finger in sorted(options, key=lambda option: -option[0]):
            key = (finger, tuple(np.round(grasp['joints'][self.support.scene.arm_q], 2)))
            if key in seen:
                continue
            seen.add(key)
            _, outlines = self.support.measure(grasp, contacts, drawings=True)
            shifted = self.refinement.seat_on_faces(grasp, contacts, outlines, finger)
            if shifted is not None:
                candidate = self.collect(shifted)
                if candidate is not None and not self.duplicate(candidate):
                    yield candidate
            if len(seen) >= MAX_APPROACHES:
                return

    def shortlist(self):
        """Rank distinct grips by balance. Keep the remaining fits in reserve if paths fail."""
        pending = self.proposals()
        first = next(pending, None)
        if first is None:
            return
        choices = [first]
        for candidate in sorted(self.pool.values(), key=lambda c: c.rank):
            if any(candidate.similar(prior, self.tolerance) for prior in choices):
                continue
            choices.append(candidate)
            if len(choices) == MAX_APPROACHES:
                break
        yield from sorted(choices, key=lambda c: c.gap)
        yield from (c for c in pending if c not in self.checked)

    def select(self, approach):
        for candidate in self.shortlist():
            self.checked.append(candidate)
            try:
                solution = approach(candidate.grasp)
            except (ValueError, RuntimeError):
                solution = None
            if solution is not None:
                return candidate.grasp, solution
            if len(self.checked) >= MAX_APPROACHES:
                break
        raise ValueError('No supported approach within the four-candidate limit')

"""Optional native loops for the installed MuJoCo geometry calculations."""
import ctypes
from pathlib import Path
import sys

import mujoco


def _load():
    suffix = '.dll' if sys.platform == 'win32' else '.so'
    wrapper = Path(__file__).with_name('_distance_batch'+suffix)
    if not wrapper.exists():
        return None, None, None, ()
    package = Path(mujoco.__file__).parent
    libraries = [*package.glob('mujoco.dll'), *package.glob('libmujoco.so*'),
                 *package.glob('libmujoco*.dylib')]
    try:
        engine = ctypes.CDLL(str(libraries[0]))
        library = ctypes.CDLL(str(wrapper))
        if (library.header_version() != mujoco.mj_version()
                or engine.mj_version() != mujoco.mj_version()):
            return None, None, None, ()
        batch = library.geom_distances
        contacts = library.contact_derivatives
    except (OSError, IndexError):
        return None, None, None, ()
    batch.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_longlong, ctypes.c_double,
                                          ctypes.c_void_p, ctypes.c_void_p]
    batch.restype = ctypes.c_longlong
    contacts.argtypes = ([ctypes.c_void_p]*6 + [ctypes.c_longlong] +
        [ctypes.c_void_p]*3 + [ctypes.c_longlong, ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p])
    contacts.restype = None
    updates = tuple(ctypes.cast(getattr(engine, name), ctypes.c_void_p)
                    for name in ('mj_kinematics', 'mj_comPos', 'mj_collision'))
    return batch, ctypes.cast(engine.mj_geomDistance, ctypes.c_void_p), contacts, updates


_batch, _query, _contact_batch, _updates = _load()
_distance_query = mujoco.mj_geomDistance


def geom_distances(model, data, pairs, cutoff, distances, witnesses, *, witness_rows=None):
    """Fill contiguous int64 pairs/float64 outputs; return the first minimum."""
    # Respect diagnostic wrappers around MuJoCo's Python distance function.
    if _batch is not None and mujoco.mj_geomDistance is _distance_query:
        return _batch(_query, model._address, data._address, pairs.ctypes.data,
                      len(pairs), cutoff, distances.ctypes.data, witnesses.ctypes.data)
    nearest = -1
    rows = witnesses if witness_rows is None else witness_rows
    for i, (a, b) in enumerate(pairs):
        distances[i] = mujoco.mj_geomDistance(model, data, int(a), int(b), cutoff, rows[i])
        if nearest < 0 or distances[i] < distances[nearest]:
            nearest = i
    return nearest


def contact_derivatives(model, data, indices, joints, steps, moving, baseline, spatial, result):
    """Fill the existing contact finite differences and restore the scratch state."""
    if _contact_batch is None or model.nflex:
        return False
    _contact_batch(*_updates, model._address, data._address, indices.ctypes.data, len(joints),
        joints.ctypes.data, steps.ctypes.data, moving.ctypes.data, len(baseline),
        baseline.ctypes.data, spatial, result.ctypes.data)
    return True

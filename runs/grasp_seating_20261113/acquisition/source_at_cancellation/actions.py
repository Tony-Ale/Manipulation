"""Expose the existing curl corrections during approach as well as touch."""
import numpy as np

from outputs.grasp_approach_fixed_20261113.proposal import (
    CURL_JOINTS, edit_proposals as ORIGINAL_EDIT_PROPOSALS, split_action)


def edit_opening_proposals(values, action, size, lower, upper):
    result, order = ORIGINAL_EDIT_PROPOSALS(values, action, size, lower, upper)
    mode, delta = split_action(action)
    if np.any(delta[12 + CURL_JOINTS]):
        opening = np.clip(np.asarray(values)[mode, 16:23], lower, upper)
        offset = delta[12:] * (upper - lower)
        result[0, 16 + CURL_JOINTS] = np.clip(
            (opening + offset)[CURL_JOINTS], lower[CURL_JOINTS], upper[CURL_JOINTS])
    return result, order


edit_proposals = edit_opening_proposals

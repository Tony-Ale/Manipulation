"""Keep the agreed grasp goals active even after an unverified timed handoff."""


def grasp_objective(terms, settings, *, hold_required, time_fraction, acquired=True):
    fraction = float(hold_required) * time_fraction
    weight = settings['contact_loss_weight'] * fraction
    # grasp=(pose+contacts+security)/3. This split charges
    # 1-(pose+contacts*retention+security)/3, within the existing loss budget.
    # Timed handoff selects action units, not whether a good grasp was achieved.
    return dict(secure_grasp=settings['secure_grasp_weight'] * fraction * terms['grasp_security'],
                contact_loss=-weight * (1.-terms['grasp']),
                slip=-weight * terms['finger_fraction'] * (1.-terms['grasp_retention']) / 3.)

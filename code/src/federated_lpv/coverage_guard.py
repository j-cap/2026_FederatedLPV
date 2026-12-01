"""Forecast routing using operating-speed support only.

This establishes eligibility of a group, not prediction accuracy or safety.
It accepts no family labels, fitted parameters, residuals or prediction errors.
"""
from __future__ import annotations

import math


def prediction_source(query_speed, group_training_speeds, atol=1e-10):
    """Use a group's model inside its observed speed interval, else SharedPrior.

    A singleton speed supports that speed only. Multiple speeds support their
    closed interval, including interpolation. The tolerance is for roundoff.
    """
    query = float(query_speed)
    speeds = tuple(float(v) for v in group_training_speeds)
    tolerance = float(atol)
    if not math.isfinite(query) or query <= 0:
        raise ValueError('Forecast speed must be positive and finite')
    if not speeds or not all(math.isfinite(v) and v > 0 for v in speeds):
        raise ValueError('Group training speeds must be nonempty, positive and finite')
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Speed tolerance must be finite and nonnegative')
    low, high = min(speeds), max(speeds)
    covered = low - tolerance <= query <= high + tolerance
    return dict(source_method='LearnedGroups' if covered else 'SharedPrior',
                reason='inside_group_support' if covered else 'outside_group_support',
                support_min_mps=low, support_max_mps=high,
                group_members=len(speeds), group_distinct_speeds=len(set(speeds)))

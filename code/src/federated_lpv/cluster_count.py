"""Training-only, conservative endpoint-chord elbow for at-most-K priors.

This is a frozen development candidate, not an already validated selector.
The small-cluster/noisy-estimate problem is assessed after independent selection.
"""

from __future__ import annotations
import numpy as np


def elbow(curve, minimum_relative_gain=0.005, minimum_chord_gap=0.10):
    """Select an at-most-K cap; preserve raw objectives and numerical reversals.

    A smaller-K solution remains feasible with unused additional centers. The
    running minimum therefore uses an existing feasible solution, never a made-up
    monotone objective. Return its actual originating K and model key explicitly.
    """
    if sorted(curve) != list(range(1, 7)):
        return dict(status="unavailable_incomplete_curve", selected_k=None)
    if any(not np.isfinite(curve[k]["objective"]) for k in curve):
        raise ValueError("Finite converged training objectives required")
    raw = np.array([curve[k]["objective"] for k in range(1, 7)], float)
    owner = []
    for cap in range(1, 7):
        owner.append(min(range(1, cap + 1), key=lambda k: (curve[k]["objective"], k)))
    envelope = np.array([curve[k]["objective"] for k in owner])
    reduction = float((envelope[0] - envelope[-1]) / max(1.0, abs(envelope[0])))
    span = envelope[0] - envelope[-1]
    gaps = np.zeros(6) if span <= 0 else 1 - np.linspace(0, 1, 6) - (envelope - envelope[-1]) / span
    cap = int(np.argmax(gaps)) + 1
    if reduction < minimum_relative_gain:
        cap, reason = 1, "insufficient_total_training_reduction"
    elif float(gaps.max()) < minimum_chord_gap:
        cap, reason = 1, "no_distinct_elbow"
    else:
        reason = "maximum_normalized_distance_from_endpoint_chord"
    k = owner[cap - 1]
    return dict(
        status="selected",
        selected_cap=cap,
        selected_k=k,
        model_key=curve[k]["key"],
        active_groups=curve[k]["active_groups"],
        reason=reason,
        relative_total_training_reduction=reduction,
        maximum_chord_gap=float(gaps.max()),
        raw_objectives=raw.tolist(),
        feasible_envelope=envelope.tolist(),
        envelope_model_k=owner,
        chord_gaps=gaps.tolist(),
        numerical_reversals=[
            i + 2 for i, diff in enumerate(np.diff(raw)) if diff > 1e-6 * max(1.0, abs(raw[i]))
        ],
    )


def select_candidates(candidates, restart_seeds, policy):
    """No labels, test metrics, validation forecasts or generating parameters."""

    def curve(omit=None):
        result = {}
        for k in range(1, 7):
            valid = [
                c
                for c in candidates
                if c["k"] == k and c["status"] == "converged" and (k == 1 or c["restart"] != omit)
            ]
            if valid:
                result[k] = min(valid, key=lambda x: (x["objective"], x["key"]))
        return result

    best = curve()
    selection = elbow(best, **policy)
    sensitivity = []
    for omitted in restart_seeds:
        result = elbow(curve(omitted), **policy)
        sensitivity.append(
            dict(
                omitted_restart=omitted,
                status=result["status"],
                selected_k=result.get("selected_k"),
            )
        )
    available = [r["selected_k"] for r in sensitivity if r["status"] == "selected"]
    return dict(
        best_by_k={str(k): v for k, v in best.items()},
        selection=selection,
        leave_one_restart_out=sensitivity,
        restart_sensitivity_complete=len(available) == len(restart_seeds),
        restart_choices_agree=len(available) == len(restart_seeds) and len(set(available)) == 1,
        sensitivity_is_data_resampling=False,
    )

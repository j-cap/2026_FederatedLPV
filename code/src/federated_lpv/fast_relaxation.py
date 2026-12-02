"""Compiled RK4 for the frozen six-parameter relaxation model.

Same integration step and complex-step derivative as tire_relaxation_pilot;
no fast-math, approximate model, numerical finite differences or GPU dependency.
Numba is optional for importing analysis; execution requires the pinned extra.
"""

from __future__ import annotations

import numpy as np
from . import federated_relaxation as reference

try:
    from numba import njit
except ImportError:

    def njit(*args, **kwargs):
        return lambda f: f


def require_compiler():
    try:
        import numba
        import llvmlite
    except ImportError as exc:
        raise RuntimeError(
            "Install the accelerator: python -m pip install -r code/requirements-k-selection.txt"
        ) from exc
    if (numba.__version__, llvmlite.__version__) != ("0.63.1", "0.46.0"):
        raise RuntimeError("Use the pinned code/requirements-k-selection.txt versions")


@njit(cache=True, nogil=True, fastmath=False)
def _rhs(b, r, qf, qr, u, v, p, lf, lr):
    p1, p2, p3, mu, sf, sr = p
    capf = mu * 9.81 * lr / (lf + lr)
    capr = mu * 9.81 * lf / (lf + lr)
    targetf = capf * np.tanh(p1 * (u - b - lf * r / v) / capf)
    targetr = capr * np.tanh(p2 * (-b + lr * r / v) / capr)
    return (
        (qf + qr) / v - r,
        p3 * (lf * qf - lr * qr),
        v / sf * (targetf - qf),
        v / sr * (targetr - qr),
    )


@njit(cache=True, nogil=True, fastmath=False)
def _integrate(parameters, inputs, speeds, geometry, dt, max_step):
    sub = int(np.ceil(dt / max_step))
    h = dt / sub
    nc, nr, nt = len(parameters), len(inputs), inputs.shape[1]
    out = np.zeros((nc, nr, nt + 1, 4), dtype=parameters.dtype)
    lf, lr = geometry
    for ci in range(nc):
        p = parameters[ci]
        for ri in range(nr):
            zero = p[0] * 0
            b, r, qf, qr = zero, zero, zero, zero
            v = speeds[ri]
            for k in range(nt):
                u = inputs[ri, k]
                for _ in range(sub):
                    a = _rhs(b, r, qf, qr, u, v, p, lf, lr)
                    c = _rhs(
                        b + h * a[0] / 2,
                        r + h * a[1] / 2,
                        qf + h * a[2] / 2,
                        qr + h * a[3] / 2,
                        u,
                        v,
                        p,
                        lf,
                        lr,
                    )
                    d = _rhs(
                        b + h * c[0] / 2,
                        r + h * c[1] / 2,
                        qf + h * c[2] / 2,
                        qr + h * c[3] / 2,
                        u,
                        v,
                        p,
                        lf,
                        lr,
                    )
                    e = _rhs(
                        b + h * d[0], r + h * d[1], qf + h * d[2], qr + h * d[3], u, v, p, lf, lr
                    )
                    b = b + h * (a[0] + 2 * c[0] + 2 * d[0] + e[0]) / 6
                    r = r + h * (a[1] + 2 * c[1] + 2 * d[1] + e[1]) / 6
                    qf = qf + h * (a[2] + 2 * c[2] + 2 * d[2] + e[2]) / 6
                    qr = qr + h * (a[3] + 2 * c[3] + 2 * d[3] + e[3]) / 6
                out[ci, ri, k + 1, 0] = b
                out[ci, ri, k + 1, 1] = r
                out[ci, ri, k + 1, 2] = qf
                out[ci, ri, k + 1, 3] = qr
    return out


def predict(parameters, inputs, speeds, geometry, dt, max_step):
    p = np.ascontiguousarray(np.atleast_2d(parameters))
    u = np.ascontiguousarray(np.atleast_2d(inputs), dtype=float)
    v = np.ascontiguousarray(speeds, dtype=float)
    geom = np.ascontiguousarray(geometry, dtype=float)
    if p.dtype.kind not in "fc":
        p = p.astype(float)
    if p.shape[1] != 6 or u.shape[0] != len(v) or geom.shape != (2,):
        raise ValueError(
            "Six parameters, two geometry lengths, and one input row per speed required"
        )
    if not all(np.isfinite(a).all() for a in [p, u, v, geom]):
        raise ValueError("Finite model inputs required")
    if min(dt, max_step, float(np.min(v)), float(np.min(geom)), float(np.min(p.real))) <= 0:
        raise ValueError("Positive physical parameters and integration settings required")
    if dt / int(np.ceil(dt / max_step)) > np.min(p.real[:, 4:]) / np.max(v) / 2:
        raise ValueError("Integration step exceeds half the shortest relaxation time")
    result = _integrate(p, u, v, geom, dt, max_step)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite accelerated response")
    return result


def yaw_jacobian(log_parameters, inputs, speeds, geometry, settings):
    p = np.exp(np.asarray(log_parameters, float))
    trials = np.tile(p, (7, 1)).astype(complex)
    for j in range(6):
        trials[j + 1, j] *= np.exp(1j * 1e-25)
    x = predict(
        trials, inputs, speeds, geometry, settings["sample_time"], settings["integration_max_step"]
    )
    return x[0, :, :, 1].real, (x[1:, :, :, 1].imag / 1e-25).reshape(6, -1).T


class FastClient(reference.Client):
    """Reuse the original bounded nonlinear solver and penalty implementation."""

    def residual(self, q, jacobian=False):
        q = np.asarray(q, float)
        if "q" not in self.cache or not np.array_equal(q, self.cache["q"]):
            y, j = yaw_jacobian(q, self.u, self.speeds, self.geometry, self.settings)
            self.cache = dict(q=q.copy(), r=(y - self.y).ravel() / self.sd, j=j / self.sd)
            self.jacobian_calls += 1
        return (self.cache["r"], self.cache["j"]) if jacobian else self.cache["r"]


def warmup():
    require_compiler()
    p = np.array([60.0, 55.0, 0.7, 0.9, 0.4, 0.7])
    u = np.zeros((1, 2))
    v = np.array([21.0])
    g = np.array([1.2, 1.4])
    predict(p, u, v, g, 0.01, 0.001)
    predict(p.astype(complex), u, v, g, 0.01, 0.001)

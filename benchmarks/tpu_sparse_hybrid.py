"""Sparse AC residuals on a JAX device with reusable host LU factors."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def device_admittance(net, device):
    matrix = net.y.tocoo()
    return tuple(jax.device_put(a, device) for a in (
        matrix.row.astype(np.int32), matrix.col.astype(np.int32),
        matrix.data.real.astype(np.float32), matrix.data.imag.astype(np.float32),
    ))


@partial(jax.jit, static_argnames=("active",))
def rhs(y, index, anchor, angle, magnitude, target, *, active):
    row, col, conductance, susceptance = y
    vm0, vr0, vi0, ir0, ii0 = anchor
    vm = vm0 + magnitude
    radial = (magnitude - 2 * vm * jnp.sin(angle / 2) ** 2) / vm0
    tangent = vm * jnp.sin(angle) / vm0
    dvr = vr0 * radial - vi0 * tangent
    dvi = vi0 * radial + vr0 * tangent
    g, b = conductance[:, None], susceptance[:, None]
    dir_ = jnp.zeros_like(dvr).at[row].add(g * dvr[col] - b * dvi[col])
    dii = jnp.zeros_like(dvi).at[row].add(b * dvr[col] + g * dvi[col])
    vr, vi = vr0 + dvr, vi0 + dvi
    if active:
        delta = dvr * ir0 + dvi * ii0 + vr * dir_ + vi * dii
    else:
        delta = dvi * ir0 - dvr * ii0 + vi * dir_ - vr * dii
    return (target - delta[index]) / vm[index]


@jax.jit
def update(state, index, correction):
    return state.at[index].add(correction)


def solve(net, y, indices, p, q, active_solve, reactive_solve, device):
    va = np.broadcast_to(net.va[:, None], p.shape).copy()
    vm = np.broadcast_to(net.vm[:, None], p.shape).copy()
    def to_device(array):
        return jax.device_put(np.asarray(array, dtype=np.float32), device)

    pidx, qidx = net.pvpq, net.pq
    steps = 0
    for stage_steps in (32, 16, 16):
        # Form the anchor in FP64 and evaluate only the power change on the device.
        v0 = vm * np.exp(1j * va)
        i0 = net.y @ v0
        s0 = v0 * i0.conj()
        p_error, q_error = p[pidx] - s0.real[pidx], q[qidx] - s0.imag[qidx]
        if max(np.abs(p_error).max(), np.abs(q_error).max(initial=0.)) < 1e-9:
            return v0.T, steps
        anchor = tuple(map(to_device, (vm, v0.real, v0.imag, i0.real, i0.imag)))
        p_target, q_target = to_device(p_error), to_device(q_error)
        angle = to_device(np.zeros_like(va))
        magnitude = jnp.zeros_like(angle)
        for _ in range(stage_steps):
            dp = rhs(y, indices[0], anchor, angle, magnitude, p_target, active=True)
            angle = update(angle, indices[0], to_device(active_solve(np.asarray(dp, np.float64))))
            dq = rhs(y, indices[1], anchor, angle, magnitude, q_target, active=False)
            magnitude = update(magnitude, indices[1], to_device(reactive_solve(np.asarray(dq, np.float64))))
        va += np.asarray(angle, np.float64)
        vm += np.asarray(magnitude, np.float64)
        steps += stage_steps
    return (vm * np.exp(1j * va)).T, steps

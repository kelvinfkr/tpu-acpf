"""Batched JAX fast-decoupled AC flow. The original FP32 MXU iteration is retained as a baseline."""

from functools import partial
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jla
import numpy as np


def dot(a, b):
    return jnp.matmul(a, b.T, precision=jax.lax.Precision.HIGHEST)


@partial(jax.jit, static_argnames=("centered", "iterations", "differential"))
def iterate(
    g,
    b,
    ip,
    iq,
    pidx,
    qidx,
    va0,
    vm0,
    vr0,
    vi0,
    ir0,
    ii0,
    p,
    q,
    *,
    centered,
    iterations,
    differential=False,
):
    def calc(da, dm):
        if centered:
            # Compute V-V0 directly. This preserves small changes near 1 p.u.
            dm_rot = dm - 2 * (vm0 + dm) * jnp.sin(da / 2) ** 2
            tangential = (vm0 + dm) * jnp.sin(da)
            dvr = (vr0 * dm_rot - vi0 * tangential) / vm0
            dvi = (vi0 * dm_rot + vr0 * tangential) / vm0
            vr, vi = vr0 + dvr, vi0 + dvi
            dir_ = dot(dvr, g) - dot(dvi, b)
            dii = dot(dvr, b) + dot(dvi, g)
            if differential:
                # S(V)-S(V0) = dV conjugate(I0) + V conjugate(dI).
                return (
                    dvr * ir0 + dvi * ii0 + vr * dir_ + vi * dii,
                    dvi * ir0 - dvr * ii0 + vi * dir_ - vr * dii,
                )
            ir = ir0 + dir_
            ii = ii0 + dii
        else:
            vr, vi = dm * jnp.cos(da), dm * jnp.sin(da)
            ir = dot(vr, g) - dot(vi, b)
            ii = dot(vr, b) + dot(vi, g)
        return vr * ir + vi * ii, vi * ir - vr * ii

    def update(_, state):
        da, dm = state
        vm = (vm0 + dm) if centered else dm
        pp, _ = calc(da, dm)
        da = da.at[:, pidx].add(dot((p[:, pidx] - pp[:, pidx]) / vm[:, pidx], ip))
        _, qq = calc(da, dm)
        dm = dm.at[:, qidx].add(dot((q[:, qidx] - qq[:, qidx]) / vm[:, qidx], iq))
        return da, dm

    start = (jnp.zeros_like(va0), jnp.zeros_like(vm0)) if centered else (va0, vm0)
    return jax.lax.fori_loop(0, iterations, update, start)


@jax.jit
def solve_lu(g, b, bp, bpp, pidx, qidx, va0, vm0, p, q):
    """Original eight-step device-LU path, sharing a factor only within one topology."""
    lp, lq = jla.lu_factor(bp), jla.lu_factor(bpp)

    def single(va0, vm0, p, q):
        def pq(va, vm):
            vr, vi = vm * jnp.cos(va), vm * jnp.sin(va)
            ir = g @ vr - b @ vi
            ii = b @ vr + g @ vi
            return vr * ir + vi * ii, vi * ir - vr * ii

        def step(_, state):
            va, vm = state
            pp, _ = pq(va, vm)
            va = va.at[pidx].add(jla.lu_solve(lp, (p[pidx] - pp[pidx]) / vm[pidx]))
            _, qq = pq(va, vm)
            vm = vm.at[qidx].add(jla.lu_solve(lq, (q[qidx] - qq[qidx]) / vm[qidx]))
            return va, vm

        return jax.lax.fori_loop(0, 8, step, (va0, vm0))

    return jax.vmap(single)(va0, vm0, p, q)


def solve_group(nets, mode, factors):
    n = nets[0]
    va = np.stack([a.va for a in nets])
    vm = np.stack([a.vm for a in nets])
    fp = lambda x: jnp.asarray(x, dtype=jnp.float32)
    g, b, ip, iq, bp, bpp = factors
    pidx = jnp.asarray(n.pvpq, dtype=jnp.int32)
    qidx = jnp.asarray(n.pq, dtype=jnp.int32)
    p = np.stack([a.p for a in nets])
    q = np.stack([a.q for a in nets])
    if mode in ("original_lu", "lu_high"):
        # Identical eight iterations, with the accelerator's default or highest
        # matmul precision. Leave the original path at the runtime default.
        if mode == "lu_high":
            with jax.default_matmul_precision("highest"):
                da, dm = solve_lu(
                    g, b, bp, bpp, pidx, qidx, fp(va), fp(vm), fp(p), fp(q)
                )
        else:
            da, dm = solve_lu(g, b, bp, bpp, pidx, qidx, fp(va), fp(vm), fp(p), fp(q))
        return np.asarray(dm, dtype=np.float64) * np.exp(
            1j * np.asarray(da, dtype=np.float64)
        )
    centered = mode != "original"
    steps = {"original": (10,), "centered": (32,), "refined": (32, 18, 18)}[mode]
    for iters in steps:
        v0 = vm * np.exp(1j * va)
        i0 = (n.y @ v0.T).T
        s0 = v0 * i0.conj()
        differential = mode == "refined"
        target_p = p - s0.real if differential else p
        target_q = q - s0.imag if differential else q
        inputs = tuple(
            fp(a)
            for a in (va, vm, v0.real, v0.imag, i0.real, i0.imag, target_p, target_q)
        )
        da, dm = iterate(
            g,
            b,
            ip,
            iq,
            pidx,
            qidx,
            *inputs,
            centered=centered,
            iterations=iters,
            differential=differential,
        )
        a = np.asarray(da, dtype=np.float64)
        m = np.asarray(dm, dtype=np.float64)
        va, vm = (va + a, vm + m) if centered else (a, m)
    return vm * np.exp(1j * va)


def factors(net):
    bp, bpp = net.decoupled_matrices()
    return tuple(
        jnp.asarray(x, dtype=jnp.float32)
        for x in (
            net.y.real.toarray(),
            net.y.imag.toarray(),
            np.linalg.inv(bp),
            np.linalg.inv(bpp),
            bp,
            bpp,
        )
    )

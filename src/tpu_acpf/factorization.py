"""Prepare topology-specific matrices for the batched AC solver."""

from time import perf_counter

import jax
import numpy as np
from scipy.sparse.linalg import splu


def prepare_factors(n, include_lu=False):
    start = perf_counter()
    bp, bpp = n.decoupled_matrices(sparse=True)
    formation = perf_counter() - start
    parts = {}
    stage = perf_counter()
    g, b = [
        jax.block_until_ready(jax.device_put(a.astype(np.float32).toarray()))
        for a in (n.y.real, n.y.imag)
    ]
    upload = perf_counter() - stage

    def factor(matrix, name):
        start = perf_counter()
        if matrix.shape[0] == 0:
            return jax.device_put(np.empty((0, 0), dtype=np.float32))
        lu = splu(matrix)
        lu_time = perf_counter() - start
        start = perf_counter()
        size = matrix.shape[0]
        inverse = np.empty((size, size), dtype=np.float32)
        for lo in range(0, size, 32):
            hi = min(size, lo + 32)
            rhs = np.zeros((size, hi - lo), dtype=np.float64, order="F")
            ids = np.arange(hi - lo)
            rhs[lo + ids, ids] = 1.0
            inverse[:, lo:hi] = lu.solve(rhs)
        inv_time = perf_counter() - start
        start = perf_counter()
        result = jax.block_until_ready(jax.device_put(inverse))
        parts[name] = {
            "sparse_lu_s": lu_time,
            "inverse_columns_s": inv_time,
            "upload_s": perf_counter() - start,
        }
        return result

    ip = factor(bp, "active")
    iq = factor(bpp, "reactive")
    extra = perf_counter()
    dense = (
        [jax.block_until_ready(jax.device_put(m.astype(np.float32).toarray())) for m in (bp, bpp)]
        if include_lu
        else [None, None]
    )
    return (g, b, ip, iq, *dense), dict(
        formation_s=formation,
        ybus_upload_s=upload,
        inverse=parts,
        lu_matrix_upload_s=(perf_counter() - extra if include_lu else 0.0),
        total_s=perf_counter() - start,
    )

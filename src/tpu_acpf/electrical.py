"""Electrical quantities in PowerModels' per-unit, radians and terminal-injection conventions."""

from dataclasses import dataclass
import hashlib
import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class Network:
    bus: np.ndarray
    branch: np.ndarray
    f: np.ndarray
    t: np.ndarray
    stamps: np.ndarray
    x: np.ndarray
    rate: np.ndarray
    y: csc_matrix
    pv: np.ndarray
    pq: np.ndarray
    slack: int | np.ndarray
    vm: np.ndarray
    va: np.ndarray
    p: np.ndarray
    q: np.ndarray
    load: np.ndarray
    fixed_load: np.ndarray
    base: float
    connected: bool

    @classmethod
    def read(cls, data, *, allow_islands=False):
        bus = np.array(sorted(map(int, data["bus"])))
        bus_rows = [data["bus"][str(i)] for i in bus]
        loc = {i: j for j, i in enumerate(bus)}
        kind = np.array([b["bus_type"] for b in bus_rows])
        refs = np.flatnonzero(kind == 3)
        if not allow_islands and len(refs) != 1:
            raise ValueError("A connected snapshot requires one slack bus")
        branch = np.array(
            sorted(int(i) for i, b in data["branch"].items() if b["br_status"])
        )
        branches = [data["branch"][str(i)] for i in branch]
        field = lambda k: np.array([b[k] for b in branches])
        f = np.array([loc[b["f_bus"]] for b in branches])
        t = np.array([loc[b["t_bus"]] for b in branches])
        x = field("br_x")
        ys = 1 / (field("br_r") + 1j * x)
        tap = field("tap") * np.exp(1j * field("shift"))
        yff = (ys + field("g_fr") + 1j * field("b_fr")) / abs(tap) ** 2
        yft = -ys / np.conj(tap)
        ytf = -ys / tap
        ytt = ys + field("g_to") + 1j * field("b_to")
        n = len(bus)
        sh = np.zeros(n, complex)
        for s in data["shunt"].values():
            if s["status"]:
                sh[loc[s["shunt_bus"]]] += complex(s["gs"], s["bs"])
        ids = np.arange(n)
        y = coo_matrix(
            (
                np.r_[yff, yft, ytf, ytt, sh],
                (np.r_[f, f, t, t, ids], np.r_[f, t, f, t, ids]),
            ),
            shape=(n, n),
        ).tocsc()
        adj = coo_matrix((np.ones(len(f)), (f, t)), shape=(n, n))
        components, labels = connected_components(adj, directed=False)
        if allow_islands and not np.all(np.bincount(labels[refs], minlength=components) == 1):
            raise ValueError("Each AC island requires one slack bus")
        gen = np.zeros(n, complex)
        load = np.zeros(n, complex)
        fixed_load = np.zeros(n, complex)
        for g in data["gen"].values():
            if g["gen_status"]:
                gen[loc[g["gen_bus"]]] += complex(g["pg"], g["qg"])
        for v in data["load"].values():
            if v["status"]:
                demand = fixed_load if v.get("fixed", False) else load
                demand[loc[v["load_bus"]]] += complex(v["pd"], v["qd"])
        s = gen - load - fixed_load
        return cls(
            bus,
            branch,
            f,
            t,
            np.array([yff, yft, ytf, ytt]),
            x,
            np.array([b.get("rate_a", 0.0) for b in branches]),
            y,
            np.flatnonzero(kind == 2),
            np.flatnonzero(kind == 1),
            int(refs[0]) if len(refs) == 1 else refs,
            np.array([b.get("vm_start", b["vm"]) for b in bus_rows]),
            np.array([b.get("va_start", b["va"]) for b in bus_rows]),
            s.real,
            s.imag,
            load,
            fixed_load,
            float(data["baseMVA"]),
            components == 1,
        )

    @property
    def pvpq(self):
        return np.r_[self.pv, self.pq]

    def key(self):
        h = hashlib.sha256()
        for a in (
            self.bus,
            self.branch,
            self.y.data,
            self.y.indices,
            self.y.indptr,
            self.x,
            self.pv,
            self.pq,
        ):
            h.update(a.tobytes())
        return h.digest()

    def decoupled_matrices(self, *, sparse=False):
        inv = 1 / self.x
        bp = coo_matrix(
            (
                np.r_[inv, -inv, -inv, inv],
                (
                    np.r_[self.f, self.f, self.t, self.t],
                    np.r_[self.f, self.t, self.f, self.t],
                ),
            ),
            shape=self.y.shape,
        ).tocsc()

        def sub(matrix, inds):
            reduced = matrix[inds, :][:, inds].tocsc()
            return reduced if sparse else reduced.toarray()

        return sub(bp, self.pvpq), sub(-self.y.imag, self.pq)

    def outputs(self, voltage):
        s = voltage * np.conj(self.y @ voltage)
        yff, yft, ytf, ytt = self.stamps
        vf, vt = voltage[self.f], voltage[self.t]
        sf = vf * np.conj(yff * vf + yft * vt)
        st = vt * np.conj(ytf * vf + ytt * vt)
        flow = np.column_stack((sf.real, sf.imag, st.real, st.imag))
        delta = np.r_[(s.real - self.p)[self.pvpq], (s.imag - self.q)[self.pq]]
        slack = s[self.slack] + self.load[self.slack] + self.fixed_load[self.slack]
        return flow, slack, float(np.max(np.abs(delta)))

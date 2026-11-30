"""Public interface for repeated, fixed-topology, balanced AC power flow."""

from dataclasses import dataclass, replace

import numpy as np

from .electrical import Network
from .factorization import prepare_factors
from .solver import solve_group


@dataclass(frozen=True)
class PowerFlowResult:
    """Rows correspond to operating points. Voltage columns follow solver.bus_ids."""

    voltage: np.ndarray
    max_mismatch_pu: np.ndarray
    converged: np.ndarray


class PowerFlow:
    """Retain the admittance and decoupled update matrices for one connected network."""

    def __init__(self, data):
        """Read a PowerModels single-network mapping in per unit and radians."""
        if data.get("per_unit") is False:
            raise ValueError("Convert the PowerModels network to per unit first.")
        for table, status in (("dcline", "br_status"), ("storage", "status"), ("switch", "status")):
            if any(item.get(status, 1) for item in data.get(table, {}).values()):
                raise ValueError(f"An active {table} element is outside the fixed AC model.")
        buses = {k: v for k, v in data["bus"].items() if v["bus_type"] != 4}
        active = {int(k) for k in buses}
        if len(active) < 2 or any(v["bus_type"] not in (1, 2, 3) for v in buses.values()):
            raise ValueError("Supply at least two energized PQ, PV or reference buses.")
        branches = {k: v for k, v in data["branch"].items()
                    if v["br_status"] and v["f_bus"] in active and v["t_bus"] in active}
        if not branches or any(v["br_x"] == 0 or v["tap"] <= 0 for v in branches.values()):
            raise ValueError("The fast-decoupled method requires active branches with nonzero reactance and positive taps.")
        case = {**data, "bus": buses, "branch": branches}
        for table, field in (("gen", "gen_bus"), ("load", "load_bus"), ("shunt", "shunt_bus")):
            case[table] = {k: v for k, v in data.get(table, {}).items() if v[field] in active}
        self._network = Network.read(case)
        if not self._network.connected:
            raise ValueError("Solve each connected island separately with its own reference bus.")
        self.bus_ids = self._network.bus.copy()
        self.branch_ids = self._network.branch.copy()
        self.base_p = self._network.p.copy()
        self.base_q = self._network.q.copy()
        self._factors, _ = prepare_factors(self._network)

    def solve(self, p=None, q=None, *, tolerance_pu=1e-6):
        """Solve net bus injections (generation minus load), one row per operating point.

        A one-dimensional input broadcasts across a batched counterpart. Both
        omitted uses the original case. P is specified at PV/PQ buses, Q at
        PQ buses. Use the returned flag to check each row against tolerance.
        """
        if not np.isfinite(tolerance_pu) or tolerance_pu <= 0:
            raise ValueError("tolerance_pu must be positive and finite.")
        arrays = []
        for values, default in ((p, self.base_p), (q, self.base_q)):
            a = np.asarray(default if values is None else values, dtype=np.float64)
            if a.ndim not in (1, 2) or a.shape[-1] != len(self.bus_ids) or not a.size:
                raise ValueError("Provide one value per energized bus, optionally with a batch dimension.")
            if not np.isfinite(a).all():
                raise ValueError("Bus injections must be finite.")
            arrays.append(np.atleast_2d(a))
        active, reactive = np.broadcast_arrays(*arrays)
        net = self._network
        group = [replace(net, p=pi, q=qi) for pi, qi in zip(active, reactive, strict=True)]
        voltage = solve_group(group, "refined", self._factors)
        power = voltage * (net.y @ voltage.T).T.conj()
        residual = np.concatenate(((power.real - active)[:, net.pvpq],
                                   (power.imag - reactive)[:, net.pq]), axis=1)
        worst = np.max(np.abs(residual), axis=1)
        return PowerFlowResult(voltage, worst, np.isfinite(worst) & (worst <= tolerance_pu))

    def branch_flows(self, voltage):
        """Return (P_from, Q_from, P_to, Q_to) in p.u. for one voltage vector."""
        v = np.asarray(voltage)
        if v.shape != (len(self.bus_ids),):
            raise ValueError("Pass one complex bus-voltage vector in bus_ids order.")
        return self._network.outputs(v)[0]

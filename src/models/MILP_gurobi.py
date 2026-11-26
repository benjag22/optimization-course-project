"""MILP_2 + mejoras de la secc. 4 en Gurobi.

Uso:
    datos = MILPData.from_instance(Instance.from_file("data/A_s101.txt"))
    modelo = MILPGurobi(datos)
    modelo.model.Params.TimeLimit = 3600
    modelo.model.optimize()
    assignation = modelo.assignation()   # en indices de la instancia ORIGINAL
"""
import gurobipy as gp
from gurobipy import GRB
from src.bounds import RkProblem
from src.models.MILP import MILPData

class MILPGurobi:
    def __init__(self, data: MILPData, env: gp.Env | None = None) -> None:
        self.data = data
        self.model = gp.Model(f"milp_{data.instance.name}", env=env)
        self._variables()
        self._objective()
        self._base_restrictions()
        self._improvements()
        self.model.update()

    # vars:(42)-(46):
    def _variables(self) -> None:
        d, m = self.data, self.model
        self.x = m.addVars(d.X, vtype=GRB.BINARY, name="x")
        self.t = m.addVars(d.T, lb=0, ub=1, name="t")
        self.s = m.addVars(d.X, lb=0, ub=1, name="s")
        self.r = m.addVars(d.K, lb=0, ub=list(d.r_ub), name="r")  # ub k es la cota (53)
        self.z = m.addVars(d.Z, vtype=GRB.BINARY, name="z") if d.Z else None

    def _x(self, u: int, k: int) -> gp.LinExpr:
        var = self.x.get((u, k))
        return gp.LinExpr(var) if var is not None else gp.LinExpr()

    # funcion objetivo:
    def _objective(self) -> None:
        self.model.setObjective(self.r.sum(), GRB.MAXIMIZE)

    #  restricciones de 3.3:
    def _base_restrictions(self) -> None:
        d, m, x, t, s, r = self.data, self.model, self.x, self.t, self.s, self.r
        V = range(d.instance.n)

        # (10) con la simetria en (50) porque x_uk solo existe para k <= u
        m.addConstrs((x.sum(u, "*") == 1 for u in V), name="c10_50")

        # (13)-(15): t_uvk = x_uk · x_vk
        m.addConstrs((t[u, v, k] <= x[u, k] for u, v, k in d.T), name="c13")
        m.addConstrs((t[u, v, k] <= x[v, k] for u, v, k in d.T), name="c14")
        m.addConstrs((t[u, v, k] >= x[u, k] + x[v, k] - 1 for u, v, k in d.T), name="c15")

        # (37): un cluster vacio no importa:
        m.addConstrs((r[k] <= x.sum("*", k) for k in d.K), name="c37")

        # (38): auto-lazo de peso L en v aporta 2L·s_vk a la izquierda y 2L·x_vk a la derecha:
        for k in d.K:
            izq, der = gp.LinExpr(), gp.LinExpr()
            for u, v, c in d.instance.edges:
                if (u, k) in s:
                    izq.add(s[u, k], c)
                if (v, k) in s:
                    izq.add(s[v, k], c)
                if (u, v, k) in t:
                    der.add(t[u, v, k], 2 * c)
            for v, lazo in enumerate(d.ties()):
                if lazo and (v, k) in s:
                    izq.add(s[v, k], 2 * lazo)
                    der.add(x[v, k], 2 * lazo)
            m.addConstr(izq == der, name=f"c38[{k}]")

        # (39)-(41):
        m.addConstrs((s[u, k] <= r[k] for u, k in d.X), name="c39")
        m.addConstrs((s[u, k] <= x[u, k] for u, k in d.X), name="c40")
        m.addConstrs((s[u, k] >= r[k] + x[u, k] - 1 for u, k in d.X), name="c41")

    # mejoras de las seccion 4) y extensiones (capacidad / K-SCP):
    def _improvements(self) -> None:
        d, m, x = self.data, self.model, self.x
        nb = d.instance.neighbors()

        # (51) o (52) según corresponda:
        m.addConstrs((x[u, k] <= x[k, k] for u, k in d.symmetry_51), name="c51")
        m.addConstrs(
            (x[j, k] <= gp.quicksum(x[i, k - 1] for i in range(k - 1, j)) for j, k in d.symmetry_52),
            name="c52",
        )

        # (48):
        m.addConstrs(
            (self._x(u, w) >= gp.quicksum(self._x(v, w) for v in nb[u]) - (len(nb[u]) - 1)
             for u, w in d.cuts_48),
            name="c48",
        )

        # (47):
        m.addConstrs(
            (
                1 - self._x(u, w) - self._x(u, w2)
                + gp.quicksum(self._x(v, w) + self._x(v, w2) for v in nb[u])
                <= len(nb[u])
                for u, w, w2 in d.cuts_47
            ),
            name="c47",
        )

        # (57) forzar exactamente MAX_K clusters activos
        if d.options.exact_K and d.options.MAX_K is not None:
            m.addConstrs((x.sum("*", k) >= 1 for k in d.K), name="c57_exact_k")

        # SCP capacitado L * z_k <= tamaño(k) <= U * z_k
        if self.z is not None:
            self._add_min_and_max_clusters(d.options.min_size, d.options.max_size)

    def _add_min_and_max_clusters(self, min_size: int | None, max_size: int | None) -> None:
        d, m, x, z = self.data, self.model, self.x, self.z
        assert z is not None

        for k in d.K:
            cluster_size = gp.quicksum(
                d.node_weights[u] * x[u, k] for u in range(d.instance.n) if (u, k) in x
            )
            if min_size is not None:
                m.addConstr(cluster_size >= min_size * z[k], name=f"cap_min[{k}]")
            else:
                # si no hay cota minima, impedir que z_k = 1
                m.addConstr(z[k] <= x.sum("*", k), name=f"z_active[{k}]")

            if max_size is not None:
                m.addConstr(cluster_size <= max_size * z[k], name=f"cap_max[{k}]")
            else:
                # si no hay cota max, forzar z_k = 1
                m.addConstrs(
                    (z[k] >= x[u, k] for u in range(d.instance.n) if (u, k) in x),
                    name=f"z_link[{k}]",
                )

    # solucion
    def assignation(self) -> list[int]:
        if self.model.SolCount == 0:
            raise RuntimeError("El modelo no tiene solucion entera")
        red = [-1] * self.data.instance.n
        for (u, k), var in self.x.items():
            if var.X > 0.5:
                red[u] = k
        return self.data.reduction.expand(red)


def solve_rk_bound(p: RkProblem, threads: int, limit: float) -> float:
    """Cota superior de r_k (ec. 53) a partir de la cota dual de P_k."""
    m = gp.Model(f"rk_bound_{p.k}")
    m.Params.OutputFlag = 0
    m.Params.Threads = threads
    m.Params.TimeLimit = limit
    m.Params.MIPGap = 1e-6
    m.Params.MIPGapAbs = 1e-6

    nodes = list(p.nodes)
    pairs = [(u, v) for u, v, _ in p.inner]
    y = m.addVars(nodes, vtype=GRB.BINARY, name="y")
    s = m.addVars(nodes, lb=0, ub=1, name="s")
    t = m.addVars(pairs, lb=0, ub=1, name="t")
    r = m.addVar(lb=0, ub=1, name="r")
    m.setObjective(r, GRB.MAXIMIZE)

    m.addConstr(r <= y.sum())
    m.addConstrs((t[u, v] <= y[u] for u, v in pairs))
    m.addConstrs((t[u, v] <= y[v] for u, v in pairs))
    m.addConstrs((t[u, v] >= y[u] + y[v] - 1 for u, v in pairs))
    m.addConstr(
        gp.quicksum(p.volume[u] * s[u] for u in nodes)
        == gp.quicksum(2 * c * t[u, v] for u, v, c in p.inner)
        + gp.quicksum(2 * p.loops[u] * y[u] for u in nodes)
    )
    m.addConstrs((s[u] <= r for u in nodes))
    m.addConstrs((s[u] <= y[u] for u in nodes))
    m.addConstrs((s[u] >= r + y[u] - 1 for u in nodes))
    m.addConstrs((y[u] <= y[nodes[0]] for u in nodes[1:]))  # corte (51)

    m.optimize()
    try:
        bound = m.ObjBound
    except gp.GurobiError:
        bound = 1.0
    m.dispose()
    return min(1.0, bound + 1e-6)

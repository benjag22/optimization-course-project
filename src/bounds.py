"""Cotas superiores (53) para r_k (Köhler et al., 2013, secc. 4.4).

Para cada k >= 1 se resuelve el problema P_k, que maximiza el Cluster Factor de un
cluster k que solo puede usar los nodos k, ..., n-1 y que, si no esta vacio, contiene
al nodo k (cortes 50 y 51). Todo lo que queda fuera cae en el cluster 0, que no influye
en r_k, por eso P_k se escribe solo con las variables y_u = x_uk.

Se usa la cota dual del solver, de modo que sigue siendo valida si se agota el tiempo.
No se limita cada cota con la anterior, porque z*(P_i) >= z*(P_j) para i < j es falso
con el corte (51) (un conjunto valido en P_j puede no contener al nodo i).

Las cotas dependen solo del grafo reducido, asi que se calculan una vez por instancia y
las usan ambos solvers. Su tiempo se informa aparte en `tiempo_cotas_seg`.
"""
import time
from collections.abc import Sequence
from dataclasses import dataclass

from src.instance import Edge, Instance


@dataclass(frozen=True, slots=True)
class RkProblem:
    k: int
    nodes: tuple[int, ...]       # nodos que pueden ir en el cluster k, es decir k, ..., n-1
    volume: dict[int, int]       # grado ponderado del nodo mas 2 veces su auto-lazo
    loops: dict[int, int]        # auto-lazo del nodo
    inner: tuple[Edge, ...]      # aristas con ambos extremos en `nodes`


def rk_problem(inst: Instance, ties: Sequence[int], k: int) -> RkProblem:
    degree = [0] * inst.n
    for u, v, c in inst.edges:
        degree[u] += c
        degree[v] += c
    nodes = tuple(range(k, inst.n))
    # como u < v, u >= k implica que ambos extremos estan en nodes
    inner = tuple(e for e in inst.edges if e[0] >= k)
    return RkProblem(
        k=k,
        nodes=nodes,
        volume={u: degree[u] + 2 * ties[u] for u in nodes},
        loops={u: ties[u] for u in nodes},
        inner=inner,
    )


class Bounder:
    def __init__(self, solver: str, threads: int, limit: float) -> None:
        if solver not in ("gurobi", "cplex"):
            raise ValueError(f"solver invalido {solver}")
        self.solver = solver
        self.threads = threads
        self.limit = limit  # segundos por cada P_k
        self.seconds: float | None = None  # tiempo de computo de las cotas de la ultima llamada
        self._cache: dict[tuple[Instance, tuple[int, ...]], tuple[tuple[float, ...], float]] = {}

    def __call__(self, inst: Instance, ties: Sequence[int]) -> tuple[float, ...]:
        key = (inst, tuple(ties))
        if key not in self._cache:
            self._cache[key] = self._compute(inst, key[1])
        bounds, self.seconds = self._cache[key]
        return bounds

    def _compute(self, inst: Instance, ties: tuple[int, ...]) -> tuple[tuple[float, ...], float]:
        if self.solver == "gurobi":
            from src.models.MILP_gurobi import solve_rk_bound
        else:
            from src.models.MILP_cplex import solve_rk_bound

        t0 = time.perf_counter()
        bounds = [1.0]  # z*(P_0) = 1, no ajusta nada
        for k in range(1, inst.n):
            b = solve_rk_bound(rk_problem(inst, ties, k), self.threads, self.limit)
            bounds.append(b)
        return tuple(bounds), time.perf_counter() - t0

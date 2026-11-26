"""Benchmark Gurobi vs CPLEX para el SCP.

Uso (desde la raiz del proyecto):
    python -m src.run_benchmark --experimento 0 --solver ambos
    python -m src.run_benchmark --experimento 1 2 3 4 --solver ambos --reanudar
    python -m src.run_benchmark --experimento 1 --solver gurobi --instancias A_s101 B_s202
    python -m src.run_benchmark --experimento 1 2 3 4 --reanudar --fragmento 0/4 --cpus 0-7 --salida results/f0.csv

Experimentos
    0  validacion (optimos conocidos)
    1  benchmark base, modelo completo con cotas (53) en A-D y estres sin cortes (47)
    2  ablacion en B y C, `hojas` se omite si la instancia no tiene hojas
    3  K-SCP, MAX_K 3/4/5 con exact_K en C y cia++
    4  tamaño acotado (L,U) = (4,8) y (5,7) en B y C

Cada corrida agrega una fila a results/results.csv.

Con --fragmento I/N este proceso ejecuta solo la parte I (de 0 a N-1) del plan, y con --cpus
se fija a esos CPUs. Todos los fragmentos deben recibir los mismos --experimento e --instancias.
Ambos solvers de una misma instancia y configuracion quedan en el mismo fragmento.
"""
import argparse
import csv
import dataclasses
import math
import os
import re
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from src.bounds import Bounder
from src.instance import Instance
from src.models.MILP import MILPData, Options
from src.mq import mq
from src.preprocess import reduce_sheets

GAP = 1e-6  # MIPGap relativo y absoluto, igual en ambos solvers
SEEDS = (101, 202, 303)
VALIDATION = {"compiler": 1.5065, "lab4": 3.4000, "example6": 12 / 7}
VALIDATION_TOL = 1e-4  # los optimos de compiler se conocen con 4 decimales
MQ_TOL = 1e-5  # CPLEX tolera 1e-5 de integralidad, con 1e-6 el aviso salta por ruido numerico
FULL = Options(r_bounds=True)  # modelo completo del paper, con cotas (53)
STRESS = ["cia++", "grappa", "incl"]

COLUMNS = [
    "experimento", "instancia", "categoria", "modelo", "config", "solver",
    "n_orig", "m_orig", "n_red", "m_red",
    "tiempo_seg", "tiempo_cotas_seg", "estado", "best_obj", "best_bound", "mip_gap_pct",
    "mq_verificado",
    "num_clusters_activos", "tam_min_cluster", "tam_max_cluster",
]


@dataclass(frozen=True, slots=True)
class Run:
    experimento: int
    nombre: str
    config: str
    options: Options


@dataclass(frozen=True, slots=True)
class Outcome:
    tiempo: float
    estado: str
    obj: float | None
    bound: float | None
    gap: float | None  # fraccion
    asignacion: list[int] | None


def finite(x: float | None) -> float | None:
    return x if x is not None and math.isfinite(x) else None


def safe_options(o: Options) -> Options:
    """Con exact_K, min_size o max_size los teoremas 4.1 y 4.2 dejan de valer."""
    if o.exact_K or o.min_size is not None or o.max_size is not None:
        return dataclasses.replace(
            o, preprocess=False, cuts_one_cluster=False, cuts_two_clusters=False
        )
    return o


def synthetic(categories: str) -> list[str]:
    return [f"{c}_s{s}" for c in categories for s in SEEDS]


def category(nombre: str) -> str:
    if nombre in VALIDATION:
        return "validacion"
    m = re.fullmatch(r"([A-D])_s\d+", nombre)
    return m.group(1) if m else "estres"


def plan(exp: int) -> list[Run]:
    if exp == 0:
        return [Run(0, n, "completo", FULL) for n in VALIDATION]
    if exp == 1:
        runs = [Run(1, n, "completo", FULL) for n in synthetic("ABCD")]
        for n in STRESS:
            runs.append(Run(1, n, "completo_sin_cortes_2", Options(r_bounds=True, cuts_two_clusters=False)))
        return runs
    if exp == 2:
        variants = {
            "puro": Options(preprocess=False, symmetry=False,
                            cuts_one_cluster=False, cuts_two_clusters=False),
            "hojas": Options(preprocess=True, symmetry=False,
                             cuts_one_cluster=False, cuts_two_clusters=False),
            "hojas_simetria": Options(preprocess=True, symmetry=True,
                                      cuts_one_cluster=False, cuts_two_clusters=False),
            "hojas_simetria_cortes": Options(),
            "completo": FULL,
        }
        return [Run(2, n, cfg, o) for n in synthetic("BC") for cfg, o in variants.items()]
    if exp == 3:
        return [
            Run(3, n, f"K{k}_exacto", safe_options(Options(MAX_K=k, exact_K=True)))
            for k in (3, 4, 5)
            for n in synthetic("C") + STRESS
        ]
    if exp == 4:
        return [
            Run(4, n, f"L{lo}_U{hi}", safe_options(Options(min_size=lo, max_size=hi)))
            for lo, hi in ((4, 8), (5, 7))
            for n in synthetic("BC")
        ]
    raise ValueError(f"experimento invalido {exp}")


def parse_cpus(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def parse_fragment(text: str) -> tuple[int, int]:
    i, _, n = text.partition("/")
    idx, total = int(i), int(n)
    if not 0 <= idx < total:
        raise ValueError(f"fragmento invalido {text}")
    return idx, total


def cost(exp: int, run: Run) -> float:
    """Costo relativo estimado, solo para repartir las corridas entre fragmentos."""
    if exp == 0 or category(run.nombre) in ("validacion", "A"):
        return 0.05
    if exp == 3 and run.nombre == "cia++":
        return 0.05
    return 1.0


def assign(items: list[tuple[int, Run]], total: int) -> list[int]:
    """Reparto deterministico, la corrida mas cara va al fragmento menos cargado."""
    load = [0.0] * total
    owner = [0] * len(items)
    for i in sorted(range(len(items)), key=lambda i: (-cost(*items[i]), i)):
        s = min(range(total), key=lambda s: (load[s], s))
        owner[i] = s
        load[s] += cost(*items[i])
    return owner


def model_name(o: Options) -> str:
    if o.min_size is not None or o.max_size is not None:
        return "C-MILP2"
    if o.exact_K and o.MAX_K is not None:
        return "MILP3"
    return "MILP2"


def solve_gurobi(data: MILPData, threads: int, limit: float, mem_gb: float, disk_gb: float) -> Outcome:
    from gurobipy import GRB
    from src.models.MILP_gurobi import MILPGurobi

    modelo = MILPGurobi(data)
    g = modelo.model
    g.Params.OutputFlag = 0
    g.Params.Threads = threads
    g.Params.TimeLimit = limit
    g.Params.MIPGap = GAP
    g.Params.MIPGapAbs = GAP
    g.Params.NodefileStart = mem_gb  # GB de nodos en memoria antes de pasar a disco

    t0 = time.perf_counter()
    g.optimize()
    elapsed = time.perf_counter() - t0

    if g.Status == GRB.OPTIMAL:
        estado = "OPTIMAL"
    elif g.Status == GRB.TIME_LIMIT:
        estado = "TIME_LIMIT"
    elif g.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
        estado = "INFEASIBLE"
    else:
        estado = f"OTRO_{g.Status}"

    has_solution = g.SolCount > 0
    obj = g.ObjVal if has_solution else None
    gap = g.MIPGap if has_solution else None
    try:
        bound = g.ObjBound
    except Exception:
        bound = None
    asignacion = modelo.assignation() if has_solution else None
    g.dispose()
    return Outcome(elapsed, estado, finite(obj), finite(bound), finite(gap), asignacion)


def solve_cplex(data: MILPData, threads: int, limit: float, mem_gb: float, disk_gb: float) -> Outcome:
    from src.models.MILP_cplex import MILPCplex

    modelo = MILPCplex(data)
    c = modelo.model
    c.parameters.threads = threads
    c.parameters.timelimit = limit
    c.parameters.mip.tolerances.mipgap = GAP
    c.parameters.mip.tolerances.absmipgap = GAP
    c.parameters.workmem = mem_gb * 1024  # MB de arbol en memoria antes de pasar a disco, igual que NodefileStart en Gurobi
    c.parameters.mip.strategy.file = 3  # nodos a disco comprimidos
    c.parameters.mip.limits.treememory = (mem_gb + disk_gb) * 1024  # MB, tope total de seguridad

    t0 = time.perf_counter()
    sol = c.solve(log_output=False)
    elapsed = time.perf_counter() - t0

    sd = c.solve_details
    code = sd.status_code
    if code in (101, 102):
        estado = "OPTIMAL"
    elif code in (107, 108):
        estado = "TIME_LIMIT"
    elif code == 103:
        estado = "INFEASIBLE"
    else:
        estado = f"OTRO_{code}"

    obj = c.objective_value if sol is not None else None
    gap = sd.mip_relative_gap if sol is not None else None
    asignacion = modelo.assignation() if sol is not None else None
    c.end()
    return Outcome(elapsed, estado, finite(obj), finite(sd.best_bound), finite(gap), asignacion)


SOLVERS: dict[str, Callable[[MILPData, int, float, float, float], Outcome]] = {
    "gurobi": solve_gurobi,
    "cplex": solve_cplex,
}


def execute(
    run: Run, inst: Instance, solver: str, threads: int, limit: float, mem_gb: float, disk_gb: float, bounder: Bounder
) -> dict[str, object]:
    bounder.seconds = None
    data = MILPData.from_instance(inst, run.options, bounder)
    out = SOLVERS[solver](data, threads, limit, mem_gb, disk_gb)

    row: dict[str, object] = {
        "experimento": run.experimento,
        "instancia": run.nombre,
        "categoria": category(run.nombre),
        "modelo": model_name(run.options),
        "config": run.config,
        "solver": solver,
        "n_orig": inst.n,
        "m_orig": inst.m,
        "n_red": data.instance.n,
        "m_red": data.instance.m,
        "tiempo_seg": f"{out.tiempo:.3f}",
        "tiempo_cotas_seg": "" if bounder.seconds is None else f"{bounder.seconds:.3f}",
        "estado": out.estado,
        "best_obj": "" if out.obj is None else f"{out.obj:.6f}",
        "best_bound": "" if out.bound is None else f"{out.bound:.6f}",
        "mip_gap_pct": "" if out.gap is None else f"{100 * out.gap:.6f}",
        "mq_verificado": "",
        "num_clusters_activos": "",
        "tam_min_cluster": "",
        "tam_max_cluster": "",
    }

    if out.asignacion is not None:
        verified = mq(inst, out.asignacion)
        sizes = Counter(out.asignacion).values()
        row["mq_verificado"] = f"{verified:.6f}"
        row["num_clusters_activos"] = len(sizes)
        row["tam_min_cluster"] = min(sizes)
        row["tam_max_cluster"] = max(sizes)
        if out.obj is not None and abs(out.obj - verified) > MQ_TOL:
            print(
                f"AVISO {run.nombre} {solver} {run.config}: obj={out.obj:.8f} "
                f"mq()={verified:.8f}",
                file=sys.stderr,
            )

    if run.experimento == 0:
        expected = VALIDATION[run.nombre]
        ok = out.estado == "OPTIMAL" and out.obj is not None and abs(out.obj - expected) <= VALIDATION_TOL
        print(f"VALIDACION {run.nombre} {solver} esperado={expected:.4f} {'OK' if ok else 'ERROR'}")
    return row


def done_keys(path: Path) -> set[tuple[str, str, str, str]]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8", newline="") as f:
        return {
            (r["experimento"], r["instancia"], r["config"], r["solver"])
            for r in csv.DictReader(f)
        }


def append(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def fmt(seg: float) -> str:
    h, r = divmod(int(seg), 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m{s:02d}s"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experimento", type=int, nargs="+", choices=range(5), required=True)
    parser.add_argument("--solver", choices=("gurobi", "cplex", "ambos"), default="ambos")
    parser.add_argument("--instancias", nargs="+", help="nombres sin extension, ej. A_s101")
    parser.add_argument("--reanudar", action="store_true", help="omite corridas ya registradas")
    parser.add_argument("--hilos", type=int, default=8)
    parser.add_argument("--limite", type=float, default=3600.0, help="segundos por corrida")
    parser.add_argument("--memoria-gb", type=float, default=32.0,
                        help="GB de arbol de busqueda por corrida en memoria antes de pasar a disco")
    parser.add_argument("--disco-gb", type=float, default=100.0,
                        help="GB de arbol en disco por corrida, al superarlo CPLEX termina")
    parser.add_argument("--solver-cotas", choices=("gurobi", "cplex"), default="gurobi",
                        help="solver que calcula las cotas (53), las usan ambos solvers")
    parser.add_argument("--limite-cota", type=float, default=20.0,
                        help="segundos por cada problema P_k de las cotas (53)")
    parser.add_argument("--fragmento", default="0/1", help="I/N, ejecuta solo la parte I de N del plan")
    parser.add_argument("--cpus", help="CPUs a los que se fija el proceso, ej. 0-7 o 0-3,8-11")
    parser.add_argument("--data", default="data")
    parser.add_argument("--salida", default="results/results.csv")
    args = parser.parse_args(argv)

    data_dir, out_path = Path(args.data), Path(args.salida)
    solvers = ["gurobi", "cplex"] if args.solver == "ambos" else [args.solver]
    done = done_keys(out_path) if args.reanudar else set()
    frag, n_frag = parse_fragment(args.fragmento)
    if args.cpus:
        os.sched_setaffinity(0, parse_cpus(args.cpus))
    bounder = Bounder(args.solver_cotas, args.hilos, args.limite_cota)

    selected: list[tuple[int, Run, Path]] = []
    for exp in args.experimento:
        for run in plan(exp):
            if args.instancias and run.nombre not in args.instancias:
                continue
            path = data_dir / f"{run.nombre}.txt"
            if not path.exists():
                print(f"OMITIDA {run.nombre}: no existe {path}", file=sys.stderr)
                continue
            # sin hojas el modelo `hojas` es identico a `puro`, el analisis reutiliza `puro`
            if exp == 2 and run.config == "hojas" and not reduce_sheets(Instance.from_file(path)).sheets:
                continue
            selected.append((exp, run, path))

    owners = assign([(exp, run) for exp, run, _ in selected], n_frag)
    pending: list[tuple[int, Run, Path, str]] = []
    for (exp, run, path), owner in zip(selected, owners):
        if owner != frag:
            continue
        for solver in solvers:
            if (str(exp), run.nombre, run.config, solver) in done:
                continue
            pending.append((exp, run, path, solver))

    total = len(pending)
    t_start = time.perf_counter()
    for i, (exp, run, path, solver) in enumerate(pending, 1):
        inst = Instance.from_file(path)
        try:
            row = execute(run, inst, solver, args.hilos, args.limite, args.memoria_gb, args.disco_gb, bounder)
        except Exception:
            log = out_path.with_name(f"{out_path.stem}_errores.log")
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a", encoding="utf-8") as f:
                f.write(f"exp{exp} {run.nombre} {run.config} {solver}\n{traceback.format_exc()}\n")
            print(f"ERROR exp{exp} {run.nombre} {run.config} {solver}, detalle en {log}",
                  file=sys.stderr, flush=True)
            continue
        append(out_path, row)
        left = total - i
        avg = (time.perf_counter() - t_start) / i
        print(
            f"[{i}/{total}] exp{exp} {run.nombre} {run.config} {solver} {row['estado']} "
            f"obj={row['best_obj']} gap%={row['mip_gap_pct']} t={row['tiempo_seg']}s "
            f"| ETA~{fmt(avg * left)} max {fmt(left * args.limite)}",
            flush=True,
        )


if __name__ == "__main__":
    main()

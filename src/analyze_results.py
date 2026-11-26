"""Resume results/results.csv en tablas markdown para las diapositivas.

Uso (desde la raiz del proyecto)
    python -m src.analyze_results [--entrada results/f0.csv results/f1.csv ...] [--salida results/resumen.md]

Exp 2 no repite `hojas` en instancias sin hojas, se toma de `puro`.

Tablas
    1  resumen por experimento, categoria, configuracion y solver
    2  comparacion Gurobi contra CPLEX instancia por instancia
    3  conteo de ganadores por experimento y configuracion

El tiempo se promedia de dos formas, aritmetica y media geometrica desplazada (shift 1 s),
que pesa menos las corridas que agotan el limite. Las corridas sin solucion entera no
entran en los promedios de objetivo ni de gap.
"""
import argparse
import csv
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

SHIFT = 1.0
OBJ_TOL = 1e-6
Key = tuple[int, str, str]  # experimento, instancia, config


def num(text: str) -> float | None:
    return float(text) if text != "" else None


def sgm(values: list[float]) -> float:
    return math.exp(sum(math.log(v + SHIFT) for v in values) / len(values)) - SHIFT


def mean_or_dash(values: list[float], digits: int) -> str:
    return f"{statistics.fmean(values):.{digits}f}" if values else "-"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def reuse(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    exp1 = {(r["instancia"], r["solver"]): r
            for r in rows if r["experimento"] == "1" and r["config"] == "completo"}
    have = {(r["experimento"], r["instancia"], r["config"], r["solver"]) for r in rows}
    extra: list[dict[str, str]] = []
    for r in rows:
        if r["experimento"] == "1" and r["config"] == "completo" and r["categoria"] in ("B", "C"):
            if ("2", r["instancia"], "completo", r["solver"]) not in have:
                extra.append({**r, "experimento": "2"})
        if r["experimento"] == "2" and r["config"] == "puro":
            ref = exp1.get((r["instancia"], r["solver"]))
            if ref and ref["n_red"] == ref["n_orig"] and ("2", r["instancia"], "hojas", r["solver"]) not in have:
                extra.append({**r, "config": "hojas"})
    return rows + extra


def summary(rows: list[dict[str, str]]) -> str:
    groups: dict[tuple[int, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        groups[(int(r["experimento"]), r["categoria"], r["config"], r["solver"])].append(r)

    out: list[list[str]] = []
    for (exp, cat, cfg, solver), g in sorted(groups.items()):
        times = [float(r["tiempo_seg"]) for r in g]
        gaps = [x for r in g if (x := num(r["mip_gap_pct"])) is not None]
        objs = [x for r in g if (x := num(r["best_obj"])) is not None]
        optimal = sum(r["estado"] == "OPTIMAL" for r in g)
        out.append([
            str(exp), cat, cfg, solver,
            f"{statistics.fmean(int(r['n_orig']) for r in g):.0f}",
            f"{statistics.fmean(int(r['m_orig']) for r in g):.0f}",
            str(len(g)), f"{optimal}/{len(g)}",
            f"{statistics.fmean(times):.2f}", f"{sgm(times):.2f}",
            mean_or_dash(gaps, 3), mean_or_dash(objs, 4),
        ])
    header = ["exp", "categoria", "config", "solver", "n prom", "m prom", "corridas",
              "optimas", "tiempo prom (s)", "tiempo SGM (s)", "gap prom (%)", "obj prom"]
    return table(header, out)


def pairs(rows: list[dict[str, str]]) -> dict[Key, dict[str, dict[str, str]]]:
    by: dict[Key, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in rows:
        by[(int(r["experimento"]), r["instancia"], r["config"])][r["solver"]] = r
    return {k: v for k, v in by.items() if "gurobi" in v and "cplex" in v}


def better_objective(g: dict[str, str], c: dict[str, str]) -> str:
    og, oc = num(g["best_obj"]), num(c["best_obj"])
    if og is None and oc is None:
        return "sin dato"
    if oc is None:
        return "gurobi"
    if og is None:
        return "cplex"
    if abs(og - oc) <= OBJ_TOL:
        return "igual"
    return "gurobi" if og > oc else "cplex"  # se maximiza


def faster(g: dict[str, str], c: dict[str, str]) -> str:
    if g["estado"] != "OPTIMAL" or c["estado"] != "OPTIMAL":
        return "-"
    return "gurobi" if float(g["tiempo_seg"]) < float(c["tiempo_seg"]) else "cplex"


def head_to_head(rows: list[dict[str, str]]) -> str:
    out: list[list[str]] = []
    for (exp, name, cfg), v in sorted(pairs(rows).items()):
        g, c = v["gurobi"], v["cplex"]
        tg, tc = float(g["tiempo_seg"]), float(c["tiempo_seg"])
        both = g["estado"] == "OPTIMAL" and c["estado"] == "OPTIMAL"
        out.append([
            str(exp), name, cfg, g["n_orig"],
            f"{tg:.2f}", f"{tc:.2f}", f"{tc / tg:.2f}" if both and tg > 0 else "-",
            g["estado"], c["estado"],
            g["mip_gap_pct"] or "-", c["mip_gap_pct"] or "-",
            g["best_obj"] or "-", c["best_obj"] or "-",
            better_objective(g, c),
        ])
    header = ["exp", "instancia", "config", "n", "t gurobi (s)", "t cplex (s)", "t cplex / t gurobi",
              "estado gurobi", "estado cplex", "gap gurobi (%)", "gap cplex (%)",
              "obj gurobi", "obj cplex", "mejor obj"]
    return table(header, out)


def winners(rows: list[dict[str, str]]) -> str:
    wins: dict[tuple[int, str], Counter[str]] = defaultdict(Counter)
    for (exp, _, cfg), v in pairs(rows).items():
        g, c = v["gurobi"], v["cplex"]
        w = wins[(exp, cfg)]
        w["pares"] += 1
        w[f"mas rapido {faster(g, c)}"] += 1
        w[f"mejor obj {better_objective(g, c)}"] += 1
        gg, gc = num(g["mip_gap_pct"]), num(c["mip_gap_pct"])
        if gg is not None and gc is not None:
            w["menor gap " + ("gurobi" if gg < gc else "cplex" if gc < gg else "igual")] += 1

    cols = ["pares", "mas rapido gurobi", "mas rapido cplex", "mejor obj gurobi", "mejor obj cplex",
            "mejor obj igual", "menor gap gurobi", "menor gap cplex", "menor gap igual"]
    out = [[str(exp), cfg] + [str(w[col]) for col in cols] for (exp, cfg), w in sorted(wins.items())]
    return table(["exp", "config"] + cols, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--entrada", nargs="+", default=["results/results.csv"])
    parser.add_argument("--salida", help="archivo markdown donde guardar las tablas")
    args = parser.parse_args()

    paths = [Path(p) for p in args.entrada]
    for path in paths:
        if not path.exists():
            sys.exit(f"no existe {path}")
    rows = reuse([r for path in paths for r in read(path)])
    if not rows:
        sys.exit("no hay corridas")

    text = "\n\n".join([
        "## Resumen por categoria y solver\n\n" + summary(rows),
        "## Gurobi contra CPLEX por instancia\n\n" + head_to_head(rows),
        "## Ganadores\n\n" + winners(rows),
    ])
    print(text)
    if args.salida:
        out = Path(args.salida)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

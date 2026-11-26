# Software Clustering Problem con MILP

Formulaciones MILP del Software Clustering Problem (Köhler et al., 2013) resueltas con Gurobi y CPLEX.

## Estructura

- `src/instance.py`, `src/preprocess.py`, `src/mq.py`. Lectura del grafo, reduccion de hojas y calculo de Turbo MQ.
- `src/models/MILP.py`. Opciones y listas de variables y cortes, comunes a ambos solvers.
- `src/models/MILP_gurobi.py`, `src/models/MILP_cplex.py`. Mismo modelo escrito con gurobipy y docplex.
- `src/bounds.py`. Cotas superiores (53) de r_k, calculadas una vez por instancia y compartidas por ambos solvers.
- `src/generate_instances.py`. Instancias sinteticas A-D (stochastic block model, semillas 101, 202, 303).
- `src/extract_imports.py`. Extrae el grafo de imports de un proyecto Python al formato de `data/`.
- `src/run_benchmark.py`. Experimentos 0 a 4, agrega filas a `results/results.csv`.
- `src/analyze_results.py`. Resume `results/results.csv` en tablas markdown.
- `data/`. Instancias sinteticas `A_s101.txt` ... `D_s303.txt`, reales `cia++`, `grappa` e `incl` (estres), `compiler`, `lab4` y `example6` (validacion).

## Uso

Todos los comandos se ejecutan desde la raiz del proyecto.

```
uv sync
uv run -m src.generate_instances
uv run -m src.run_benchmark --experimento 0 --solver ambos
uv run -m src.run_benchmark --experimento 1 2 3 4 --solver ambos --reanudar
uv run -m src.analyze_results --salida results/resumen.md
```

Opciones del runner

- `--experimento` uno o mas valores entre 0 y 4. El 0 es la validacion.
- `--solver` gurobi, cplex o ambos.
- `--instancias` filtra por nombre sin extension, por ejemplo `A_s101 cia++`.
- `--reanudar` omite las corridas que ya estan en el CSV.
- `--fragmento I/N` y `--cpus` ejecutan solo la parte I de N del plan, fijando el proceso a esos CPUs. Cada fragmento escribe su propio `--salida`, y `analyze_results --entrada` acepta varios CSV.
- `--hilos` (8 por defecto) y `--limite` en segundos (3600 por defecto).
- `--solver-cotas` (gurobi por defecto) y `--limite-cota` (20 s por defecto) controlan el calculo de las cotas (53).

## Experimentos

| Exp | Que mide | Configuracion |
|---|---|---|
| 0 | Validacion con optimos conocidos | modelo completo |
| 1 | Benchmark base en A-D y estres | modelo completo, estres sin cortes (47) |
| 2 | Ablacion en B y C | puro, hojas, hojas_simetria, hojas_simetria_cortes, completo. `hojas` se omite si la instancia no tiene hojas (es igual a `puro`), `analyze_results` lo reincorpora |
| 3 | K-SCP con K en 3, 4 y 5 en C y estres | MILP3, sin preprocesamiento ni cortes de vecindad |
| 4 | Tamaño de cluster (4,8) y (5,7) en B y C | C-MILP2, sin preprocesamiento ni cortes de vecindad |

"Modelo completo" es MILP2 con preprocesamiento de hojas, cortes de simetria (50) y (51), cortes de vecindad (47) y (48) y cotas (53).

## Reglas de comparacion

- MIPGap relativo y absoluto de 1e-6 en ambos solvers, mismos hilos. Con fragmentos, cada proceso usa CPUs propios y ambos solvers de una instancia corren en el mismo fragmento.
- `tiempo_seg` es de reloj de pared y mide solo la resolucion. El calculo de las cotas (53) y la construccion del modelo quedan fuera, y las cotas se informan en `tiempo_cotas_seg`.
- Toda solucion se recalcula con `mq()` y se avisa si difiere del objetivo en mas de 1e-6.
- Con `exact_K`, `min_size` o `max_size` hay que apagar `preprocess`, `cuts_one_cluster` y `cuts_two_clusters`, porque los teoremas 4.1 y 4.2 dejan de valer. `MILPData.from_instance` lanza `ValueError` si no se hace, y el runner los apaga con `safe_options`.
- Las cotas (53) solo valen con el corte (51), es decir con simetria, tantos clusters como nodos y `min_size` menor o igual a 1. En los demas casos se ignoran.
- Las cotas usan la cota dual del solver, asi que siguen siendo validas si un P_k agota su limite de tiempo. En instancias grandes (`incl` tiene 174 nodos) el calculo puede tardar hasta unos 173 por `--limite-cota` segundos, ajustar el limite si hace falta.

## Validacion

Optimos esperados para el experimento 0. `compiler` 1.5065, `lab4` 3.4000 y `example6` 12/7 (1.7143). Una cota (53) incorrecta se detecta aqui porque la corrida deja de alcanzar el optimo esperado.

## CPLEX

`docplex` es Python puro y usa la instalacion de CPLEX Studio a traves de las variables `CPLEX_STUDIO_DIR*`. El paquete `cplex` de PyPI no se incluye porque es la edicion Community con limite de tamaño.

# Reliability-Aware Routing in Quantum Networks

How should a quantum network choose an entanglement path between two nodes when
every path must meet an **end-to-end fidelity** threshold and a **time budget**,
and the goal is the **most reliable** path? This repo compares a greedy
k-shortest-paths baseline with a PRP-based search, and measures both against an
**exact optimum**.

## Provenance

| Part | What it is |
|---|---|
| [`notebooks/`](notebooks/) | The simulation note used during my **research internship at NIT Tiruchirappalli (May–June 2025)**, where I studied 6–7 papers on quantum network routing and ran and analysed these simulations. The internship papers were provided by my internship supervisor and are published with permission. They are unchanged apart from removing Colab account metadata. |
| `qroute/`, `experiments/`, `tests/` | My **follow-up work (December 2026)**: a clean reimplementation of the model and both algorithms, an exact solver, seeded experiments over 1,000 routing requests, sensitivity analyses and tests. |

## Model

- **Network:** connected Erdős–Rényi graph G(n, p), with n = 50 and p = 0.3.
- **Nodes:** 25% are *mono-functional* (one operating mode) and 75% are *bi-functional* (two modes). Each mode has a
  reliability R ~ U(0.5, 1) and processing time P ~ U(0.1, 0.5), giving an expected time E = P / R.
- **Hops:** a node uses its more reliable mode only when it and the next node are both bi-functional.
  Path reliability is the product of per-hop reliabilities; path time is the sum of expected times.
- **Fidelity** after N links (repeater chain of Werner states, F_link = 0.99):
  F(N) = ¼ · (1 + 3 · ((4F_link − 1)/3)^(N+1)). A path must satisfy F ≥ 0.8 and time ≤ 1.5.

## Algorithms

| Algorithm | Idea | Guarantee |
|---|---|---|
| **Greedy** (`qroute.greedy`) | Take the k = 5 shortest paths by hop count; return the most reliable feasible one | None: the best path may not be among the 5 shortest |
| **PRP-based** (`qroute.prp`) | Breadth-first search that keeps **one** best-reliability partial path per node and prunes paths that break the time or fidelity threshold | Fast, but not exact (see below) |
| **Exact** (`qroute.exact`) | Best-first **Pareto label-setting** over (reliability, time, hops); a label is dropped only if another is at least as reliable, no slower and no longer | Optimal; checked against brute-force enumeration in the tests |

## Results

1,000 requests (100 random networks × 10 requests), with the paper's parameters and the same 10-hop limit for all methods.
Full tables are in [RESULTS.md](RESULTS.md).

| Method | Mean reliability (95% CI) | Share of optimum | Finds the optimal path | Median runtime |
|---|---|---|---|---|
| Greedy (k = 5) | 0.758 (0.750–0.766) | 96.8% | 64.9% of requests | ~0.1 ms |
| PRP-based | 0.782 (0.775–0.790) | 100.0% | 99.9% of requests | ~0.9 ms |
| Exact | 0.782 (0.775–0.790) | 100% | 100% | ~0.4 ms |

![main comparison](results/figures/main_comparison.png)

**Findings**

1. **PRP is near-optimal at the paper's settings, while greedy misses the best path in about a third of requests.**
   Greedy only looks at the 5 shortest paths, but the most reliable path is often a little longer.
2. **PRP's single-label pruning fails when the time budget is tight or the network is sparse.** With T_th = 0.75,
   PRP finds the optimum in 98.4% of requests and **fails to find any path in some requests that do have one**
   (success 80.2% vs 80.5% for exact). With p = 0.1, it finds the optimum in 97.1%. The cause: keeping only the
   most reliable partial path to each node can discard a slightly less reliable but faster prefix, which was
   the only one that fit the time budget. The Pareto labels in the exact solver fix this.
3. **The exact solver was faster than PRP here** (median about 0.4 ms vs 0.9 ms), because best-first search stops as
   soon as the optimum is reached. At this scale there is no speed reason to accept a heuristic.
4. **Fidelity is not the binding constraint.** With F_link = 0.99 and F_th = 0.8, fidelity allows up to **22 hops**,
   but the time budget limits paths to a few hops. Varying the time threshold changes outcomes; tightening fidelity
   in this range would not.
5. **More mono-functional nodes lower achievable reliability**: from 0.809 with none to 0.723 with all nodes
   mono-functional, because nodes lose access to their more reliable second mode.

![time threshold](results/figures/sweep_time_threshold.png)

## A note on the original notebook

In `greedy_vs_prp_simulation.ipynb`, the PRP search starts its elapsed time at the source's processing time and adds
the source's time again on the first hop. Its time pruning is therefore stricter than greedy's. The reported
"PRP Time" column is recomputed with the standard accounting. The reimplementation here uses one accounting
for every algorithm, so the comparison is like for like.

## Run it

```bash
pip install -r requirements.txt
python experiments/run_experiments.py      # about 10 s; writes RESULTS.md, results/*.csv, results/figures/*.png
pytest -q                                  # 44 tests
```

## Project structure

```
notebooks/      internship simulation notebooks (May 2025)
qroute/         model.py (network, fidelity, path evaluation), routing.py (greedy, PRP, exact, brute force)
experiments/    run_experiments.py: seeded experiments and sensitivity sweeps
results/        CSV outputs and figures
tests/          exact vs brute force, path feasibility, and a test showing PRP can miss the optimum
```

## Limitations

- Node parameters are random draws rather than hardware measurements, and links are assumed to have identical fidelity.
- One request is routed at a time; there is no resource contention between requests.
- Results are from simulation only.

"""Reproducible experiments: greedy vs PRP vs exact, across many random networks.

    python experiments/run_experiments.py           # full run (a few minutes)
    python experiments/run_experiments.py --quick   # smoke test

Writes results/*.csv, results/figures/*.png and RESULTS.md.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qroute import Params, exact, greedy, make_network, max_hops_for_fidelity, prp  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
METHODS = {
    "Greedy (k=5 shortest)": lambda G, s, e, P: greedy(G, s, e, P),
    "PRP-based": lambda G, s, e, P: prp(G, s, e, P),
    "Exact (same 10-hop limit)": lambda G, s, e, P: exact(G, s, e, P, max_hops=P.max_hops),
}


def run(params: Params, networks: int, requests: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for net in range(networks):
        G = make_network(params, rng)
        nodes = list(G.nodes)
        for req in range(requests):
            s, e = (int(x) for x in rng.choice(nodes, size=2, replace=False))
            for name, fn in METHODS.items():
                t0 = time.perf_counter()
                path, r = fn(G, s, e, params)
                rows.append({"network": net, "request": req, "method": name,
                             "found": bool(path), "reliability": r,
                             "hops": len(path) - 1 if path else None,
                             "runtime_ms": (time.perf_counter() - t0) * 1000})
    df = pd.DataFrame(rows)
    opt = df[df.method.str.startswith("Exact")].set_index(["network", "request"])["reliability"]
    df["optimal_r"] = df.set_index(["network", "request"]).index.map(opt)
    return df


def ci95(x: np.ndarray, rng: np.random.Generator, reps: int = 2000) -> tuple[float, float]:
    if len(x) == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(x), size=(reps, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    for name in METHODS:
        d = df[df.method == name]
        solvable = d[d.optimal_r > 0]
        ratio = (solvable.reliability / solvable.optimal_r).to_numpy()
        rel = d.reliability.to_numpy()
        lo, hi = ci95(rel, rng)
        out.append({
            "method": name,
            "requests": len(d),
            "success_rate": d.found.mean(),
            "mean_reliability": rel.mean(), "ci_low": lo, "ci_high": hi,
            "optimality_ratio": ratio.mean() if len(ratio) else np.nan,
            "found_optimum": float(np.mean(np.isclose(ratio, 1.0))) if len(ratio) else np.nan,
            "median_runtime_ms": d.runtime_ms.median(),
        })
    return pd.DataFrame(out)


def sweep(base: Params, field: str, values, networks: int, requests: int, seed: int) -> pd.DataFrame:
    frames = []
    for i, v in enumerate(values):
        s = summarise(run(replace(base, **{field: v}), networks, requests, seed + i))
        s[field] = v
        frames.append(s)
    return pd.concat(frames, ignore_index=True)


def plot_main(summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    err = [summary.mean_reliability - summary.ci_low, summary.ci_high - summary.mean_reliability]
    ax.bar(summary.method, summary.mean_reliability, yerr=err, capsize=6,
           color=["#7f8c8d", "#2e86de", "#27ae60"])
    ax.set_ylabel("Mean end-to-end reliability (0 if no path)")
    ax.set_title("Greedy vs PRP vs exact (95% bootstrap CI)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sweep(df: pd.DataFrame, field: str, label: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in ["Greedy (k=5 shortest)", "PRP-based"]:
        d = df[df.method == name]
        ax.plot(d[field], d.optimality_ratio, marker="o", label=name)
    ax.set_xlabel(label)
    ax.set_ylabel("Reliability / optimal reliability")
    ax.set_title(f"Gap to the exact optimum vs {label}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fmt(df: pd.DataFrame, cols: list[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df[cols].iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()
    nets, reqs = (5, 5) if args.quick else (100, 10)
    snets = 5 if args.quick else 40
    FIGURES.mkdir(parents=True, exist_ok=True)
    base = Params()

    t0 = time.time()
    df = run(base, nets, reqs, args.seed)
    df.to_csv(RESULTS / "main_runs.csv", index=False)
    main_summary = summarise(df)
    main_summary.to_csv(RESULTS / "main_summary.csv", index=False)
    plot_main(main_summary, FIGURES / "main_comparison.png")

    t_sweep = sweep(base, "t_th", [0.75, 1.0, 1.5, 2.0, 3.0], snets, reqs, args.seed + 100)
    b_sweep = sweep(base, "blue_fraction", [0.0, 0.25, 0.5, 0.75, 1.0], snets, reqs, args.seed + 200)
    p_sweep = sweep(base, "p", [0.1, 0.2, 0.3, 0.5], snets, reqs, args.seed + 300)
    for name, d in [("sweep_time_threshold", t_sweep), ("sweep_blue_fraction", b_sweep), ("sweep_edge_probability", p_sweep)]:
        d.to_csv(RESULTS / f"{name}.csv", index=False)
    plot_sweep(t_sweep, "t_th", "time threshold T_th", FIGURES / "sweep_time_threshold.png")
    plot_sweep(b_sweep, "blue_fraction", "share of mono-functional nodes", FIGURES / "sweep_blue_fraction.png")
    plot_sweep(p_sweep, "p", "edge probability p", FIGURES / "sweep_edge_probability.png")

    fid_hops = max_hops_for_fidelity(base.f_link, base.f_th)
    heur = main_summary.set_index("method")
    g, pr = heur.loc["Greedy (k=5 shortest)"], heur.loc["PRP-based"]
    report = f"""# Results

Generated by `python experiments/run_experiments.py` (seed {args.seed}{', quick mode' if args.quick else ''}) in {time.time() - t0:.0f}s.

## Main comparison
Paper parameters: n = {base.n}, p = {base.p}, {base.blue_fraction:.0%} mono-functional nodes, F_link = {base.f_link},
F_th = {base.f_th}, T_th = {base.t_th}, k = {base.k}, hop limit {base.max_hops}.
{nets} random networks x {reqs} requests = {nets * reqs} requests.

{fmt(main_summary, ["method", "success_rate", "mean_reliability", "ci_low", "ci_high", "optimality_ratio", "found_optimum", "median_runtime_ms"])}

- `optimality_ratio`: mean of (method reliability / exact reliability) over requests with a feasible path.
- `found_optimum`: share of those requests where the method returned the most reliable feasible path.
- PRP reached {pr.optimality_ratio:.1%} of the optimum on average and found it in {pr.found_optimum:.1%} of requests;
  greedy reached {g.optimality_ratio:.1%} and found it in {g.found_optimum:.1%}.

![main](results/figures/main_comparison.png)

## Fidelity is not the binding constraint here
With F_link = {base.f_link} and F_th = {base.f_th}, end-to-end fidelity stays above the threshold for up to
**{fid_hops} hops**, but the time threshold limits paths to a few hops. In this parameter range the time budget,
not fidelity, decides which paths are feasible.

## Sensitivity ({snets} networks x {reqs} requests per setting)
### Time threshold
{fmt(t_sweep, ["t_th", "method", "success_rate", "mean_reliability", "optimality_ratio", "found_optimum"])}

![t](results/figures/sweep_time_threshold.png)

### Share of mono-functional nodes
{fmt(b_sweep, ["blue_fraction", "method", "success_rate", "mean_reliability", "optimality_ratio", "found_optimum"])}

![b](results/figures/sweep_blue_fraction.png)

### Edge probability
{fmt(p_sweep, ["p", "method", "success_rate", "mean_reliability", "optimality_ratio", "found_optimum"])}

![p](results/figures/sweep_edge_probability.png)
"""
    (ROOT / "RESULTS.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

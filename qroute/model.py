"""Network model: random quantum networks with mono- and bi-functional nodes.

Follows the setup in notebooks/greedy_vs_prp_simulation.ipynb:

* Topology: connected Erdos-Renyi graph G(n, p).
* Node types: a fraction of nodes are *mono-functional* ("blue") and the rest
  are *bi-functional* ("green").
* Every node has a reliability R_T and processing time P_T for its basic
  operation. Bi-functional nodes also have a second mode with R_H and P_H.
  Expected time per use is E = P / R.
* A hop u -> v uses u's better mode (higher reliability) only when both u and v
  are bi-functional; otherwise u's basic mode is used.
* Path reliability is the product of per-hop reliabilities; path time is the
  sum of per-hop expected times.
* End-to-end fidelity after N links (repeater chain of Werner states):
      F(N) = 1/4 * (1 + 3 * ((4 F_link - 1) / 3) ** (N + 1))
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class Params:
    n: int = 50                 # nodes
    p: float = 0.3              # edge probability
    blue_fraction: float = 0.25  # share of mono-functional nodes
    f_link: float = 0.99        # elementary link fidelity
    f_th: float = 0.8           # end-to-end fidelity threshold
    t_th: float = 1.5           # expected-time threshold
    k: int = 5                  # paths considered by the greedy baseline
    max_hops: int = 10          # hop limit used by both heuristics


def fidelity(hops: int, f_link: float) -> float:
    """End-to-end fidelity of a path with `hops` links."""
    return 0.25 * (1 + 3 * ((4 * f_link - 1) / 3) ** (hops + 1))


def max_hops_for_fidelity(f_link: float, f_th: float) -> int:
    """Largest hop count whose end-to-end fidelity still meets f_th."""
    x = (4 * f_link - 1) / 3
    target = (4 * f_th - 1) / 3
    if target <= 0:
        return 10**9
    return int(math.floor(math.log(target) / math.log(x) - 1 + 1e-12))


def make_network(params: Params, rng: np.random.Generator) -> nx.Graph:
    """Connected ER graph with node types and reliability/time attributes."""
    while True:
        seed = int(rng.integers(0, 2**31 - 1))
        G = nx.erdos_renyi_graph(params.n, params.p, seed=seed)
        if nx.is_connected(G):
            break
    nodes = list(G.nodes)
    n_blue = int(round(params.n * params.blue_fraction))
    blue = set(rng.choice(nodes, size=n_blue, replace=False).tolist()) if n_blue else set()
    for v in nodes:
        green = v not in blue
        rt, pt = rng.uniform(0.5, 1.0), rng.uniform(0.1, 0.5)
        rh = rng.uniform(0.5, 1.0) if green else 0.0
        ph = rng.uniform(0.1, 0.5) if green else 0.0
        G.nodes[v].update(
            type="green" if green else "blue",
            RT=rt, PT=pt, ET=pt / rt,
            RH=rh, PH=ph, EH=(ph / rh) if green else math.inf,
        )
    return G


def hop_cost(G: nx.Graph, u, v) -> tuple[float, float]:
    """(reliability, expected time) of using node u to forward to v."""
    a, b = G.nodes[u], G.nodes[v]
    if a["type"] == "green" and b["type"] == "green":
        if a["RH"] > a["RT"]:
            return a["RH"], a["EH"]
        return a["RT"], a["ET"]
    return a["RT"], a["ET"]


def evaluate_path(G: nx.Graph, path: list, params: Params) -> dict:
    """Reliability, time, hops, fidelity and feasibility of a path."""
    r, t = 1.0, 0.0
    for u, v in zip(path, path[1:]):
        ri, ti = hop_cost(G, u, v)
        r *= ri
        t += ti
    hops = len(path) - 1
    f = fidelity(hops, params.f_link)
    feasible = f >= params.f_th and t <= params.t_th
    return {"reliability": r, "time": t, "hops": hops, "fidelity": f, "feasible": feasible}

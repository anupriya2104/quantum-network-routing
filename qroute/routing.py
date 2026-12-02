"""Routing algorithms: greedy k-shortest-paths, PRP-based search, and an exact solver.

Each function returns (path, reliability) for the most reliable path it finds
that meets the fidelity and time thresholds, or ([], 0.0) if it finds none.
"""

from __future__ import annotations

import heapq
import itertools
from collections import deque

import networkx as nx

from .model import Params, evaluate_path, fidelity, hop_cost, max_hops_for_fidelity


def greedy(G: nx.Graph, s, e, params: Params):
    """Algorithm 1: take the k shortest (by hop count) simple paths, keep the
    feasible ones, return the most reliable."""
    best, best_r = [], 0.0
    gen = nx.shortest_simple_paths(G, s, e)
    for path in itertools.islice(gen, params.k):
        if len(path) - 1 > params.max_hops:
            break
        m = evaluate_path(G, path, params)
        if m["feasible"] and m["reliability"] > best_r:
            best, best_r = path, m["reliability"]
    return best, best_r


def prp(G: nx.Graph, s, e, params: Params):
    """Algorithm 2 (PRP-based): breadth-first expansion that keeps, for every
    node, only the single most reliable partial path found so far, and prunes
    partial paths that break the time or fidelity threshold.

    Time is accounted identically to `evaluate_path` (the source starts at 0).
    Keeping one label per node makes this fast, but it can discard a partial
    path that is less reliable yet faster, which would have reached the
    destination within the time budget. `exact` quantifies that gap.
    """
    best = {s: ([s], 1.0, 0.0)}  # node -> (path, reliability, time)
    queue = deque([(s, [s], 1.0, 0.0)])
    while queue:
        u, path, r, t = queue.popleft()
        hops = len(path) - 1
        if hops >= params.max_hops:
            continue
        for v in G.neighbors(u):
            if v in path:
                continue
            ri, ti = hop_cost(G, u, v)
            nr, nt = r * ri, t + ti
            if nt > params.t_th or fidelity(hops + 1, params.f_link) < params.f_th:
                continue
            if v not in best or nr > best[v][1]:
                best[v] = (path + [v], nr, nt)
                if v != e:
                    queue.append((v, path + [v], nr, nt))
    if e in best and e != s:
        return best[e][0], best[e][1]
    return [], 0.0


def exact(G: nx.Graph, s, e, params: Params, max_hops: int | None = None):
    """Exact most-reliable feasible path via Pareto label-setting.

    A label (reliability, time, hops) is kept unless another label at the same
    node is at least as reliable, no slower and uses no more hops. Hops matter
    because fidelity falls with each hop. Labels are expanded best-reliability
    first. Exact for the model (all per-hop costs are path-independent), and
    far faster than enumerating simple paths.

    `max_hops` defaults to the fidelity limit, so the exact solver may use
    longer paths than the heuristics' hop limit; pass params.max_hops to
    compare under the same limit.
    """
    hop_limit = max_hops if max_hops is not None else max_hops_for_fidelity(params.f_link, params.f_th)
    labels: dict = {v: [] for v in G.nodes}  # node -> list of (r, t, hops)
    counter = itertools.count()
    heap = [(-1.0, next(counter), s, 1.0, 0.0, (s,))]
    labels[s].append((1.0, 0.0, 0))
    best_path, best_r = [], 0.0

    def dominated(v, r, t, h):
        return any(r2 >= r and t2 <= t and h2 <= h for r2, t2, h2 in labels[v])

    while heap:
        _, _, u, r, t, path = heapq.heappop(heap)
        if r <= best_r:  # reliability only decreases along a path
            break
        if u == e:
            best_path, best_r = list(path), r
            continue
        h = len(path) - 1
        if h >= hop_limit:
            continue
        for v in G.neighbors(u):
            if v in path:
                continue
            ri, ti = hop_cost(G, u, v)
            nr, nt, nh = r * ri, t + ti, h + 1
            if nt > params.t_th or fidelity(nh, params.f_link) < params.f_th:
                continue
            if dominated(v, nr, nt, nh):
                continue
            labels[v] = [(r2, t2, h2) for r2, t2, h2 in labels[v]
                         if not (nr >= r2 and nt <= t2 and nh <= h2)]
            labels[v].append((nr, nt, nh))
            heapq.heappush(heap, (-nr, next(counter), v, nr, nt, path + (v,)))
    return best_path, best_r


def brute_force(G: nx.Graph, s, e, params: Params, max_hops: int):
    """Enumerate every simple path (small graphs only). Used to test `exact`."""
    best, best_r = [], 0.0
    for path in nx.all_simple_paths(G, s, e, cutoff=max_hops):
        m = evaluate_path(G, path, params)
        if m["feasible"] and m["reliability"] > best_r:
            best, best_r = path, m["reliability"]
    return best, best_r

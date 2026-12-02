import numpy as np
import pytest

from qroute import Params, brute_force, evaluate_path, exact, fidelity, greedy, make_network, max_hops_for_fidelity, prp


def test_fidelity_matches_repeater_chain_formula():
    assert fidelity(0, 0.99) == pytest.approx(0.99)
    assert fidelity(1, 1.0) == pytest.approx(1.0)
    assert fidelity(5, 0.99) < fidelity(4, 0.99)


def test_fidelity_hop_limit_is_tight():
    h = max_hops_for_fidelity(0.99, 0.8)
    assert fidelity(h, 0.99) >= 0.8 > fidelity(h + 1, 0.99)


def test_network_is_connected_with_expected_node_mix():
    G = make_network(Params(n=40, blue_fraction=0.25), np.random.default_rng(1))
    blue = [v for v in G if G.nodes[v]["type"] == "blue"]
    assert len(blue) == 10
    assert all(G.nodes[v]["RH"] == 0 for v in blue)


@pytest.mark.parametrize("seed", range(40))
def test_exact_matches_brute_force_and_bounds_heuristics(seed):
    rng = np.random.default_rng(seed)
    P = Params(n=12, p=0.35, t_th=1.2)
    G = make_network(P, rng)
    s, e = (int(x) for x in rng.choice(list(G.nodes), size=2, replace=False))
    _, r_bf = brute_force(G, s, e, P, max_hops=11)
    _, r_ex = exact(G, s, e, P)
    assert r_ex == pytest.approx(r_bf)
    for fn in (greedy, prp):
        path, r = fn(G, s, e, P)
        assert r <= r_bf + 1e-12
        if path:  # every returned path really meets both thresholds
            m = evaluate_path(G, path, P)
            assert m["feasible"] and m["reliability"] == pytest.approx(r)
            assert path[0] == s and path[-1] == e and len(set(path)) == len(path)


def test_prp_can_miss_the_optimum_when_time_is_tight():
    """PRP keeps one label per node, so a slower-but-more-reliable prefix can
    block a faster one. Over many tight-budget instances this must happen."""
    rng = np.random.default_rng(7)
    P = Params(n=30, p=0.15, t_th=0.75)
    misses = 0
    for _ in range(200):
        G = make_network(P, rng)
        s, e = (int(x) for x in rng.choice(list(G.nodes), size=2, replace=False))
        _, r_prp = prp(G, s, e, P)
        _, r_opt = exact(G, s, e, P, max_hops=P.max_hops)
        assert r_prp <= r_opt + 1e-12
        misses += r_prp < r_opt - 1e-12
    assert misses > 0

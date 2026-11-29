"""
Tests for the stochastic XY simulator and its observables.

They cover basic behaviour, extreme and breaking parameters, and the interplay
between graph topology, coupling and noise. Expected values come from exact
solutions where possible. Stochastic tolerances are at least five standard
errors, estimated for these settings with autocorrelation taken into account,
so they hold for any seed.
"""
import networkx as nx
import numpy as np
import pytest
from scipy.special import i0, i1

from synchrony.graphs import to_csr
from synchrony.xy_sim import (edge_synchrony, order_parameter, post_burn, random_phases,
                              simulate_xy, susceptibility, sync_time)

WS_GRAPH = nx.connected_watts_strogatz_graph(30, 4, 0.2, seed=0) #max degree 6
WS = to_csr(WS_GRAPH)
RING6 = to_csr(nx.cycle_graph(6))
TWO_NODES = ([0, 1, 2], [1, 0])


def matching(n):
    """
    Builds CSR arrays for n / 2 disjoint pairs of nodes.

    Args:
        n (int): The even number of nodes.

    Returns:
        tuple: indptr and indices of the perfect matching (0, 1), (2, 3), and so on.

    Structure:
        Builds the NetworkX graph of the pairs and converts it with to_csr.
    """
    return to_csr(nx.Graph([(i, i + 1) for i in range(0, n, 2)]))


#basic system behaviour

def test_one_euler_step_matches_dense_reference():
    A = nx.to_numpy_array(WS_GRAPH, nodelist=sorted(WS_GRAPH.nodes))
    phi0 = np.random.default_rng(0).uniform(-4.0, 10.0, 30)
    out = simulate_xy(*WS, phi0, 0.0, 0.05, dt=0.05, nu=0.7)
    expected = phi0 + 0.05 * 0.7 * (A * np.sin(phi0[None, :] - phi0[:, None])).sum(axis=1)
    np.testing.assert_allclose(out["phi_final"], expected, rtol=0, atol=1e-12)


def test_recorded_observables_match_helper_functions():
    #records and snapshots fall on steps 0, 50 and 100, so both ends are checked
    phi0 = np.random.default_rng(1).uniform(-10.0, 10.0, 30)
    out = simulate_xy(*WS, phi0, 0.3, 1.0)
    phi_end = out["phi_final"]
    assert out["r_hat"][0] == pytest.approx(order_parameter(phi0), abs=1e-12)
    assert out["r_edge"][0] == pytest.approx(edge_synchrony(phi0, *WS), abs=1e-12)
    assert out["r_hat"][-1] == pytest.approx(order_parameter(phi_end), abs=1e-12)
    assert out["r_edge"][-1] == pytest.approx(edge_synchrony(phi_end, *WS), abs=1e-12)
    snaps = out["phi_snapshots"]
    for snap, phi in ((snaps[0], phi0), (snaps[-1], phi_end)):
        assert np.abs(np.angle(np.exp(1j * (snap - phi)))).max() < 1e-6
    assert snaps.min() >= 0 and snaps.max() <= np.float32(2 * np.pi)


@pytest.mark.parametrize("t_max, dt, record_dt, n_snaps, record_step, n_records, stride, n_out", [
    (10.0, 0.01, 0.5, 5, 0.5, 21, 5, 5),
    (1.0, 0.01, 0.5, 100, 0.5, 3, 1, 3),
    (0.1, 0.01, 0.001, 100, 0.01, 11, 1, 11),
    (5000.0, 0.5, 0.5, 100, 0.5, 10001, 101, 100),
], ids=["few-snaps", "more-snaps-than-records", "record-below-dt", "sweep-record-count"])
def test_time_axes_and_snapshot_layout(t_max, dt, record_dt, n_snaps, record_step, n_records,
                                       stride, n_out):
    out = simulate_xy(*TWO_NODES, [0.0, 2.0], 0.2, t_max, dt=dt, record_dt=record_dt,
                      n_snaps=n_snaps)
    np.testing.assert_allclose(out["t"], np.arange(n_records) * record_step, rtol=1e-12)
    assert out["r_hat"].shape == out["r_edge"].shape == (n_records,)
    assert out["phi_snapshots"].shape == (n_out, 2) and out["phi_snapshots"].dtype == np.float32
    assert out["phi_final"].shape == (2,) and out["phi_final"].dtype == np.float64
    #snapshots sit on every stride-th recorded step
    np.testing.assert_allclose(out["t_snaps"], out["t"][::stride], rtol=1e-12)
    np.testing.assert_allclose(order_parameter(out["phi_snapshots"]), out["r_hat"][::stride],
                               atol=1e-5)


def test_two_node_relaxation_matches_analytic_solution():
    #the gap obeys d delta/dt = -2 nu sin(delta), so tan(delta/2) = tan(delta0/2) exp(-2 nu t);
    #at dt = 1e-3 the euler error in cos(delta) is about 5e-4
    d0, nu = 2.5, 1.0
    out = simulate_xy(*TWO_NODES, [0.3, 0.3 + d0], 0.0, 4.0, dt=1e-3, nu=nu, record_dt=0.25)
    delta = 2 * np.arctan(np.tan(d0 / 2) * np.exp(-2 * nu * out["t"]))
    np.testing.assert_allclose(out["r_edge"], np.cos(delta), atol=2e-3)
    np.testing.assert_allclose(out["r_hat"], np.abs(np.cos(delta / 2)), atol=2e-3)
    assert out["phi_final"].sum() == pytest.approx(0.6 + d0, abs=1e-10)


def test_seeded_runs_are_reproducible_and_rotation_equivariant():
    phi0 = random_phases(30, np.random.default_rng(1))
    keep = phi0.copy()
    assert phi0.shape == (30,) and phi0.min() >= 0 and phi0.max() < 2 * np.pi
    a, b, c = (simulate_xy(*WS, phi0, 0.5, 5.0, seed=s) for s in (7, 7, 8))
    np.testing.assert_array_equal(phi0, keep)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    assert np.abs(a["phi_final"] - c["phi_final"]).max() > 0.1
    #the drift depends only on phase differences, and the same seed gives the same kicks
    rot = simulate_xy(*WS, phi0 + 2.0, 0.5, 5.0, seed=7)
    np.testing.assert_allclose(rot["phi_final"] - 2.0, a["phi_final"], atol=1e-9)
    np.testing.assert_allclose(rot["r_hat"], a["r_hat"], atol=1e-9)
    np.testing.assert_allclose(rot["r_edge"], a["r_edge"], atol=1e-9)


def test_order_parameter_and_edge_synchrony_values():
    np.testing.assert_allclose(order_parameter([[0.0, np.pi / 2], [0.0, np.pi], [1.0, 1.0]]),
                               [1 / np.sqrt(2), 0.0, 1.0], atol=1e-15)
    path = to_csr(nx.path_graph(4))
    #edge cosines are 1, 0 and 1; a per-node average would give 0.75 instead
    assert edge_synchrony([0.0, 0.0, np.pi / 2, np.pi / 2], *path) == pytest.approx(2 / 3)
    phis = np.random.default_rng(0).uniform(0.0, 2 * np.pi, (3, 4))
    assert edge_synchrony(phis, *path).shape == (3,)


def test_post_burn_and_susceptibility_values():
    x = np.arange(10.0)
    np.testing.assert_array_equal(post_burn(x), x[5:])
    np.testing.assert_array_equal(post_burn(x, 0.0), x)
    np.testing.assert_array_equal(post_burn(x, 0.99), [9.0])
    #the kept half has variance 0.01, so chi = 100 * 0.01
    r = np.array([0.9, 0.1, 0.5, 0.0, 0.2, 0.4, 0.2, 0.4])
    assert susceptibility(r, 100) == pytest.approx(1.0)
    assert susceptibility(np.full(8, 0.3), 100) == pytest.approx(0.0, abs=1e-14)


@pytest.mark.parametrize("r_hat, window, expected", [
    ([0.5] * 10, 0.0, np.nan),
    ([0.0, 0.9, 0.9, 0.5, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9], 3.0, 4.0),
    ([0.0] * 7 + [0.9] * 3, 3.0, np.nan),
    ([0.0] * 7 + [0.9] * 3, 2.0, 7.0),
    ([0.0, 0.0, 0.85] + [0.0] * 7, 0.0, 2.0),
    ([0.79, 0.8, 0.8, 0.8] + [0.0] * 6, 2.0, 1.0),
    ([0.9] * 10, 9.0, 0.0),
    ([], 0.0, np.nan),
], ids=["never", "dip-then-sustained", "short-run-at-end", "end-run-spans-window",
        "window-zero", "threshold-counts", "above-from-start", "empty"])
def test_sync_time_cases(r_hat, window, expected):
    t = np.arange(len(r_hat), dtype=float)
    tau = sync_time(t, np.array(r_hat, dtype=float), threshold=0.8, window=window)
    assert tau == pytest.approx(expected, nan_ok=True)


#extreme parameter ranges

@pytest.mark.parametrize("G, dt, t_max, record_dt", [
    (nx.complete_graph(32), 1e-3, 3.0, 0.05),
    (nx.balanced_tree(2, 4), 0.01, 400.0, 1.0),
    (nx.balanced_tree(2, 4), 0.33, 400.0, 0.99),
], ids=["complete", "tree", "tree-near-guard"])
def test_zero_noise_synchronizes_graphs_without_twisted_states(G, dt, t_max, record_dt):
    #full synchrony is the only stable state here. over 500 random starts the slowest tree
    #run reached 1 - r_hat < 1e-9 by t = 281. the last case has dt * nu * max_degree = 0.99
    indptr, indices = to_csr(G)
    phi0 = random_phases(G.number_of_nodes(), np.random.default_rng(4))
    out = simulate_xy(indptr, indices, phi0, 0.0, t_max, dt=dt, record_dt=record_dt)
    assert out["r_hat"][-1] > 1 - 1e-9 and out["r_edge"][-1] > 1 - 1e-9
    #euler is gradient descent with step below 1 / (nu * max_degree), so r_edge never falls
    assert np.diff(out["r_edge"]).min() > -1e-12
    assert np.isfinite(sync_time(out["t"], out["r_hat"], 0.8, 0.05 * t_max))


def test_high_noise_order_parameter_scales_as_inverse_sqrt_n():
    #at beta_eff = 1e-3 the phases are close to independent and uniform, so sqrt(n) r_hat
    #is rayleigh. each noise kick has standard deviation sqrt(20), so records one step apart
    #are uncorrelated. over 10001 records the standard errors are 0.015 (ratio), 0.01
    #(n <r_hat^2>) and 0.0032 (chi); finite-n shifts of the targets are below 0.001
    mean_r = {}
    for n in (128, 512):
        indptr, indices = to_csr(nx.circulant_graph(n, [1, 2]))
        out = simulate_xy(indptr, indices, random_phases(n, np.random.default_rng(n)), 1000.0,
                          100.0, record_dt=0.01, seed=n)
        r = out["r_hat"]
        assert n * np.mean(r**2) == pytest.approx(1.0, abs=0.06)
        assert susceptibility(r, n, burn_frac=0.0) == pytest.approx((4 - np.pi) / 4, abs=0.02)
        assert np.isnan(sync_time(out["t"], r, 0.8, 5.0))
        mean_r[n] = r.mean()
    assert mean_r[128] / mean_r[512] == pytest.approx(2.0, abs=0.1)


def test_zero_coupling_gives_free_diffusion():
    #each phase is a random walk with Var(phi(t) - phi(0)) = 2 D_theta t = 1; over 20000
    #nodes the standard errors are 0.007 (mean) and 0.01 (variance)
    n = 20000
    phi0 = random_phases(n, np.random.default_rng(2))
    out = simulate_xy(*matching(n), phi0, 0.5, 1.0, nu=0.0, seed=2)
    step = out["phi_final"] - phi0
    assert step.mean() == pytest.approx(0.0, abs=0.04)
    assert step.var() == pytest.approx(1.0, abs=0.06)


#breaking parameters

@pytest.mark.parametrize("change", [
    pytest.param(dict(phi0=np.zeros(5)), id="phi0-length"),
    pytest.param(dict(indptr=np.zeros(7, dtype=int), indices=np.zeros(0, dtype=int)),
                 id="no-edges"),
    pytest.param(dict(indices=RING6[1][:-1]), id="pointer-mismatch"),
    pytest.param(dict(indices=np.r_[RING6[1][:-1], 6]), id="index-too-large"),
    pytest.param(dict(indices=np.r_[-1, RING6[1][1:]]), id="index-negative"),
    pytest.param(dict(D_theta=-0.1), id="D-negative"),
    pytest.param(dict(D_theta=np.nan), id="D-nan"),
    pytest.param(dict(nu=-1.0), id="nu-negative"),
    pytest.param(dict(nu=np.inf), id="nu-infinite"),
    pytest.param(dict(dt=0.0), id="dt-zero"),
    pytest.param(dict(dt=2.0), id="dt-above-t_max"),
    pytest.param(dict(t_max=np.inf), id="t_max-infinite"),
    pytest.param(dict(t_max=np.nan), id="t_max-nan"),
    pytest.param(dict(dt=0.5), id="guard-equals-1"),
    pytest.param(dict(nu=60.0), id="guard-above-1"),
    pytest.param(dict(n_snaps=1), id="one-snapshot"),
    pytest.param(dict(seed=-1), id="seed-negative"),
    pytest.param(dict(seed=2**32), id="seed-too-large"),
])
def test_simulate_rejects_invalid_inputs(change):
    kwargs = dict(indptr=RING6[0], indices=RING6[1], phi0=np.zeros(6), D_theta=0.1, t_max=1.0,
                  dt=0.01)
    kwargs.update(change)
    with pytest.raises(ValueError):
        simulate_xy(**kwargs)


@pytest.mark.parametrize("burn_frac", [-0.1, 1.0, np.nan])
def test_post_burn_rejects_bad_fraction(burn_frac):
    with pytest.raises(ValueError):
        post_burn(np.arange(10.0), burn_frac)
    with pytest.raises(ValueError):
        susceptibility(np.arange(10.0), 10, burn_frac)


#inter-component dynamics

@pytest.mark.parametrize("winding, r_expected, edge_expected", [
    (1, 0.0, np.cos(2 * np.pi / 16)),
    (0, 1.0, 1.0),
], ids=["twisted", "synchronized"])
def test_ring_fixed_points_persist_without_noise(winding, r_expected, edge_expected):
    #a ring has a stable twisted state, unlike a tree, so zero noise need not synchronize it
    n = 16
    phi0 = 0.7 + 2 * np.pi * winding * np.arange(n) / n
    out = simulate_xy(*to_csr(nx.cycle_graph(n)), phi0, 0.0, 50.0)
    np.testing.assert_allclose(out["r_hat"], r_expected, atol=1e-10)
    np.testing.assert_allclose(out["r_edge"], edge_expected, atol=1e-10)
    np.testing.assert_allclose(out["phi_final"], phi0, atol=1e-10)


@pytest.mark.parametrize("beta", [1.0, 2.0])
def test_paired_nodes_reach_von_mises_edge_synchrony(beta):
    #each pair gap has stationary density exp(beta cos delta), so <R_edge> = I1(beta) / I0(beta).
    #this pins the drift sign and the 2 D_theta noise scale. the exact euler chain at dt = 0.01
    #gives a bias of -0.004 and a standard error of 0.003 (1000 pairs, 81 records) at beta = 1,
    #so the tolerance leaves 7 standard errors
    n = 2000
    out = simulate_xy(*matching(n), random_phases(n, np.random.default_rng(5)), 1.0 / beta,
                      50.0, seed=5)
    assert post_burn(out["r_edge"], 0.2).mean() == pytest.approx(i1(beta) / i0(beta), abs=0.025)

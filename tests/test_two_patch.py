"""
Tests for the two-patch RMA experiment.

They cover basic behaviour, the required validation checks, extreme and
breaking parameters, and the interaction between migration and local cycles.
"""
import numpy as np
import pytest

from experiments import two_patch
from synchrony import analysis as an
from synchrony import dynamics as dy
from synchrony import network as nw

P = two_patch.PARAMS


def run(nu, t_end=400.0, offsets=(0.0, 8.0), p=P):
    """
    Runs the symmetric two-patch system from two points on the cycle.

    Args:
        nu (float): The migration rate on each directed edge.
        t_end (float): The simulation duration.
        offsets (tuple): The cycle-time offsets of the two initial states.
        p (dict): The local parameters.

    Returns:
        tuple: The times, the states, and the wrapped phase difference.

    Structure:
        Builds the matrix, samples initial states, integrates, and computes
        the phase difference between the patches.
    """
    W = nw.migration_matrix(nw.two_patch_graph(nu))
    t, x = dy.simulate(dy.points_on_cycle(p, offsets), t_end, W, W, p)
    return t, x, an.phase_difference(an.cycle_phase(x, p), 0, 1)


#basic system behaviour

def test_matrix_matches_graph():
    W = nw.migration_matrix(nw.two_patch_graph(0.3))
    np.testing.assert_array_equal(W, [[0.0, 0.3], [0.3, 0.0]])


def test_symmetric_migration_formula():
    W = nw.migration_matrix(nw.two_patch_graph(0.2))
    x = np.array([3.0, 1.0])
    np.testing.assert_allclose(dy.deterministic_migration(x, W), [0.2 * (1 - 3), 0.2 * (3 - 1)])


def test_isolated_patch_has_attracting_cycle():
    #two different starts should reach the same cycle amplitude
    assert dy.has_limit_cycle(P)
    zero = np.zeros((1, 1))
    R_star, P_star = dy.equilibrium(P)
    peaks = []
    for y0 in ([[1.01 * R_star, P_star]], [[4.0, 0.5]]):
        _, x = dy.simulate(y0, 600.0, zero, zero, P)
        peaks.append(x[-1500:, 0, 0].max())
    assert peaks[0] > R_star + 1.0
    assert peaks[0] == pytest.approx(peaks[1], rel=1e-3)


def test_abundances_stay_positive():
    _, x, _ = run(0.05)
    assert x.min() > 0


def test_phase_difference_wraps():
    phase = np.array([[3.0, -3.0], [0.0, 0.5]])
    np.testing.assert_allclose(an.phase_difference(phase, 0, 1),
                               [2 * np.pi - 6.0, 0.5])


def test_plot_timeseries_writes_file(tmp_path, monkeypatch):
    monkeypatch.setattr(an, "IMG_DIR", tmp_path)
    t = np.linspace(0, 1, 5)
    out = an.plot_timeseries(t, np.ones((5, 2, 2)), np.zeros(5), "test", "t.png")
    assert out == tmp_path / "t.png" and out.exists()


#required validation checks

def test_migration_conserves_individuals():
    rng = np.random.default_rng(0)
    W = rng.uniform(0, 2, (5, 5))
    np.fill_diagonal(W, 0)
    x = rng.uniform(0, 10, 5)
    assert dy.deterministic_migration(x, W).sum() == pytest.approx(0.0, abs=1e-12)


def test_uncoupled_limit_matches_isolated_patches():
    y0 = dy.points_on_cycle(P, [0.0, 8.0])
    zero2, zero1 = np.zeros((2, 2)), np.zeros((1, 1))
    _, x = dy.simulate(y0, 100.0, zero2, zero2, P)
    for i in range(2):
        _, xi = dy.simulate(y0[i:i + 1], 100.0, zero1, zero1, P)
        np.testing.assert_allclose(x[:, i], xi[:, 0], rtol=1e-6, atol=1e-9)


def test_synchronized_solution_persists():
    y0 = dy.points_on_cycle(P, [0.0, 0.0])
    W = nw.migration_matrix(nw.two_patch_graph(0.5))
    _, x = dy.simulate(y0, 200.0, W, W, P)
    np.testing.assert_allclose(x[:, 0], x[:, 1], rtol=1e-10)
    assert np.abs(dy.deterministic_migration(x[-1, :, 0], W)).max() < 1e-10


#extreme parameter ranges

@pytest.mark.parametrize("nu", [1e-6, 1e-3, 1.0, 20.0])
def test_extreme_migration_rates_run_and_stay_positive(nu):
    _, x, _ = run(nu, t_end=200.0)
    assert np.isfinite(x).all() and x.min() > 0


def test_strong_migration_locks_patches_quickly():
    t, _, dphi = run(20.0, t_end=50.0)
    assert np.abs(dphi[t > 10]).max() < 1e-3


def test_tiny_migration_shifts_phase_linearly():
    #weak coupling should perturb the uncoupled phase difference in proportion to nu
    _, _, dphi0 = run(0.0, t_end=100.0)
    dev = [np.abs(run(nu, t_end=100.0)[2] - dphi0).max() for nu in (1e-6, 1e-5)]
    assert dev[0] < 1e-2
    assert dev[1] / dev[0] == pytest.approx(10.0, rel=0.1)


#breaking parameters

def test_mu_at_or_above_a_is_rejected():
    with pytest.raises(ValueError):
        dy.equilibrium(dict(P, mu=P["a"]))


def test_large_maintenance_gives_no_cycle():
    #R* = 4 lies right of the hump at (K - b)/2 = 2, so the equilibrium is stable
    p = dict(P, mu=0.8)
    assert not dy.has_limit_cycle(p)
    zero = np.zeros((1, 1))
    _, x = dy.simulate([[3.0, 0.5]], 800.0, zero, zero, p)
    R_star, P_star = dy.equilibrium(p)
    np.testing.assert_allclose(x[-1, 0], [R_star, P_star], rtol=1e-3)


def test_main_rejects_non_cycling_parameters(monkeypatch):
    monkeypatch.setattr(two_patch, "PARAMS", dict(P, mu=0.8))
    with pytest.raises(ValueError):
        two_patch.main()


#inter-component dynamics

@pytest.mark.parametrize("nu", [0.01, 0.05, 0.5])
def test_migration_synchronizes_out_of_phase_patches(nu):
    _, _, dphi = run(nu, t_end=600.0)
    assert abs(dphi[0]) > 1.0
    assert np.abs(dphi[-200:]).max() < 0.05


def test_species_specific_rates_enter_separately():
    #prey-only migration must leave predator migration at zero
    state = np.array([[3.0, 1.0], [1.0, 2.0]])
    W = nw.migration_matrix(nw.two_patch_graph(0.4))
    d = dy.coupled_rhs(0.0, state.ravel(), W, np.zeros((2, 2)), P).reshape(2, 2)
    local = dy.local_rhs(state, P)
    np.testing.assert_allclose(d[:, 1], local[:, 1])
    np.testing.assert_allclose(d[:, 0] - local[:, 0], [0.4 * -2, 0.4 * 2])


#settling period before migration

def settled_run(nu, t_settle, t_end):
    """
    Runs coupled and uncoupled versions of the same settling experiment.

    Args:
        nu (float): The migration rate on each directed edge.
        t_settle (float): The time migration switches on.
        t_end (float): The simulation duration.

    Returns:
        tuple: The times, the coupled states, and the uncoupled states.

    Structure:
        Starts both runs from the same two cycle points and integrates them
        with the same output times.
    """
    y0 = dy.points_on_cycle(P, [0.0, 8.0])
    W = nw.migration_matrix(nw.two_patch_graph(nu))
    t, x = dy.simulate(y0, t_end, W, W, P, t_settle=t_settle)
    _, x0 = dy.simulate(y0, t_end, 0 * W, 0 * W, P)
    return t, x, x0


def test_no_exchange_before_settling():
    t, x, x0 = settled_run(0.5, 100.0, 200.0)
    early = t < 100.0
    np.testing.assert_allclose(x[early], x0[early], rtol=1e-6, atol=1e-9)
    assert np.abs(x[~early] - x0[~early]).max() > 0.1


@pytest.mark.parametrize("t_settle", [-1.0, 200.0, 300.0])
def test_invalid_settling_time_is_rejected(t_settle):
    W = np.zeros((2, 2))
    with pytest.raises(ValueError):
        dy.simulate(dy.points_on_cycle(P, [0.0, 8.0]), 200.0, W, W, P, t_settle=t_settle)


@pytest.mark.parametrize("t_settle", [1e-9, 199.9])
def test_settling_at_range_edges_runs(t_settle):
    t, x, _ = settled_run(0.5, t_settle, 200.0)
    assert x.shape == (len(t), 2, 2) and np.isfinite(x).all() and x.min() > 0


def test_phase_gap_holds_then_closes_after_settling():
    t, x, _ = settled_run(0.05, 200.0, 800.0)
    dphi = an.phase_difference(an.cycle_phase(x, P), 0, 1)
    #without exchange the gap keeps recurring; with exchange it closes
    assert np.abs(dphi[(t > 100) & (t < 200)]).max() > 1.0
    assert np.abs(dphi[t > 700]).max() < 0.05

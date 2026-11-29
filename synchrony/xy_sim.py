"""
Stochastic XY dynamics on a graph, and its observables.

Each node carries one community phase phi_i, measured in the frame that
co-rotates with the isolated predator-prey cycle. The phases obey the
overdamped Langevin equation

    dphi_i/dt = nu * sum_j A_ij sin(phi_j - phi_i) + xi_i(t),
    <xi_i(t) xi_j(t')> = 2 D_theta delta_ij delta(t - t'),

integrated with the Euler-Maruyama method. Its stationary distribution is
proportional to exp(beta_eff * sum_{i<j} A_ij cos(phi_i - phi_j)), with
effective inverse temperature beta_eff = nu / D_theta.

The integrator is compiled with Numba and reads the graph as CSR arrays.
"""
import numpy as np
from numba import njit

TWO_PI = 2.0 * np.pi


@njit(cache=True)
def _integrate_xy(phi, indptr, indices, nu, noise_amp, dt, n_steps, record_every,
                  snap_every, seed):
    """
    Runs the compiled Euler-Maruyama loop and records observables.

    Args:
        phi (np.ndarray): The initial phases, float64 of shape (n,). They are
            advanced in place and hold the final, unwrapped phases on return.
        indptr (np.ndarray): The CSR row pointers, int64 of shape (n + 1,).
        indices (np.ndarray): The CSR column indices, int64 of shape (2 * |E|,).
        nu (float): The coupling (migration) rate.
        noise_amp (float): The noise kick scale sqrt(2 * D_theta * dt).
        dt (float): The time step.
        n_steps (int): The number of steps.
        record_every (int): The steps between recorded observables.
        snap_every (int): The steps between phase snapshots.
        seed (int): The seed of Numba's internal generator, in [0, 2**32).

    Returns:
        tuple: r_hat and r_edge of shape (n_steps // record_every + 1,), and
            float32 snapshots of shape (n_steps // snap_every + 1, n) with
            phases wrapped to [0, 2 pi).

    Structure:
        Each step computes c_i = cos(phi_i) and s_i = sin(phi_i) once, then the
        neighbour sums C_i and S_i of c and s. The drift follows from
        sin(phi_j - phi_i) = s_j c_i - c_j s_i, so it is
        nu * (c_i S_i - s_i C_i), and only 2n trigonometric calls are needed.
        On record steps, r_hat is |sum_i (c_i, s_i)| / n, and R_edge is
        sum_i (c_i C_i + s_i S_i) / (2 |E|), since each edge appears twice in
        the CSR arrays. Each step ends with the drift plus a Gaussian kick.
    """
    np.random.seed(seed)
    n = phi.shape[0]
    n_directed = indptr[n] #2 |E|
    c = np.empty(n)
    s = np.empty(n)
    C = np.empty(n)
    S = np.empty(n)
    r_hat = np.empty(n_steps // record_every + 1)
    r_edge = np.empty(n_steps // record_every + 1)
    snaps = np.empty((n_steps // snap_every + 1, n), dtype=np.float32)
    for step in range(n_steps + 1):
        for i in range(n):
            c[i] = np.cos(phi[i])
            s[i] = np.sin(phi[i])
        for i in range(n):
            sum_c = 0.0
            sum_s = 0.0
            for idx in range(indptr[i], indptr[i + 1]):
                sum_c += c[indices[idx]]
                sum_s += s[indices[idx]]
            C[i] = sum_c
            S[i] = sum_s
        if step % record_every == 0:
            mean_c = 0.0
            mean_s = 0.0
            local = 0.0
            for i in range(n):
                mean_c += c[i]
                mean_s += s[i]
                local += c[i] * C[i] + s[i] * S[i]
            r_hat[step // record_every] = np.sqrt(mean_c**2 + mean_s**2) / n
            r_edge[step // record_every] = local / n_directed
        if step % snap_every == 0:
            for i in range(n):
                snaps[step // snap_every, i] = phi[i] - TWO_PI * np.floor(phi[i] / TWO_PI)
        if step == n_steps:
            break
        for i in range(n):
            phi[i] += dt * nu * (c[i] * S[i] - s[i] * C[i]) + noise_amp * np.random.standard_normal()
    return r_hat, r_edge, snaps


def random_phases(n, rng):
    """
    Draws independent initial phases, uniform on [0, 2 pi).

    Args:
        n (int): The number of nodes.
        rng (np.random.Generator): The random number generator.

    Returns:
        np.ndarray: The phases of shape (n,).

    Structure:
        Calls rng.uniform once.
    """
    return rng.uniform(0.0, TWO_PI, n)


def simulate_xy(indptr, indices, phi0, D_theta, t_max, dt=0.01, nu=1.0, record_dt=0.5,
                n_snaps=100, seed=0):
    """
    Integrates the stochastic XY model on a CSR graph.

    Args:
        indptr (np.ndarray): The CSR row pointers of shape (n + 1,).
        indices (np.ndarray): The CSR column indices of a symmetric adjacency.
        phi0 (np.ndarray): The initial phases of shape (n,). It is not modified.
        D_theta (float): The phase noise intensity. Zero gives deterministic dynamics.
        t_max (float): The duration.
        dt (float): The Euler-Maruyama time step.
        nu (float): The coupling (migration) rate.
        record_dt (float): The time between recorded r_hat and R_edge values.
            It is rounded to a whole number of steps, and at least one step.
        n_snaps (int): The approximate number of phase snapshots, at least 2.
        seed (int): The noise seed, in [0, 2**32).

    Returns:
        dict: t, r_hat and r_edge of equal length; t_snaps and float32
            phi_snapshots of shape (len(t_snaps), n), wrapped to [0, 2 pi); and
            phi_final, the unwrapped float64 phases at t_max.

    Raises:
        ValueError: If the inputs are inconsistent, or if dt * nu * max_degree
            >= 1. Since lambda_n <= 2 * max_degree, the bound keeps every linear
            mode of the Euler step stable near synchrony.

    Structure:
        Validates the inputs, converts times to step counts, and places
        snapshots on recorded steps. It then calls the compiled kernel on a
        float64 copy of phi0 and builds the time axes.
    """
    indptr = np.ascontiguousarray(indptr, dtype=np.int64)
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    phi = np.array(phi0, dtype=np.float64)
    n = indptr.size - 1
    if phi.shape != (n,):
        raise ValueError("phi0 must hold one phase per node.")
    if indices.size == 0 or indptr[-1] != indices.size or indices.min() < 0 or indices.max() >= n:
        raise ValueError("the CSR arrays must describe a graph with at least one edge.")
    if not (np.isfinite(D_theta) and D_theta >= 0):
        raise ValueError("D_theta must be finite and non-negative.")
    if not (np.isfinite(nu) and nu >= 0):
        raise ValueError("nu is a migration rate and must be finite and non-negative.")
    if not (0 < dt <= t_max and np.isfinite(t_max)):
        raise ValueError("dt and t_max must satisfy 0 < dt <= t_max.")
    if dt * nu * np.diff(indptr).max() >= 1.0:
        raise ValueError("dt * nu * max_degree must be below 1 for a stable Euler step.")
    if n_snaps < 2 or not 0 <= seed < 2**32:
        raise ValueError("need n_snaps >= 2 and 0 <= seed < 2**32.")

    n_steps = int(round(t_max / dt))
    record_every = max(1, int(round(record_dt / dt)))
    n_records = n_steps // record_every + 1
    snap_every = record_every * max(1, (n_records - 1) // (n_snaps - 1))
    r_hat, r_edge, snaps = _integrate_xy(phi, indptr, indices, float(nu),
                                         float(np.sqrt(2.0 * D_theta * dt)), float(dt),
                                         n_steps, record_every, snap_every, int(seed))
    return dict(t=np.arange(r_hat.size) * (record_every * dt), r_hat=r_hat, r_edge=r_edge,
                t_snaps=np.arange(snaps.shape[0]) * (snap_every * dt),
                phi_snapshots=snaps, phi_final=phi)


def order_parameter(phi):
    """
    Computes the global order parameter r_hat from phases.

    Args:
        phi (np.ndarray): The phases, with nodes along the last axis.

    Returns:
        np.ndarray: r_hat = |mean_i exp(i phi_i)| in [0, 1], one per leading index.

    Structure:
        Averages the unit vectors exp(i phi) over nodes and takes the modulus.
    """
    return np.abs(np.exp(1j * np.asarray(phi, dtype=float)).mean(axis=-1))


def edge_synchrony(phi, indptr, indices):
    """
    Computes the local edge synchrony R_edge from phases.

    Args:
        phi (np.ndarray): The phases, with nodes along the last axis.
        indptr (np.ndarray): The CSR row pointers.
        indices (np.ndarray): The CSR column indices of a symmetric adjacency.

    Returns:
        np.ndarray: R_edge = mean over edges of cos(phi_i - phi_j).

    Structure:
        Expands the CSR arrays into (source, neighbour) pairs and averages the
        cosines. Each undirected edge appears twice with the same cosine, so
        this equals the mean over undirected edges.
    """
    phi = np.asarray(phi, dtype=float)
    rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    return np.cos(phi[..., rows] - phi[..., indices]).mean(axis=-1)


def post_burn(x, burn_frac=0.5):
    """
    Drops the burn-in part of a recorded time series.

    Args:
        x (np.ndarray): The time series.
        burn_frac (float): The leading fraction to discard, in [0, 1).

    Returns:
        np.ndarray: The samples from index int(burn_frac * len(x)) onward.

    Raises:
        ValueError: If burn_frac is outside [0, 1).

    Structure:
        Converts the fraction to a start index and slices.
    """
    if not 0 <= burn_frac < 1:
        raise ValueError("burn_frac must lie in [0, 1).")
    x = np.asarray(x)
    return x[int(burn_frac * len(x)):]


def susceptibility(r_hat, n, burn_frac=0.5):
    """
    Computes the equilibrium susceptibility of the order parameter.

    Args:
        r_hat (np.ndarray): The recorded order parameter.
        n (int): The number of nodes.
        burn_frac (float): The leading fraction of samples to discard.

    Returns:
        float: chi = n * (<r_hat^2> - <r_hat>^2) over the post-burn-in samples.

    Structure:
        Takes the population variance of the post-burn-in samples and scales it by n.
    """
    return float(n * post_burn(r_hat, burn_frac).var())


def sync_time(t, r_hat, threshold=0.8, window=0.0):
    """
    Finds the first time r_hat reaches a threshold and stays there.

    Args:
        t (np.ndarray): The recorded times.
        r_hat (np.ndarray): The recorded order parameter.
        threshold (float): The synchrony threshold.
        window (float): How long r_hat must stay at or above the threshold.

    Returns:
        float: The synchronization time tau_sync, or NaN if never reached.

    Structure:
        Finds runs of consecutive samples with r_hat >= threshold. The first
        run whose last sample is at least `window` after its first gives
        tau_sync as its start time. A run cut off by the end of the record
        counts only if it already spans the window, so a late crossing that
        cannot be confirmed gives NaN. Dips between samples are not seen.
    """
    t = np.asarray(t, dtype=float)
    above = np.concatenate(([0], (np.asarray(r_hat) >= threshold).astype(int), [0]))
    edges = np.flatnonzero(np.diff(above))
    starts, lasts = edges[::2], edges[1::2] - 1
    ok = t[lasts] - t[starts] >= window
    return float(t[starts[ok][0]]) if ok.any() else np.nan

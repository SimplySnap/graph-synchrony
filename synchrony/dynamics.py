"""
Rosenzweig-MacArthur dynamics with migration between patches.

The state has shape (n_patches, 2), with columns [R, P]. It is flattened only
when passed to solve_ivp.
"""
import numpy as np
from scipy.integrate import solve_ivp

SOLVER = dict(method="DOP853", rtol=1e-9, atol=1e-12) #diffeq solver


def consumption(R, a, b):
    """
    Computes the Holling type II consumption per predator per unit time.

    Args:
        R (np.ndarray): The resource abundance in each patch.
        a (float): The maximum consumption per predator per unit time.
        b (float): The half-saturation resource abundance.

    Returns:
        np.ndarray: The consumption C(R) = a * R / (b + R) in each patch.

    Structure:
        Evaluates the saturating formula elementwise.
    """
    return a * R / (b + R)


def local_rhs(state, p):
    """
    Computes the local RMA dynamics in every patch, without migration.

    Args:
        state (np.ndarray): The state of shape (n_patches, 2), columns [R, P].
        p (dict): The local parameters r, K, a, b, e and mu.

    Returns:
        np.ndarray: The time derivatives, with the same shape as state.

    Structure:
        Evaluates consumption once, then applies logistic resource growth
        minus predation, and predator growth from consumption above maintenance.
    """
    R, P = state[:, 0], state[:, 1]
    C = consumption(R, p["a"], p["b"])
    dR = p["r"] * R * (1 - R / p["K"]) - C * P
    dP = p["e"] * (C - p["mu"]) * P
    return np.column_stack([dR, dP])


def deterministic_migration(x, W):
    """
    Computes the deterministic net migration of one species into each patch.

    Abundances are treated as continuous, and rates are fixed. There is no
    randomness, so the same inputs always give the same flow.

    Args:
        x (np.ndarray): The abundance of one species in each patch.
        W (np.ndarray): The migration matrix, with W[i, j] the rate from i to j.

    Returns:
        np.ndarray: The immigration minus emigration in each patch. The
            entries sum to zero, so migration alone conserves individuals.

    Structure:
        Immigration is W.T @ x; emigration is each patch's total outgoing rate
        times its own abundance.
    """
    return W.T @ x - W.sum(axis=1) * x


def coupled_rhs(t, y, W_R, W_P, p):
    """
    Computes the full right-hand side for solve_ivp.

    Args:
        t (float): The current time. It is unused because the system is autonomous.
        y (np.ndarray): The flattened state of length 2 * n_patches.
        W_R (np.ndarray): The resource migration matrix.
        W_P (np.ndarray): The predator migration matrix.
        p (dict): The local parameters.

    Returns:
        np.ndarray: The flattened time derivatives.

    Structure:
        Reshapes to (n_patches, 2), adds each species' migration to the local
        dynamics, and flattens the result. Separate matrices allow
        species-specific rates later.
    """
    state = y.reshape(-1, 2)
    d = local_rhs(state, p)
    d[:, 0] += deterministic_migration(state[:, 0], W_R)
    d[:, 1] += deterministic_migration(state[:, 1], W_P)
    return d.ravel()


def equilibrium(p):
    """
    Computes the coexistence equilibrium of one isolated patch.

    Args:
        p (dict): The local parameters.

    Returns:
        tuple: The equilibrium (R_star, P_star).

    Raises:
        ValueError: If mu >= a, since predators can then never meet maintenance.

    Structure:
        Solves C(R*) = mu for R*, then sets dR/dt = 0 to find P*.
    """
    if p["mu"] >= p["a"]:
        raise ValueError("mu must be below a for predators to persist.")
    R_star = p["b"] * p["mu"] / (p["a"] - p["mu"])
    P_star = p["r"] * (1 - R_star / p["K"]) * (p["b"] + R_star) / p["a"]
    return R_star, P_star


def has_limit_cycle(p):
    """
    Checks whether an isolated patch has an attracting limit cycle.

    Args:
        p (dict): The local parameters.

    Returns:
        bool: True when the equilibrium lies left of the prey-isocline hump,
            which is the RMA Hopf condition R* < (K - b) / 2.

    Structure:
        Computes R* and compares it with the hump position.
    """
    R_star, _ = equilibrium(p)
    return R_star < (p["K"] - p["b"]) / 2


def _integrate(y0, t0, t1, times, W_R, W_P, p):
    """
    Integrates the system over one interval with fixed migration matrices.

    Args:
        y0 (np.ndarray): The flattened state at time t0.
        t0 (float): The start time.
        t1 (float): The end time.
        times (np.ndarray): The sorted output times, all within [t0, t1].
        W_R (np.ndarray): The resource migration matrix.
        W_P (np.ndarray): The predator migration matrix.
        p (dict): The local parameters.

    Returns:
        tuple: The states at the output times, of shape (len(times), 2 * n_patches),
            and the flattened state at t1.

    Raises:
        RuntimeError: If the solver fails.

    Structure:
        Appends t1 to the output times, unless already present, so the end
        state is exact. Then calls solve_ivp and splits off the end state.
    """
    t_eval = times if len(times) and times[-1] == t1 else np.append(times, t1)
    sol = solve_ivp(coupled_rhs, (t0, t1), y0, t_eval=t_eval,
                    args=(W_R, W_P, p), **SOLVER)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:, :len(times)].T, sol.y[:, -1]


def simulate(y0, t_end, W_R, W_P, p, t_settle=0.0, n_points=4000):
    """
    Integrates the coupled system, with migration switched on at t_settle.

    Args:
        y0 (np.ndarray): The initial state of shape (n_patches, 2).
        t_end (float): The final time.
        W_R (np.ndarray): The resource migration matrix.
        W_P (np.ndarray): The predator migration matrix.
        p (dict): The local parameters.
        t_settle (float): The time before which patches evolve in isolation,
            so each can settle onto its own cycle. Defaults to 0, meaning
            migration acts from the start.
        n_points (int): The number of output times.

    Returns:
        tuple: The times of shape (n_points,) and states of shape
            (n_points, n_patches, 2).

    Raises:
        ValueError: If t_settle is not in [0, t_end).
        RuntimeError: If the solver fails.

    Structure:
        Runs an isolated stage on [0, t_settle] with zero migration, then a
        coupled stage on [t_settle, t_end] from the handed-over state. Two
        separate solver calls avoid a jump in the right-hand side, which
        would degrade the adaptive step control.
    """
    if not 0 <= t_settle < t_end:
        raise ValueError("t_settle must satisfy 0 <= t_settle < t_end.")
    y0 = np.asarray(y0, dtype=float)
    t = np.linspace(0, t_end, n_points)
    early = t < t_settle
    y_mid, parts = y0.ravel(), []
    if t_settle > 0:
        zero = np.zeros_like(W_R)
        x_early, y_mid = _integrate(y_mid, 0.0, t_settle, t[early], zero, zero, p)
        parts.append(x_early)
    x_late, _ = _integrate(y_mid, t_settle, t_end, t[~early], W_R, W_P, p)
    parts.append(x_late)
    return t, np.vstack(parts).reshape(n_points, *y0.shape)


def points_on_cycle(p, offsets, t_transient=500.0):
    """
    Samples points on the isolated limit cycle at chosen time offsets.

    Args:
        p (dict): The local parameters.
        offsets (list): The times after the transient at which to sample.
        t_transient (float): The time allowed to reach the cycle.

    Returns:
        np.ndarray: The states of shape (len(offsets), 2), one per offset.

    Structure:
        Integrates one isolated patch from a point near equilibrium, discards
        the transient, and reads the state at each offset. Offsets are sorted
        and de-duplicated for the solver, then mapped back to input order.
    """
    R_star, P_star = equilibrium(p)
    zero = np.zeros((1, 1))
    t_eval, order = np.unique(t_transient + np.asarray(offsets, dtype=float),
                              return_inverse=True)
    sol = solve_ivp(coupled_rhs, (0, t_eval.max()), [1.1 * R_star, P_star],
                    t_eval=t_eval, args=(zero, zero, p), **SOLVER)
    return sol.y.T[order]

"""
Two-patch Rosenzweig-MacArthur predator-prey experiment.

Two identical habitat patches are joined by a pair of opposite directed
migration edges. Each isolated patch sits on an attracting limit cycle. The
patches start at different points on that cycle, and we track how migration
changes their relative timing.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.integrate import solve_ivp

#default local parameters; R* = 1 < (K - b)/2 = 2, so each patch has a limit cycle
PARAMS = dict(r=1.0, K=5.0, a=1.0, b=1.0, e=0.5, mu=0.5)
SOLVER = dict(method="DOP853", rtol=1e-9, atol=1e-12)


def build_graph(nu):
    """
    Builds the two-patch migration graph.

    Args:
        nu (float): The per-individual migration rate on each directed edge.

    Returns:
        nx.DiGraph: A graph with nodes 0 and 1 and edges 0->1 and 1->0, each
            carrying the rate as the edge attribute "nu".

    Structure:
        Creates an empty directed graph and adds both edges with equal weight.
    """
    graph = nx.DiGraph()
    graph.add_edge(0, 1, nu=nu)
    graph.add_edge(1, 0, nu=nu)
    return graph


def migration_matrix(graph, nodes=None):
    """
    Converts a migration graph into a weighted adjacency matrix.

    Args:
        graph (nx.DiGraph): The graph whose edges carry the attribute "nu".
        nodes (list, optional): The node order for rows and columns. Defaults
            to the sorted node list.

    Returns:
        np.ndarray: The matrix W with W[i, j] equal to the rate from patch i
            to patch j.

    Structure:
        Fixes an explicit node order, then calls NetworkX once. This keeps
        graph traversal out of the right-hand side.
    """
    nodes = sorted(graph.nodes) if nodes is None else nodes
    return nx.to_numpy_array(graph, nodelist=nodes, weight="nu")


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


def migration(x, W):
    """
    Computes the net migration of one species into each patch.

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
    d[:, 0] += migration(state[:, 0], W_R)
    d[:, 1] += migration(state[:, 1], W_P)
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


def cycle_phase(state, p):
    """
    Computes a geometric community phase for each patch.

    Args:
        state (np.ndarray): The states of shape (..., n_patches, 2).
        p (dict): The local parameters.

    Returns:
        np.ndarray: The angle of (R, P) around the equilibrium, in radians.

    Structure:
        Takes atan2 of the predator and resource offsets from equilibrium.
        This is one phase per community, not per species. It is an angle, not
        the asymptotic phase, so it advances unevenly along the cycle.
    """
    R_star, P_star = equilibrium(p)
    return np.arctan2(state[..., 1] - P_star, state[..., 0] - R_star)


def simulate(y0, t_end, W_R, W_P, p, n_points=4000):
    """
    Integrates the coupled system.

    Args:
        y0 (np.ndarray): The initial state of shape (n_patches, 2).
        t_end (float): The final time.
        W_R (np.ndarray): The resource migration matrix.
        W_P (np.ndarray): The predator migration matrix.
        p (dict): The local parameters.
        n_points (int): The number of output times.

    Returns:
        tuple: The times of shape (n_points,) and states of shape
            (n_points, n_patches, 2).

    Raises:
        RuntimeError: If the solver fails.

    Structure:
        Flattens the state, calls solve_ivp with tight tolerances, and
        reshapes the output.
    """
    y0 = np.asarray(y0, dtype=float)
    t_eval = np.linspace(0, t_end, n_points)
    sol = solve_ivp(coupled_rhs, (0, t_end), y0.ravel(), t_eval=t_eval,
                    args=(W_R, W_P, p), **SOLVER)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y.T.reshape(len(sol.t), *y0.shape)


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
        the transient, and reads the state at each offset.
    """
    R_star, P_star = equilibrium(p)
    zero = np.zeros((1, 1))
    t_eval = t_transient + np.asarray(offsets, dtype=float)
    sol = solve_ivp(coupled_rhs, (0, t_eval.max()), [1.1 * R_star, P_star],
                    t_eval=t_eval, args=(zero, zero, p), **SOLVER)
    return sol.y.T


def main(nu=0.05, t_end=400.0):
    """
    Runs the basic two-patch experiment and saves a figure.

    Args:
        nu (float): The migration rate on each directed edge.
        t_end (float): The simulation duration.

    Returns:
        None

    Structure:
        Checks for a limit cycle, builds the graph and matrix, starts the
        patches at different points on the cycle, integrates, and plots
        abundances and the wrapped phase difference.
    """
    p = PARAMS
    if not has_limit_cycle(p):
        raise ValueError("parameters do not give an attracting limit cycle.")
    W = migration_matrix(build_graph(nu))
    y0 = points_on_cycle(p, offsets=[0.0, 8.0])
    t, x = simulate(y0, t_end, W, W, p)

    phase = cycle_phase(x, p)
    dphi = np.angle(np.exp(1j * (phase[:, 1] - phase[:, 0])))

    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for i in range(2):
        axes[0].plot(t, x[:, i, 0], label=f"patch {i}")
        axes[1].plot(t, x[:, i, 1], label=f"patch {i}")
    axes[2].plot(t, dphi, "k")
    axes[0].set_ylabel("R")
    axes[1].set_ylabel("P")
    axes[2].set_ylabel("phase difference")
    axes[2].set_xlabel("time")
    axes[0].legend()
    axes[0].set_title(f"two-patch RMA, nu = {nu}")
    fig.tight_layout()

    out = Path(__file__).resolve().parents[1] / "graphs" / "two_patch.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

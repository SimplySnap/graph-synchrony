"""
Two-patch Rosenzweig-MacArthur predator-prey experiment.

Two identical habitat patches are joined by a pair of opposite directed
migration edges. Each isolated patch sits on an attracting limit cycle. The
patches start at different points on that cycle, and we track how migration
changes their relative timing.

Run from the project root with: python -m experiments.two_patch
"""
from synchrony.analysis import cycle_phase, phase_difference, plot_timeseries
from synchrony.dynamics import has_limit_cycle, points_on_cycle, simulate
from synchrony.network import migration_matrix, two_patch_graph

#default local parameters; R* = 1 < (K - b)/2 = 2, so each patch has a limit cycle
PARAMS = dict(r=1.0, K=5.0, a=1.0, b=1.0, e=0.5, mu=0.5) #parameters


def main(nu=0.05, t_settle=100.0, t_end=500.0):
    """
    Runs the basic two-patch experiment and saves a figure.

    Args:
        nu (float): The migration rate on each directed edge.
        t_settle (float): The time migration switches on. Before it, the
            patches evolve in isolation.
        t_end (float): The simulation duration.

    Returns:
        None

    Structure:
        Checks for a limit cycle, builds the graph and matrix, starts the
        patches at different points on the cycle, integrates with migration
        off until t_settle, and plots abundances and the wrapped phase
        difference.
    """
    p = PARAMS
    if not has_limit_cycle(p):
        raise ValueError("parameters do not give an attracting limit cycle.")
        #We need to figure out how to handle limit cycles, as what happens if none?
    
    W = migration_matrix(two_patch_graph(nu)) #graph to matrix
    y0 = points_on_cycle(p, offsets=[0.0, 8.0]) #offsets one patch by 8 time units
    #note we can make this initialization stochastic by sampling around the cycle
    t, x = simulate(y0, t_end, W, W, p, t_settle=t_settle) #no migration before t_settle
    dphi = phase_difference(cycle_phase(x, p), 0, 1)
    out = plot_timeseries(t, x, dphi, f"two-patch RMA, nu = {nu}", "two_patch.png",
                          t_settle=t_settle)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

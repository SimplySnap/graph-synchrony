"""
Reusable code for predator-prey synchrony on habitat networks.

Modules:
    network: Builds RMA migration graphs and converts them to matrices.
    dynamics: Defines the local RMA model, migration, and integration.
    analysis: Computes RMA phase diagnostics and plots results.
    graphs: Builds, describes and stores the undirected graph ensemble as CSR arrays.
    xy_sim: Integrates the stochastic XY model with Numba and computes its observables.
    visualize: Plots order-parameter curves and animates node phases.
"""

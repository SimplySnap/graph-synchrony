"""
Habitat-network construction.

Nodes are habitat patches. Directed edges are movement routes, each carrying
its per-individual migration rate as the edge attribute "nu".
"""
import networkx as nx


def two_patch_graph(nu):
    """
    Builds the symmetric two-patch migration graph.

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

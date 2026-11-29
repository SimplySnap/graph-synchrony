"""
Graph ensemble for the stochastic XY experiments.

Each graph is a connected, undirected, simple graph on n habitat patches. An
undirected edge stands for a pair of opposite movement routes with equal rate,
so the adjacency matrix A is symmetric. Graphs are stored as CSR arrays
(indptr, indices) so that the simulator never touches NetworkX objects.

Notation: n is the number of nodes and num_edges is |E|. We avoid m for the
edge count, since m is an RMA parameter, and N, which is reserved for system size.
Node order is always sorted(G.nodes).
"""
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
GRAPH_DIR = DATA_DIR / "graphs"

N_NODES = 512 #nodes per ensemble graph
MEAN_DEGREE = 4 #target <k>, so the target |E| is 2n = 1024
BASE_SEED = 1000 #each graph uses seed BASE_SEED + graph_id
SBM_BLOCKS = (4, 8) #equal blocks per stochastic block model
SBM_FRAC_INTER = (0.01, 0.05, 0.2) #fraction of edges between blocks, sparse to moderate
WS_P = np.geomspace(1e-3, 1.0, 16)[:15] #16-value grid; p = 1 is dropped to give 15 graphs
N_RGG = 8 #random geometric graphs, one per seed
SPECTRAL_FIT_FRAC = 0.1 #d_s is fitted on the lowest 10% of nonzero laplacian eigenvalues
GAP_K_MAX = 16 #largest k in the low-mode gap max lambda_{k+1} / lambda_k


def ensemble_specs(n=N_NODES):
    """
    Lists the specifications of the 32-graph ensemble in a fixed order.

    Args:
        n (int): The number of nodes in every graph.

    Returns:
        list: One dict per graph with keys graph_id, family, params, seed and n.
            The order is 6 SBM, 2 Barabasi-Albert, 15 Watts-Strogatz, 1 ring
            and 8 random geometric graphs, giving ids 0 to 31.

    Structure:
        Builds a list of (family, params) pairs, then numbers them and attaches
        the deterministic seed BASE_SEED + graph_id.
    """
    num_edges = n * MEAN_DEGREE // 2
    families = [("sbm", dict(n_blocks=b, frac_inter=f, num_edges=num_edges))
                for b in SBM_BLOCKS for f in SBM_FRAC_INTER]
    families += [("ba", dict(m_ba=2))] * 2
    families += [("ws", dict(k=4, p=float(p))) for p in WS_P]
    families += [("ring", {})]
    families += [("rgg", dict(target_edges=num_edges))] * N_RGG
    return [dict(graph_id=i, family=f, params=dict(p), seed=BASE_SEED + i, n=n)
            for i, (f, p) in enumerate(families)]


def _random_tree_edges(nodes, rng):
    """
    Draws the edges of a random recursive tree on the given nodes.

    Args:
        nodes (np.ndarray): The nodes to span.
        rng (np.random.Generator): The random number generator.

    Returns:
        list: The len(nodes) - 1 tree edges as pairs of ints.

    Structure:
        Shuffles the nodes, then joins each node to a uniformly chosen earlier
        node in the shuffled order.
    """
    order = rng.permutation(nodes)
    return [(int(order[i]), int(order[rng.integers(i)])) for i in range(1, len(order))]


def _add_random_edges(G, count, draw):
    """
    Adds a fixed number of new, distinct edges by rejection sampling.

    Args:
        G (nx.Graph): The graph to extend in place.
        count (int): The number of new edges to add.
        draw (callable): Returns a candidate pair (u, v) on each call.

    Returns:
        None

    Structure:
        Draws candidate pairs and keeps each one that is neither a self-loop
        nor an existing edge, until count edges have been added.
    """
    added = 0
    while added < count:
        u, v = draw()
        if u != v and not G.has_edge(u, v):
            G.add_edge(int(u), int(v))
            added += 1


def connected_sbm(n, n_blocks, frac_inter, num_edges, rng):
    """
    Builds a connected stochastic block model with an exact edge count.

    Args:
        n (int): The number of nodes.
        n_blocks (int): The number of equal, contiguous blocks.
        frac_inter (float): The fraction of edges that join different blocks.
        num_edges (int): The exact number of edges |E|.
        rng (np.random.Generator): The random number generator.

    Returns:
        nx.Graph: A connected graph on nodes 0..n-1, where block b holds nodes
            b * n / n_blocks to (b + 1) * n / n_blocks - 1.

    Raises:
        ValueError: If n is not divisible by n_blocks, or if the edge counts
            cannot give connected blocks joined into one component.

    Structure:
        At mean degree 4, independent random edges almost always leave isolated
        nodes. Therefore each block first gets a random spanning tree, and a
        random tree of inter-block edges joins the blocks. Uniformly random
        intra-block and inter-block edges are then added until each count is met.
    """
    if n % n_blocks:
        raise ValueError("n must be divisible by n_blocks.")
    size = n // n_blocks
    num_inter = int(round(frac_inter * num_edges))
    intra = np.full(n_blocks, (num_edges - num_inter) // n_blocks)
    intra[:(num_edges - num_inter) % n_blocks] += 1
    if (num_inter < n_blocks - 1 or num_inter > size**2 * n_blocks * (n_blocks - 1) // 2
            or intra.min() < size - 1 or intra.max() > size * (size - 1) // 2):
        raise ValueError("edge counts cannot give connected blocks in one component.")

    G = nx.Graph()
    G.add_nodes_from(range(n))
    blocks = np.arange(n).reshape(n_blocks, size)
    for b in range(n_blocks):
        G.add_edges_from(_random_tree_edges(blocks[b], rng))
        _add_random_edges(G, intra[b] - (size - 1),
                          lambda b=b: rng.choice(blocks[b], 2, replace=False))
    for a, b in _random_tree_edges(np.arange(n_blocks), rng):
        G.add_edge(int(rng.choice(blocks[a])), int(rng.choice(blocks[b])))
    #equal block sizes make this uniform over all inter-block pairs
    _add_random_edges(G, num_inter - (n_blocks - 1), lambda: blocks[
        rng.choice(n_blocks, 2, replace=False), rng.integers(size, size=2)])
    return G


def connected_rgg(n, target_edges, rng):
    """
    Builds a connected 2D random geometric graph in the unit square.

    Args:
        n (int): The number of nodes.
        target_edges (int): The edge count to reach if connectivity allows.
        rng (np.random.Generator): The random number generator.

    Returns:
        tuple: The graph, the positions of shape (n, 2), the radius used, and
            the connectivity radius.

    Raises:
        ValueError: If target_edges is not between 1 and the number of node pairs.

    Structure:
        Draws uniform positions. For fixed positions, the smallest radius that
        connects the graph is the longest edge of the Euclidean minimum
        spanning tree, so it is exact and needs no search. The radius used is
        the larger of that value and the target_edges-th smallest pairwise
        distance. Therefore |E| exceeds the target only as far as connectivity
        requires. Nodes closer than the radius, inclusive, are joined.
    """
    if not 1 <= target_edges <= n * (n - 1) // 2:
        raise ValueError("target_edges must lie between 1 and the number of node pairs.")
    pos = rng.random((n, 2))
    dist = pdist(pos)
    radius_connect = float(minimum_spanning_tree(squareform(dist)).max())
    radius = max(radius_connect, float(np.sort(dist)[target_edges - 1]))
    i, j = np.triu_indices(n, 1) #same pair order as pdist
    keep = dist <= radius
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(zip(i[keep].tolist(), j[keep].tolist()))
    return G, pos, radius, radius_connect


def build_graph(spec):
    """
    Builds one ensemble graph from its specification.

    Args:
        spec (dict): A specification from ensemble_specs.

    Returns:
        tuple: The graph, its intrinsic positions of shape (n, 2) or None, and
            the full parameter dict, including derived values such as the RGG radius.

    Raises:
        ValueError: If the family is unknown.
        RuntimeError: If the built graph is not connected.

    Structure:
        Seeds a NumPy generator from spec["seed"], dispatches on the family,
        and checks connectivity before returning.
    """
    family, params, n, seed = spec["family"], dict(spec["params"]), spec["n"], spec["seed"]
    rng = np.random.default_rng(seed)
    pos = None
    if family == "sbm":
        G = connected_sbm(n, params["n_blocks"], params["frac_inter"], params["num_edges"], rng)
    elif family == "ba":
        G = nx.barabasi_albert_graph(n, params["m_ba"], seed=seed)
    elif family == "ws":
        G = nx.connected_watts_strogatz_graph(n, params["k"], params["p"], tries=100, seed=seed)
    elif family == "ring":
        G = nx.cycle_graph(n)
    elif family == "rgg":
        G, pos, params["radius"], params["radius_connect"] = connected_rgg(
            n, params["target_edges"], rng)
    else:
        raise ValueError(f"unknown graph family: {family}")
    if not nx.is_connected(G):
        raise RuntimeError(f"graph {spec['graph_id']} is not connected.")
    return G, pos, params


def default_layout(G, family="", seed=0):
    """
    Computes 2D node positions for plotting.

    Args:
        G (nx.Graph): The graph.
        family (str): The graph family. Ring and Watts-Strogatz graphs get a
            circular layout.
        seed (int): The seed for the spring layout.

    Returns:
        np.ndarray: The positions of shape (n, 2), in sorted node order.

    Structure:
        Places ring-like graphs on a circle, which shows their natural cyclic
        order, and uses a seeded spring layout for every other graph.
    """
    if family in ("ring", "ws"):
        pos = nx.circular_layout(G)
    else:
        pos = nx.spring_layout(G, seed=seed)
    return np.array([pos[v] for v in sorted(G.nodes)])


def to_csr(G):
    """
    Converts a graph to CSR adjacency arrays.

    Args:
        G (nx.Graph): The undirected graph.

    Returns:
        tuple: indptr of shape (n + 1,) and indices of shape (2 * |E|,), both
            int64. The neighbours of node i are indices[indptr[i]:indptr[i + 1]].

    Structure:
        Fixes the node order as sorted(G.nodes), calls NetworkX once to build a
        SciPy CSR matrix, and sorts the column indices within each row.
    """
    A = nx.to_scipy_sparse_array(G, nodelist=sorted(G.nodes), format="csr")
    A.sort_indices()
    return A.indptr.astype(np.int64), A.indices.astype(np.int64)


def from_csr(indptr, indices):
    """
    Rebuilds an undirected NetworkX graph from CSR arrays.

    Args:
        indptr (np.ndarray): The CSR row pointers of shape (n + 1,).
        indices (np.ndarray): The CSR column indices.

    Returns:
        nx.Graph: The graph on nodes 0..n-1.

    Structure:
        Expands the row pointers into one source node per stored entry and
        adds every (source, neighbour) pair as an edge.
    """
    n = len(indptr) - 1
    rows = np.repeat(np.arange(n), np.diff(indptr))
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(zip(rows.tolist(), np.asarray(indices).tolist()))
    return G


def laplacian_spectrum(G):
    """
    Computes the eigenvalues of the graph Laplacian L = D - A.

    Args:
        G (nx.Graph): The graph.

    Returns:
        np.ndarray: The n eigenvalues in ascending order.

    Structure:
        Builds the dense Laplacian in sorted node order and calls eigvalsh,
        which is exact and fast for symmetric matrices of a few thousand rows.
    """
    L = nx.laplacian_matrix(G, nodelist=sorted(G.nodes)).toarray().astype(float)
    return np.linalg.eigvalsh(L)


def spectral_dimension(eigvals, fit_frac=SPECTRAL_FIT_FRAC):
    """
    Estimates the spectral dimension d_s from the low end of the Laplacian spectrum.

    The density of states scales as rho(lambda) ~ lambda^(d_s/2 - 1), so the
    cumulative count of eigenvalues up to lambda scales as lambda^(d_s/2).

    Args:
        eigvals (np.ndarray): All n Laplacian eigenvalues of a connected graph.
        fit_frac (float): The fraction of the n - 1 nonzero eigenvalues to fit.

    Returns:
        float: The estimate of d_s, or NaN if fewer than 3 points are available.

    Raises:
        ValueError: If a fitted eigenvalue is not positive, which means the
            graph is disconnected.

    Structure:
        Sorts the eigenvalues and drops the zero mode. The j-th smallest
        nonzero eigenvalue lambda_j gets rank j, which equals its cumulative
        count when eigenvalues are distinct. A least-squares line is fitted to
        log j against log lambda_j for j = 1, ..., floor(fit_frac * (n - 1)),
        and d_s is twice its slope. For n = 512 and fit_frac = 0.1, the fit
        uses j = 1 to 51. Paired modes raise the estimate slightly (1.07 for a
        512-ring). Expander-like graphs have no low-lambda power law, so their
        estimate is large and only indicative.
    """
    lam = np.sort(np.asarray(eigvals, dtype=float))[1:]
    n_fit = int(fit_frac * lam.size)
    if n_fit < 3:
        return np.nan
    if lam[0] <= 1e-9:
        raise ValueError("the graph must be connected to fit d_s.")
    slope = np.polyfit(np.log(lam[:n_fit]), np.log(np.arange(1, n_fit + 1)), 1)[0]
    return float(2.0 * slope)


def graph_metrics(G, eigvals=None):
    """
    Computes the structural and spectral descriptors saved in the metadata.

    Args:
        G (nx.Graph): A connected graph.
        eigvals (np.ndarray, optional): Its Laplacian eigenvalues, if already
            computed.

    Returns:
        dict: n, num_edges, mean_degree, max_degree, diameter, spectral_dim,
            clustering, triangle_count, eigenratio_global, lambda_2,
            spectral_gap and gap_index.

    Raises:
        ValueError: If G is not connected.

    Structure:
        Computes degree, distance and clustering statistics with NetworkX. It
        then sorts the spectrum, lambda_1 = 0 <= lambda_2 <= ... <= lambda_n,
        and reads off the eigenratio lambda_n / lambda_2, the largest low-mode
        gap max_{2 <= k <= 16} lambda_{k+1} / lambda_k with its index k, and
        the spectral dimension. A large gap at index k can signal k weakly
        linked modules. However, ring-like graphs give ratios near 4 from
        paired modes with lambda_k ~ k^2, so the gap indicates modules only in
        graphs without such low-dimensional structure.
    """
    if not nx.is_connected(G):
        raise ValueError("the graph must be connected.")
    lam = np.sort(laplacian_spectrum(G) if eigvals is None else np.asarray(eigvals, float))
    n, num_edges = G.number_of_nodes(), G.number_of_edges()
    k_top = min(GAP_K_MAX, n - 1)
    gaps = lam[2:k_top + 1] / lam[1:k_top] #lambda_{k+1} / lambda_k for k = 2..k_top
    return dict(
        n=n,
        num_edges=num_edges,
        mean_degree=2 * num_edges / n,
        max_degree=max(d for _, d in G.degree()),
        diameter=nx.diameter(G),
        spectral_dim=spectral_dimension(lam),
        clustering=nx.average_clustering(G),
        triangle_count=sum(nx.triangles(G).values()) // 3,
        eigenratio_global=float(lam[-1] / lam[1]),
        lambda_2=float(lam[1]),
        spectral_gap=float(gaps.max()) if gaps.size else np.nan,
        gap_index=int(np.argmax(gaps)) + 2 if gaps.size else -1,
    )


def save_graph(path, G, pos=None, eigvals=None, **info):
    """
    Saves a graph as CSR arrays in a compressed .npz file.

    Args:
        path (str or Path): The output file.
        G (nx.Graph): The graph.
        pos (np.ndarray, optional): Layout positions of shape (n, 2).
        eigvals (np.ndarray, optional): The Laplacian eigenvalues.
        **info: Scalar metadata, such as graph_id, family and params_json.

    Returns:
        None

    Structure:
        Converts the graph to CSR once and writes indptr, indices, n, the
        metadata and any optional arrays. Absent optional arrays are left out.
    """
    indptr, indices = to_csr(G)
    arrays = dict(indptr=indptr, indices=indices, n=G.number_of_nodes(), **info)
    if pos is not None:
        arrays["pos"] = np.asarray(pos, dtype=float)
    if eigvals is not None:
        arrays["laplacian_eigvals"] = np.asarray(eigvals, dtype=float)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_npz(path):
    """
    Loads a graph or run .npz file into a plain dict.

    Args:
        path (str or Path): The file to read.

    Returns:
        dict: The stored arrays. Zero-dimensional entries become Python scalars.

    Structure:
        Reads every array without pickling, then unwraps 0-d arrays with item().
    """
    with np.load(path) as f:
        data = {k: f[k] for k in f.files}
    return {k: v.item() if v.ndim == 0 else v for k, v in data.items()}

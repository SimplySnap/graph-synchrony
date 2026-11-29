"""
Tests for the graph ensemble, its CSR storage and its descriptors.

They cover the 32-graph ensemble, CSR conversion and file round trips,
extreme and breaking generator parameters, and the agreement between the
generators and the spectral diagnostics. Expected spectral values were
calibrated with a standalone re-implementation of the documented procedures.
"""
import networkx as nx
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform

from synchrony import graphs as gr


@pytest.fixture(scope="module")
def ensemble():
    """
    Builds the 32-graph ensemble once for the whole module.

    Returns:
        list: One (spec, G, pos, params) tuple per graph, in graph_id order.

    Structure:
        Calls build_graph on every specification from ensemble_specs. No
        layouts are computed, so only RGG graphs carry positions.
    """
    return [(spec, *gr.build_graph(spec)) for spec in gr.ensemble_specs()]


def edge_set(G):
    """
    Collects the edges of an undirected graph in a canonical form.

    Args:
        G (nx.Graph): The graph.

    Returns:
        set: Each edge as a (smaller, larger) pair of node labels.

    Structure:
        Sorts the two end nodes of every edge and gathers the pairs in a set.
    """
    return {tuple(sorted(e)) for e in G.edges()}


def csr_to_dense(indptr, indices):
    """
    Expands CSR adjacency arrays into a dense matrix that counts repeated entries.

    Args:
        indptr (np.ndarray): The CSR row pointers of shape (n + 1,).
        indices (np.ndarray): The CSR column indices.

    Returns:
        np.ndarray: The (n, n) matrix whose entry (i, j) counts how often j
            appears in row i.

    Structure:
        Repeats each row index by its row length and accumulates ones with
        np.add.at, so a duplicated neighbour shows up as a value above 1.
    """
    n = len(indptr) - 1
    A = np.zeros((n, n))
    np.add.at(A, (np.repeat(np.arange(n), np.diff(indptr)), indices), 1.0)
    return A


def shuffled_graph():
    """
    Builds a small graph whose insertion order differs from its sorted node order.

    Returns:
        nx.Graph: A graph on 31 nodes with scattered integer labels, one of
            which is isolated.

    Structure:
        Relabels a seeded random graph with a fixed permutation of spread-out
        labels, then adds an isolated node whose label sorts first.
    """
    G = nx.gnm_random_graph(30, 60, seed=2)
    labels = (np.random.default_rng(0).permutation(30) * 3 + 5).tolist()
    G = nx.relabel_nodes(G, dict(zip(range(30), labels)))
    G.add_node(-1)
    return G


def threshold_components(dist, radius):
    """
    Counts the connected components when all points within a radius are joined.

    Args:
        dist (np.ndarray): The condensed pairwise distances from pdist.
        radius (float): The inclusive joining radius.

    Returns:
        int: The number of connected components.

    Structure:
        Expands the distances to a square matrix, keeps entries up to the
        radius, and counts components with SciPy.
    """
    return connected_components(csr_matrix(squareform(dist) <= radius), directed=False)[0]


#basic system behaviour

def test_ensemble_specs_layout():
    specs = gr.ensemble_specs()
    assert [s["family"] for s in specs] == (["sbm"] * 6 + ["ba"] * 2 + ["ws"] * 15
                                            + ["ring"] + ["rgg"] * 8)
    assert [s["graph_id"] for s in specs] == list(range(32))
    assert [s["seed"] for s in specs] == [1000 + i for i in range(32)]
    assert all(s["n"] == 512 for s in specs)
    assert [(s["params"]["n_blocks"], s["params"]["frac_inter"], s["params"]["num_edges"])
            for s in specs[:6]] == [(b, f, 1024) for b in (4, 8) for f in (0.01, 0.05, 0.2)]
    assert all(s["params"] == {"m_ba": 2} for s in specs[6:8])
    #15 log-spaced values; p = 1 is dropped from the 16-value grid
    np.testing.assert_allclose([s["params"]["p"] for s in specs[8:23]],
                               np.geomspace(1e-3, 1.0, 16)[:15])
    assert all(s["params"]["k"] == 4 for s in specs[8:23])
    assert all(s["params"] == {"target_edges": 1024} for s in specs[24:])


def test_all_ensemble_graphs_connected_with_512_nodes(ensemble):
    assert len(ensemble) == 32
    for _, G, _, _ in ensemble:
        assert not G.is_directed() and not G.is_multigraph()
        assert sorted(G.nodes) == list(range(512))
        assert nx.is_connected(G) and nx.number_of_selfloops(G) == 0
        #the simulator reads these exact csr arrays
        np.testing.assert_array_equal(csr_to_dense(*gr.to_csr(G)),
                                      nx.to_numpy_array(G, nodelist=sorted(G.nodes)))


def test_family_edge_counts(ensemble):
    expected = {"ws": 1024, "ba": 2 * (512 - 2), "ring": 512}
    for spec, G, _, _ in ensemble:
        family, p = spec["family"], spec["params"]
        if family == "sbm":
            size = 512 // p["n_blocks"]
            inter = sum(u // size != v // size for u, v in G.edges())
            assert G.number_of_edges() == 1024
            assert inter == round(p["frac_inter"] * 1024)
            for b in range(p["n_blocks"]):
                assert nx.is_connected(G.subgraph(range(b * size, (b + 1) * size)))
        elif family in expected:
            assert G.number_of_edges() == expected[family]


def test_rgg_joins_pairs_within_minimal_radius(ensemble):
    for spec, G, pos, params in ensemble:
        if spec["family"] != "rgg":
            continue
        assert "radius" not in spec["params"] #build_graph works on a copy
        assert pos.shape == (512, 2) and pos.min() >= 0 and pos.max() < 1
        dist = pdist(pos)
        radius, radius_connect = params["radius"], params["radius_connect"]
        assert radius == max(radius_connect, np.sort(dist)[1023])
        i, j = np.triu_indices(512, 1)
        keep = dist <= radius
        assert edge_set(G) == set(zip(i[keep].tolist(), j[keep].tolist()))
        assert G.number_of_edges() >= 1024
        if radius > radius_connect:
            assert G.number_of_edges() == 1024
        #radius_connect is the smallest radius that connects the points
        assert threshold_components(dist, radius_connect) == 1
        assert threshold_components(dist, radius_connect * (1 - 1e-9)) > 1


def test_builds_are_deterministic(ensemble):
    for gid in (0, 6, 15, 24):
        spec, G, pos, params = ensemble[gid]
        G2, pos2, params2 = gr.build_graph(spec)
        assert edge_set(G2) == edge_set(G) and params2 == params
        if pos is not None:
            np.testing.assert_array_equal(pos2, pos)
    #different seeds give different graphs
    assert edge_set(ensemble[6][1]) != edge_set(ensemble[7][1])
    assert edge_set(ensemble[24][1]) != edge_set(ensemble[25][1])


@pytest.mark.parametrize("G", [nx.grid_2d_graph(3, 4), shuffled_graph()],
                         ids=["tuple_labels", "shuffled_int_labels"])
def test_csr_matches_adjacency_and_round_trips(G):
    n = G.number_of_nodes()
    indptr, indices = gr.to_csr(G)
    assert indptr.dtype == np.int64 and indices.dtype == np.int64
    assert indptr.shape == (n + 1,) and indices.shape == (2 * G.number_of_edges(),)
    np.testing.assert_array_equal(csr_to_dense(indptr, indices),
                                  nx.to_numpy_array(G, nodelist=sorted(G.nodes)))
    for i in range(n):
        assert np.all(np.diff(indices[indptr[i]:indptr[i + 1]]) > 0)
    #from_csr relabels nodes 0..n-1 in sorted order and keeps isolated nodes
    H = gr.from_csr(indptr, indices)
    assert list(H.nodes) == list(range(n))
    assert edge_set(H) == edge_set(nx.convert_node_labels_to_integers(G, ordering="sorted"))


def test_save_graph_round_trip(tmp_path):
    G = nx.cycle_graph(6)
    pos = np.arange(12.0).reshape(6, 2)
    eigvals = gr.laplacian_spectrum(G)
    path = tmp_path / "new_dir" / "g.npz"
    gr.save_graph(path, G, pos, eigvals, graph_id=7, family="ring", params_json="{}")
    data = gr.load_npz(path)
    indptr, indices = gr.to_csr(G)
    np.testing.assert_array_equal(data["indptr"], indptr)
    np.testing.assert_array_equal(data["indices"], indices)
    assert data["indptr"].dtype == np.int64 and data["indices"].dtype == np.int64
    np.testing.assert_array_equal(data["pos"], pos)
    np.testing.assert_array_equal(data["laplacian_eigvals"], eigvals)
    #0-d entries come back as plain python scalars
    assert (data["n"], data["graph_id"], data["family"], data["params_json"]) == (6, 7, "ring", "{}")
    assert type(data["graph_id"]) is int and type(data["family"]) is str
    #absent optional arrays are left out
    gr.save_graph(tmp_path / "bare.npz", G)
    assert set(gr.load_npz(tmp_path / "bare.npz")) == {"indptr", "indices", "n"}


def test_default_layout_orders_positions_by_sorted_nodes():
    ring = gr.default_layout(nx.cycle_graph(12), "ring")
    assert ring.shape == (12, 2)
    np.testing.assert_allclose(np.linalg.norm(ring, axis=1), 1.0, atol=1e-6)
    #ring neighbours sit next to each other on the circle
    np.testing.assert_allclose(np.linalg.norm(ring - np.roll(ring, -1, axis=0), axis=1),
                               2 * np.sin(np.pi / 12), atol=1e-6)
    grid = nx.grid_2d_graph(3, 4)
    spring = nx.spring_layout(grid, seed=5)
    np.testing.assert_array_equal(gr.default_layout(grid, "sbm", seed=5),
                                  [spring[v] for v in sorted(grid.nodes)])


def test_spectral_dimension_fits_lowest_tenth():
    #for n = 512 the fit uses j = 1..floor(0.1 * 511) = 51; an exact power law
    #lambda_j = j^(2/3) there gives d_s = 3, and the steep tail beyond is ignored
    j = np.arange(1, 512)
    lam = np.where(j <= 51, j ** (2 / 3), 1e3 * j)
    shuffled = np.random.default_rng(0).permutation(np.r_[0.0, lam])
    assert gr.spectral_dimension(shuffled) == pytest.approx(3.0, rel=1e-9)
    #a kink at j = 51 must enter the fit: 51 points give 2.93, while 50 would give 3
    lam[50] *= 1.5
    expected = 2 * np.polyfit(np.log(lam[:51]), np.log(j[:51]), 1)[0]
    assert expected == pytest.approx(2.9317, abs=1e-4)
    assert gr.spectral_dimension(np.r_[0.0, lam]) == pytest.approx(expected, rel=1e-9)


#extreme parameter ranges

@pytest.mark.parametrize("n, n_blocks, num_inter, num_edges", [
    (512, 8, 7, 1024), #the fewest inter-block edges that can join 8 blocks
    (16, 16, 30, 30), #single-node blocks, so every edge joins two blocks
    (8, 2, 16, 28), #every pair is joined, giving the complete graph
])
def test_sbm_extremes_stay_connected_and_exact(n, n_blocks, num_inter, num_edges):
    G = gr.connected_sbm(n, n_blocks, num_inter / num_edges, num_edges, np.random.default_rng(1))
    size = n // n_blocks
    assert nx.is_connected(G) and G.number_of_edges() == num_edges
    assert sum(u // size != v // size for u, v in G.edges()) == num_inter


def test_rgg_full_target_gives_complete_graph():
    G, pos, radius, _ = gr.connected_rgg(10, 45, np.random.default_rng(0))
    assert G.number_of_edges() == 45 and radius == pdist(pos).max()


def test_complete_and_two_node_graph_metrics():
    stats = gr.graph_metrics(nx.complete_graph(10))
    assert (stats["n"], stats["num_edges"], stats["max_degree"], stats["diameter"],
            stats["triangle_count"]) == (10, 45, 9, 1, 120)
    assert stats["mean_degree"] == 9.0 and stats["clustering"] == pytest.approx(1.0)
    assert stats["lambda_2"] == pytest.approx(10.0)
    assert stats["eigenratio_global"] == pytest.approx(1.0)
    assert stats["spectral_gap"] == pytest.approx(1.0)
    #9 nonzero eigenvalues give floor(0.9) = 0 fit points
    assert np.isnan(stats["spectral_dim"])
    #two nodes leave no low-mode ratio to take
    stats2 = gr.graph_metrics(nx.complete_graph(2))
    assert stats2["lambda_2"] == pytest.approx(2.0)
    assert np.isnan(stats2["spectral_gap"]) and stats2["gap_index"] == -1


def test_spectral_dimension_needs_three_fit_points():
    #floor(0.1 * 29) = 2 points are too few; floor(0.1 * 30) = 3 are enough
    assert np.isnan(gr.spectral_dimension(gr.laplacian_spectrum(nx.cycle_graph(30))))
    assert np.isfinite(gr.spectral_dimension(gr.laplacian_spectrum(nx.cycle_graph(31))))


#breaking parameters

@pytest.mark.parametrize("n, n_blocks, frac_inter, num_edges", [
    (510, 4, 0.05, 1024), #blocks would be unequal
    (512, 4, 0.0, 1024), #no edge can join the blocks
    (512, 4, 0.2, 400), #too few intra-block edges for a spanning tree per block
    (8, 2, 0.5, 30), #more intra-block edges than a block of 4 can hold
    (8, 2, 17 / 29, 29), #more inter-block edges than inter-block pairs
])
def test_sbm_rejects_impossible_parameters(n, n_blocks, frac_inter, num_edges):
    with pytest.raises(ValueError):
        gr.connected_sbm(n, n_blocks, frac_inter, num_edges, np.random.default_rng(0))


@pytest.mark.parametrize("target_edges", [0, 46])
def test_rgg_rejects_impossible_targets(target_edges):
    #10 nodes have 45 pairs, and a target of 0 has no target_edges-th distance
    with pytest.raises(ValueError):
        gr.connected_rgg(10, target_edges, np.random.default_rng(0))


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError):
        gr.build_graph(dict(graph_id=99, family="lattice", params={}, seed=0, n=16))


def test_disconnected_graph_is_rejected():
    #40 nodes give 3 fit points, so the zero second eigenvalue is reached
    G = nx.disjoint_union(nx.cycle_graph(20), nx.cycle_graph(20))
    with pytest.raises(ValueError):
        gr.graph_metrics(G)
    with pytest.raises(ValueError):
        gr.spectral_dimension(gr.laplacian_spectrum(G))


#inter-component dynamics

def test_ring_metrics_match_analytic_values(ensemble):
    n = 512
    lam_2 = 2 - 2 * np.cos(2 * np.pi / n)
    stats = gr.graph_metrics(ensemble[23][1])
    assert (stats["n"], stats["num_edges"], stats["max_degree"], stats["diameter"],
            stats["triangle_count"]) == (n, n, 2, n // 2, 0)
    assert stats["mean_degree"] == 2.0 and stats["clustering"] == 0.0
    assert stats["lambda_2"] == pytest.approx(lam_2, rel=1e-8)
    assert stats["eigenratio_global"] == pytest.approx(4 / lam_2, rel=1e-8)
    #the spectrum is 0, l_1, l_1, l_2, l_2, ... with l_q = 2 - 2cos(2 pi q / n),
    #so the largest ratio is l_2 / l_1 at k = 3
    assert stats["spectral_gap"] == pytest.approx(2 + 2 * np.cos(2 * np.pi / n), rel=1e-8)
    assert stats["gap_index"] == 3
    #the documented fit gives 1.07 here
    assert stats["spectral_dim"] == pytest.approx(1.0, abs=0.1)


def test_torus_spectral_dimension_is_near_two():
    #the documented fit gives 2.15; repeated low eigenvalues bias it up slightly
    G = nx.grid_2d_graph(32, 32, periodic=True)
    assert gr.spectral_dimension(gr.laplacian_spectrum(G)) == pytest.approx(2.0, abs=0.2)


@pytest.mark.parametrize("n_blocks", [4, 8])
def test_weakly_linked_blocks_set_gap_index(n_blocks):
    #dense blocks of 32 joined by the minimum n_blocks - 1 edges give n_blocks slow
    #modes; over 200 seeds the next mode was always at least 30 times faster
    num_edges = 256 * n_blocks + n_blocks - 1
    G = gr.connected_sbm(32 * n_blocks, n_blocks, (n_blocks - 1) / num_edges, num_edges,
                         np.random.default_rng(n_blocks))
    stats = gr.graph_metrics(G)
    assert stats["gap_index"] == n_blocks and stats["spectral_gap"] > 10


def test_lambda_2_grows_with_inter_block_edges(ensemble):
    #the seeded values differ by a factor of 4 or more; over 300 seeds per setting,
    #two independent draws came out of order with probability below 1e-4
    for ids in ((0, 1, 2), (3, 4, 5)):
        lam_2 = [gr.laplacian_spectrum(ensemble[i][1])[1] for i in ids]
        assert lam_2[0] < lam_2[1] < lam_2[2]


def test_reloaded_graph_gives_same_metrics(tmp_path):
    #the saved csr arrays and spectrum must reproduce every metadata column
    G = nx.connected_watts_strogatz_graph(40, 4, 0.2, seed=3)
    gr.save_graph(tmp_path / "g.npz", G, eigvals=gr.laplacian_spectrum(G))
    data = gr.load_npz(tmp_path / "g.npz")
    H = gr.from_csr(data["indptr"], data["indices"])
    assert edge_set(H) == edge_set(G)
    assert gr.graph_metrics(H, data["laplacian_eigvals"]) == pytest.approx(gr.graph_metrics(G))

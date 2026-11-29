"""
Tests for the graph-generation and XY-sweep entry points and the plotting helpers.

They never build the full ensemble or run the full sweep. Instead they generate
three ensemble graphs, or save tiny custom graphs, and drive the entry points
with short runs in temporary folders.
"""
import csv
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pytest
from matplotlib.animation import FuncAnimation
from scipy.spatial.distance import pdist

from experiments import generate_graphs as gg
from experiments import run_xy_sweep as sweep
from synchrony import visualize as vis
from synchrony.graphs import from_csr, graph_metrics, laplacian_spectrum, load_npz, save_graph, to_csr
from synchrony.xy_sim import (edge_synchrony, order_parameter, post_burn, random_phases,
                              susceptibility, sync_time)

SUBSET = {0: "sbm", 23: "ring", 24: "rgg"} #spring layout, circular layout and intrinsic positions
TINY = {3: ("ring", nx.cycle_graph(12)), 7: ("petersen", nx.petersen_graph())}
INT_METRICS = ("n", "num_edges", "max_degree", "diameter", "triangle_count", "gap_index")
FLOAT_METRICS = ("mean_degree", "spectral_dim", "clustering", "eigenratio_global", "lambda_2",
                 "spectral_gap")
RUN_KEYS = {"t", "r_hat", "r_edge", "t_snaps", "phi_snapshots", "phi_final", *sweep.SUMMARY_FIELDS, "D_theta",
            "nu", "base_seed", "noise_seed", "t_max", "dt", "burn_frac", "sync_threshold",
            "sync_window"}


def read_csv(path):
    """
    Reads a CSV table written by the pipeline.

    Args:
        path (Path): The file to read.

    Returns:
        tuple: The header as a list, and the rows as dicts of strings.

    Structure:
        Opens the file once and reads it with csv.DictReader.
    """
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    return reader.fieldnames, rows


def save_tiny_graphs(graph_dir, graphs):
    """
    Saves small custom graphs as ensemble-style CSR files.

    Args:
        graph_dir (Path): The folder for the graph_{id:02d}.npz files. It is
            created if needed.
        graphs (dict): Maps each graph id to a (family, nx.Graph) pair.

    Returns:
        Path: The graph folder.

    Structure:
        Calls save_graph once per graph, with its id and family as metadata.
    """
    for gid, (family, G) in graphs.items():
        save_graph(graph_dir / f"graph_{gid:02d}.npz", G, graph_id=gid, family=family)
    return graph_dir


def sweep_argv(graph_dir, out_dir, *extra):
    """
    Builds command-line arguments for a short, serial test sweep.

    Args:
        graph_dir (Path): The folder of graph files.
        out_dir (Path): The folder for runs/ and the summary table.
        *extra (str): Further arguments. A repeated option overrides the default here.

    Returns:
        list: The arguments for run_xy_sweep.main.

    Structure:
        Fixes beta_eff in {0.5, 2}, two replicates, t_max = 20, five snapshots
        and one worker, then appends the extra arguments.
    """
    return ["--graph-dir", str(graph_dir), "--out-dir", str(out_dir), "--betas", "0.5", "2",
            "--reps", "2", "--t-max", "20", "--n-snaps", "5", "--workers", "1", *extra]


@pytest.fixture(scope="module")
def ensemble_subset(tmp_path_factory):
    """
    Generates three ensemble graphs once for the generation tests.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Makes the module-wide folder.

    Returns:
        tuple: The output folder, and the metadata rows that main returned.

    Structure:
        Calls generate_graphs.main on one SBM, the ring and one RGG, so each
        way of placing nodes is exercised once.
    """
    out = tmp_path_factory.mktemp("ensemble")
    return out, gg.main(out_dir=out, graph_ids=list(SUBSET))


@pytest.fixture(scope="module")
def tiny_sweep(tmp_path_factory):
    """
    Runs one short serial sweep on two tiny graphs, shared by read-only tests.

    Args:
        tmp_path_factory (pytest.TempPathFactory): Makes the module-wide folders.

    Returns:
        tuple: The graph folder, the output folder, and the row count main returned.

    Structure:
        Saves a 12-node ring and the Petersen graph, then calls the sweep entry
        point with the settings of sweep_argv, which gives 8 runs.
    """
    graph_dir = save_tiny_graphs(tmp_path_factory.mktemp("tiny_graphs"), TINY)
    out = tmp_path_factory.mktemp("tiny_sweep")
    return graph_dir, out, sweep.main(sweep_argv(graph_dir, out))


#basic system behaviour

def test_generate_graphs_writes_table_and_csr_files(ensemble_subset):
    out, rows = ensemble_subset
    fields, table = read_csv(out / "graphs_metadata.csv")
    assert fields == gg.FIELDS and [set(r) for r in rows] == [set(gg.FIELDS)] * 3
    assert [int(r["graph_id"]) for r in table] == [0, 23, 24]
    assert sorted(p.name for p in out.glob("*.npz")) == ["graph_00.npz", "graph_23.npz", "graph_24.npz"]
    param_keys = {"sbm": {"n_blocks", "frac_inter", "num_edges"}, "ring": set(),
                  "rgg": {"target_edges", "radius", "radius_connect"}}
    for row in table:
        gid = int(row["graph_id"])
        g = load_npz(out / f"graph_{gid:02d}.npz")
        assert set(g) == {"indptr", "indices", "n", "graph_id", "family", "params_json", "seed",
                          "pos", "laplacian_eigvals", "numpy_version", "networkx_version"}
        assert (g["numpy_version"], g["networkx_version"]) == (np.__version__, nx.__version__)
        assert (g["graph_id"], g["family"], g["seed"], g["n"]) == (gid, SUBSET[gid], 1000 + gid, 512)
        assert (row["family"], int(row["seed"]), row["params_json"]) == (g["family"], g["seed"],
                                                                         g["params_json"])
        assert set(json.loads(g["params_json"])) == param_keys[g["family"]]
        assert g["indptr"].size == 513 and g["indices"].size == 2 * int(row["num_edges"])
        assert g["pos"].shape == (512, 2) and g["laplacian_eigvals"].shape == (512,)
    #ring graphs are drawn on the unit circle
    ring = load_npz(out / "graph_23.npz")
    np.testing.assert_allclose(np.hypot(*ring["pos"].T), 1.0, atol=1e-6)


def test_sweep_writes_named_runs_and_sorted_summary(tiny_sweep):
    _, out, n_rows = tiny_sweep
    assert n_rows == 8
    expected = sorted(sweep.run_path(out / "runs", gid, beta, rep).name
                      for gid in TINY for beta in (0.5, 2.0) for rep in (0, 1))
    assert sorted(p.name for p in (out / "runs").iterdir()) == expected
    assert "graph_03_beta_0.5_rep_0.npz" in expected and "graph_07_beta_2_rep_1.npz" in expected
    fields, rows = read_csv(out / "results_summary.csv")
    keys = [(int(r["graph_id"]), float(r["beta_eff"]), int(r["rep"])) for r in rows]
    assert fields == sweep.SUMMARY_FIELDS and keys == sorted(keys) and len(set(keys)) == 8
    assert {r["family"] for r in rows if r["graph_id"] == "7"} == {"petersen"}

    #t_max = 20 with record_dt = 0.5 gives 41 records; 5 snapshots are 500 steps apart
    run = load_npz(out / "runs" / "graph_07_beta_2_rep_1.npz")
    assert set(run) == RUN_KEYS
    assert (run["graph_id"], run["family"], run["beta_eff"], run["rep"]) == (7, "petersen", 2.0, 1)
    np.testing.assert_allclose(run["t"], 0.5 * np.arange(41))
    np.testing.assert_allclose(run["t_snaps"], [0.0, 5.0, 10.0, 15.0, 20.0])
    assert run["r_hat"].shape == run["r_edge"].shape == (41,)
    assert 0 <= run["r_hat"].min() and run["r_hat"].max() <= 1 + 1e-12
    snaps = run["phi_snapshots"]
    assert snaps.dtype == np.float32 and snaps.shape == (5, 10)
    assert snaps.min() >= 0 and snaps.max() <= np.float32(2 * np.pi)
    assert (run["D_theta"], run["nu"], run["base_seed"], run["dt"]) == (0.5, 1.0, 2026, 0.01)
    assert run["sync_window"] == pytest.approx(1.0)


def test_run_identity_fixes_seeds_and_file_names(tmp_path):
    rng_a, seed_a = sweep.run_seeds(2026, 3, 0.5, 1)
    rng_b, seed_b = sweep.run_seeds(2026, 3, 0.5, 1)
    assert seed_a == seed_b and isinstance(seed_a, int) and 0 <= seed_a < 2**32
    np.testing.assert_array_equal(rng_a.random(4), rng_b.random(4))
    ids = [(3, 0.5, 1), (3, 0.5, 2), (3, 2.0, 1), (4, 0.5, 1), (3, 1.234567, 1), (3, 1.234568, 1)]
    runs = [sweep.run_seeds(2026, *i) for i in ids] + [sweep.run_seeds(2027, 3, 0.5, 1)]
    assert len({seed for _, seed in runs}) == len({rng.random() for rng, _ in runs}) == len(runs)
    assert sweep.run_path(tmp_path, 3, 4.0, 0) == tmp_path / "graph_03_beta_4_rep_0.npz"
    #runs with different seeds must not share a file
    assert len({sweep.run_path(tmp_path, *i) for i in ids}) == len(ids)


def test_parse_args_defaults_follow_spec():
    args = sweep.parse_args([])
    assert args.betas == [0.25, 0.5, 1.0, 2.0, 4.0] and args.reps == 6 and args.graphs is None
    assert (args.t_max, args.dt, args.record_dt, args.burn_frac) == (5000.0, 0.01, 0.5, 0.5)
    assert (args.sync_threshold, args.sync_window_frac, args.n_snaps) == (0.8, 0.05, 100)
    assert args.workers == sweep.default_workers() and not (args.resume or args.summary_only)


def test_plot_order_parameter_draws_one_line_per_run(tmp_path, monkeypatch):
    monkeypatch.setattr(vis, "IMG_DIR", tmp_path / "imgs")
    t = np.linspace(0.0, 10.0, 21)
    runs = [dict(t=t, r_hat=t / 10), dict(t=t, r_hat=np.full_like(t, 0.3))]
    fig, ax = vis.plot_order_parameter(runs, labels=["a", "b"], filename="r.png")
    assert (tmp_path / "imgs" / "r.png").is_file()
    assert len(ax.lines) == 3 #two runs and the threshold line
    np.testing.assert_array_equal(ax.lines[1].get_ydata(), runs[1]["r_hat"])
    assert [x.get_text() for x in ax.get_legend().get_texts()] == ["a", "b"]
    assert ax.get_ylim() == (0, 1.02)
    fig2, ax2 = plt.subplots()
    assert vis.plot_order_parameter(runs, threshold=None, ax=ax2) == (fig2, ax2)
    assert len(ax2.lines) == 2 and ax2.get_legend() is None
    plt.close("all")


def test_animate_phases_on_small_custom_graph():
    indptr, indices = to_csr(nx.path_graph(5))
    phi1 = np.array([0.3, 1.3, 2.3, 3.3, 4.3])
    anim = vis.animate_phases(indptr, indices, np.stack([np.zeros(5), phi1, -phi1]))
    assert isinstance(anim, FuncAnimation) and list(anim.new_frame_seq()) == [0, 1, 2]
    fig = plt.gcf()
    fig.canvas.draw() #the first render draws frame 0
    edges, sc = fig.axes[0].collections
    assert len(edges.get_segments()) == 4 and sc.get_offsets().shape == (5, 2)
    np.testing.assert_array_equal(sc.get_array(), np.zeros(5))
    assert sc.get_cmap().name == "twilight" and sc.get_clim() == (0, 2 * np.pi)
    #negative phases wrap onto the fixed [0, 2 pi) colour scale
    _, title = anim._func(2)
    np.testing.assert_allclose(sc.get_array(), 2 * np.pi - phi1, rtol=1e-12)
    assert title.get_text() == "frame 2" and sc.get_clim() == (0, 2 * np.pi)
    plt.close("all")


#extreme parameter ranges

def test_extreme_betas_give_order_and_disorder(tmp_path):
    #only the in-phase state is stable on a complete graph; dt * max_degree = 0.05
    gdir = save_tiny_graphs(tmp_path / "graphs", {0: ("complete", nx.complete_graph(6))})
    argv = sweep_argv(gdir, tmp_path, "--betas", "0.001", "1000", "--t-max", "50")
    assert sweep.main(argv) == 4
    rows = read_csv(tmp_path / "results_summary.csv")[1]
    assert [float(r["beta_eff"]) for r in rows] == [0.001, 0.001, 1000.0, 1000.0]
    for r in rows:
        r_eq, r_edge, chi, tau = (float(r[k]) for k in ("r_eq", "r_edge_eq", "chi", "tau_sync"))
        if float(r["beta_eff"]) > 1:
            assert r_eq > 0.95 and r_edge > 0.95 and chi < 1e-4 and 0 <= tau < 10
        else:
            #for 6 uniform phases mean r is 0.37; 5 standard errors over 51 independent samples are 0.13
            assert r_eq < 0.6 and abs(r_edge) < 0.2 and chi > 1e-2 and np.isnan(tau)


def test_animate_single_frame_with_given_positions():
    indptr, indices = to_csr(nx.path_graph(4))
    pos = np.column_stack([np.arange(4.0), np.zeros(4)])
    phi = np.array([0.0, 7.0, np.pi, -1.0])
    anim = vis.animate_phases(indptr, indices, phi, pos=pos, t_snaps=[2.5], cmap="hsv")
    assert list(anim.new_frame_seq()) == [0]
    fig = plt.gcf()
    fig.canvas.draw()
    edges, sc = fig.axes[0].collections
    np.testing.assert_array_equal(sc.get_offsets(), pos)
    np.testing.assert_array_equal(np.array(edges.get_segments()),
                                  [[pos[0], pos[1]], [pos[1], pos[2]], [pos[2], pos[3]]])
    np.testing.assert_allclose(sc.get_array(), np.mod(phi, 2 * np.pi))
    assert sc.get_cmap().name == "hsv" and fig.axes[0].get_title() == "t = 2.5"
    plt.close("all")


#breaking parameters

@pytest.mark.parametrize("betas", [["0"], ["1", "-0.5"], ["nan"], ["inf"]])
def test_parse_args_rejects_bad_betas(betas):
    #nan and inf pass a plain "<= 0" check, then crash when the run is seeded
    with pytest.raises(SystemExit):
        sweep.parse_args(["--betas", *betas])


@pytest.mark.parametrize("bad", [["--burn-frac", "1"], ["--burn-frac", "-0.1"], ["--reps", "0"],
                                 ["--workers", "0"], ["--sync-window-frac", "-1"]])
def test_parse_args_rejects_settings_that_fail_late(bad):
    #these would otherwise fail only after a full integration, or never run anything
    with pytest.raises(SystemExit):
        sweep.parse_args(bad)


def test_missing_graphs_or_unstable_dt_stop_before_any_run(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        sweep.main(sweep_argv(tmp_path / "empty", out))
    gdir = save_tiny_graphs(tmp_path / "graphs", {1: ("ring", nx.cycle_graph(6)),
                                                  2: ("star", nx.star_graph(20))})
    #0.05 * max_degree 20 = 1 sits exactly on the stability bound
    with pytest.raises(SystemExit):
        sweep.main(sweep_argv(gdir, out, "--dt", "0.05"))
    #an id with no graph file must stop the sweep, not run nothing silently
    with pytest.raises(SystemExit):
        sweep.main(sweep_argv(gdir, out, "--graphs", "1", "9"))
    assert not (out / "runs").exists()
    args = sweep.parse_args(["--graph-dir", str(gdir), "--dt", "0.049"])
    assert len(sweep.build_tasks(args, out / "runs")) == 2 * 5 * 6
    #leaving out the star keeps only the stable ring
    assert sweep.main(sweep_argv(gdir, out, "--dt", "0.05", "--graphs", "1", "--t-max", "1")) == 4
    assert {p.name[:8] for p in (out / "runs").iterdir()} == {"graph_01"}


def test_default_workers_falls_back_to_one_core(monkeypatch):
    assert sweep.default_workers() >= 1
    #an unpinned slurm job must not use every core on the node
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    assert sweep.default_workers() == 1
    monkeypatch.delenv("SLURM_CPUS_PER_TASK")
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert sweep.default_workers() == 1


#inter-component dynamics

def test_metadata_matches_reloaded_csr_graphs(ensemble_subset):
    out, _ = ensemble_subset
    for row in read_csv(out / "graphs_metadata.csv")[1]:
        g = load_npz(out / f"graph_{int(row['graph_id']):02d}.npz")
        G = from_csr(g["indptr"], g["indices"])
        assert nx.is_connected(G)
        indptr, indices = to_csr(G)
        np.testing.assert_array_equal(indptr, g["indptr"])
        np.testing.assert_array_equal(indices, g["indices"])
        np.testing.assert_allclose(laplacian_spectrum(G), g["laplacian_eigvals"], atol=1e-9)
        #main computed the metrics from this same saved spectrum, so they must agree exactly
        metrics = graph_metrics(G, g["laplacian_eigvals"])
        assert {k: int(row[k]) for k in INT_METRICS} == {k: metrics[k] for k in INT_METRICS}
        for k in FLOAT_METRICS:
            assert float(row[k]) == pytest.approx(metrics[k], rel=1e-9), k


def test_rgg_radius_reproduces_saved_edges(ensemble_subset):
    #the saved positions must be the generator's own points, not a plotting layout
    out, _ = ensemble_subset
    g = load_npz(out / "graph_24.npz")
    keep = pdist(g["pos"]) <= json.loads(g["params_json"])["radius"]
    i, j = np.triu_indices(g["n"], 1) #same pair order as pdist
    edges = sorted(tuple(sorted(e)) for e in from_csr(g["indptr"], g["indices"]).edges())
    assert edges == list(zip(i[keep].tolist(), j[keep].tolist()))


def test_saved_scalars_match_saved_series_and_seeds(tiny_sweep):
    #each run file must be reproducible from its own contents
    graph_dir, out, _ = tiny_sweep
    table = {(int(r["graph_id"]), float(r["beta_eff"]), int(r["rep"])): r
             for r in read_csv(out / "results_summary.csv")[1]}
    for path in sorted((out / "runs").iterdir()):
        run = load_npz(path)
        key = (run["graph_id"], run["beta_eff"], run["rep"])
        assert path == sweep.run_path(out / "runs", *key)
        g = load_npz(graph_dir / f"graph_{run['graph_id']:02d}.npz")
        n = g["n"]
        rng, noise_seed = sweep.run_seeds(run["base_seed"], *key)
        phi0 = random_phases(n, rng)
        assert run["noise_seed"] == noise_seed and run["D_theta"] == 1.0 / run["beta_eff"]
        np.testing.assert_array_equal(run["phi_snapshots"][0], phi0.astype(np.float32))
        assert run["r_hat"][0] == pytest.approx(order_parameter(phi0), abs=1e-12)
        assert run["r_edge"][0] == pytest.approx(edge_synchrony(phi0, g["indptr"], g["indices"]),
                                                 abs=1e-12)
        burn = run["burn_frac"]
        assert run["r_eq"] == pytest.approx(post_burn(run["r_hat"], burn).mean(), rel=1e-12)
        assert run["r_edge_eq"] == pytest.approx(post_burn(run["r_edge"], burn).mean(), rel=1e-12)
        assert run["chi"] == pytest.approx(susceptibility(run["r_hat"], n, burn), rel=1e-12)
        np.testing.assert_equal(run["tau_sync"], sync_time(run["t"], run["r_hat"],
                                                           run["sync_threshold"], run["sync_window"]))
        for k in ("r_eq", "r_edge_eq", "chi", "tau_sync"):
            np.testing.assert_equal(float(table[key][k]), run[k])


@pytest.mark.filterwarnings("ignore:This process.*is multi-threaded:DeprecationWarning")
def test_worker_count_does_not_change_results(tiny_sweep, tmp_path):
    #python 3.12 warns when it forks a process that already runs blas threads
    graph_dir, out, _ = tiny_sweep
    assert sweep.main(sweep_argv(graph_dir, tmp_path, "--workers", "2")) == 8
    for path in sorted((out / "runs").iterdir()):
        serial, parallel = load_npz(path), load_npz(tmp_path / "runs" / path.name)
        assert set(serial) == set(parallel)
        for k in serial:
            np.testing.assert_array_equal(serial[k], parallel[k], err_msg=f"{path.name}: {k}")
    assert (tmp_path / "results_summary.csv").read_text() == (out / "results_summary.csv").read_text()


def test_resume_keeps_existing_runs(tmp_path):
    gdir = save_tiny_graphs(tmp_path / "graphs", {5: ("ring", nx.cycle_graph(8))})
    argv = sweep_argv(gdir, tmp_path, "--betas", "1", "--t-max", "10")
    assert sweep.main(argv) == 2
    first = sweep.run_path(tmp_path / "runs", 5, 1.0, 0)
    r_eq = load_npz(first)["r_eq"]
    #a sentinel file stands in for a run finished by an earlier job
    np.savez(first, graph_id=5, family="ring", beta_eff=1.0, rep=0, r_eq=-1.0, r_edge_eq=-1.0,
             chi=-1.0, tau_sync=-1.0)
    assert sweep.main(argv + ["--resume", "--reps", "3"]) == 3
    assert load_npz(first)["r_eq"] == -1.0
    assert float(read_csv(tmp_path / "results_summary.csv")[1][0]["r_eq"]) == -1.0
    #without --resume the run is redone with the same seeds; replicate 2 stays in the table
    assert sweep.main(argv) == 3
    assert load_npz(first)["r_eq"] == r_eq


def test_summary_only_rebuilds_table_from_run_files(tiny_sweep, tmp_path):
    #the graph folder does not exist, so the summary must come from run files alone
    _, out, _ = tiny_sweep
    argv = ["--out-dir", str(tmp_path), "--graph-dir", str(tmp_path / "no_graphs"), "--summary-only"]
    assert sweep.main(argv) == 0
    assert read_csv(tmp_path / "results_summary.csv") == (sweep.SUMMARY_FIELDS, [])
    shutil.copytree(out / "runs", tmp_path / "runs")
    assert sweep.main(argv) == 8
    assert (tmp_path / "results_summary.csv").read_text() == (out / "results_summary.csv").read_text()


def test_saved_runs_feed_plotting_helpers(tiny_sweep):
    graph_dir, out, _ = tiny_sweep
    runs = [load_npz(p) for p in sorted((out / "runs").glob("graph_03_*.npz"))]
    _, ax = vis.plot_order_parameter(runs, threshold=None)
    assert len(ax.lines) == len(runs) == 4
    g = load_npz(graph_dir / "graph_03.npz") #saved without positions
    anim = vis.animate_phases(g["indptr"], g["indices"], runs[0]["phi_snapshots"],
                              t_snaps=runs[0]["t_snaps"])
    plt.gcf().canvas.draw()
    assert list(anim.new_frame_seq()) == [0, 1, 2, 3, 4]
    _, title = anim._func(4)
    assert title.get_text() == "t = 20.0"
    plt.close("all")

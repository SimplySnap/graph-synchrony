"""
Stochastic XY sweep over the saved graph ensemble.

For every graph, effective inverse temperature beta_eff = nu / D_theta and
replicate, this integrates the XY model from uniformly random phases. Each run
saves its r_hat(t) and R_edge(t) series, float32 phase snapshots and scalar
results to data/runs/graph_{id:02d}_beta_{beta}_rep_{rep}.npz. The summary
table data/results_summary.csv is then rebuilt from every run file on disk, so
separate cluster jobs, resumed sweeps and subsets merge into one table.

nu = 1 is absorbed into the time unit. Each run seeds its own generators from
(seed, graph_id, beta_eff, rep), so results do not depend on worker count.

Run from the project root with: python -m experiments.run_xy_sweep --workers 32
"""
import argparse
import csv
import io
import os
import socket
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from synchrony.graphs import DATA_DIR, GRAPH_DIR, load_npz
from synchrony.xy_sim import post_burn, random_phases, simulate_xy, susceptibility, sync_time

NU = 1.0 #coupling rate, absorbed into the time unit
BETAS = [0.25, 0.5, 1.0, 2.0, 4.0] #disordered, transitional and ordered regimes
SUMMARY_FIELDS = ["graph_id", "family", "beta_eff", "rep", "r_eq", "r_edge_eq", "chi", "tau_sync"]
SETTING_KEYS = ("t_max", "dt", "base_seed", "burn_frac", "sync_threshold", "sync_window")


def parse_args(argv=None):
    """
    Parses the command-line settings of the sweep.

    Args:
        argv (list, optional): The arguments. Defaults to sys.argv.

    Returns:
        argparse.Namespace: The settings.

    Structure:
        Declares one option per setting, with defaults for the full sweep. It
        then rejects settings that would otherwise fail only after a full
        integration: beta_eff that is not positive and finite, burn_frac
        outside [0, 1), fewer than one replicate or worker, and a negative
        sync window.
    """
    p = argparse.ArgumentParser(description="Stochastic XY sweep over the graph ensemble.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--betas", type=float, nargs="+", default=BETAS, help="beta_eff = nu / D_theta values")
    p.add_argument("--reps", type=int, default=6, help="replicates per (graph, beta_eff)")
    p.add_argument("--graphs", type=int, nargs="+", help="graph ids to run; all saved graphs if omitted")
    p.add_argument("--t-max", type=float, default=5000.0, help="duration of each run")
    p.add_argument("--dt", type=float, default=0.01, help="Euler-Maruyama time step")
    p.add_argument("--record-dt", type=float, default=0.5, help="time between recorded samples")
    p.add_argument("--n-snaps", type=int, default=100, help="approximate number of phase snapshots")
    p.add_argument("--burn-frac", type=float, default=0.5, help="leading fraction dropped for r_eq and chi")
    p.add_argument("--sync-threshold", type=float, default=0.8, help="r_hat threshold for tau_sync")
    p.add_argument("--sync-window-frac", type=float, default=0.05,
                   help="tau_sync needs r_hat above threshold for this fraction of t_max")
    p.add_argument("--seed", type=int, default=2026, help="base seed of the sweep")
    p.add_argument("--workers", type=int, default=default_workers(), help="parallel processes")
    p.add_argument("--graph-dir", default=str(GRAPH_DIR), help="folder of graph_*.npz files")
    p.add_argument("--out-dir", default=str(DATA_DIR), help="folder for runs/ and the summary")
    p.add_argument("--resume", action="store_true", help="skip runs whose file already exists")
    p.add_argument("--summary-only", action="store_true", help="only rebuild the summary table")
    args = p.parse_args(argv)
    if not all(0 < b < np.inf for b in args.betas):
        p.error("every beta_eff must be positive and finite.")
    if not 0 <= args.burn_frac < 1:
        p.error("--burn-frac must lie in [0, 1).")
    if min(args.reps, args.workers) < 1 or not args.sync_window_frac >= 0:
        p.error("--reps and --workers must be at least 1, and --sync-window-frac non-negative.")
    return args


def default_workers():
    """
    Counts the CPU cores this process may use.

    Args:
        None

    Returns:
        int: The number of usable cores.

    Structure:
        Prefers the affinity mask, which respects pinned cluster allocations,
        and falls back to the machine's core count. Some clusters do not pin
        cores, so SLURM_CPUS_PER_TASK caps the result when it is set.
    """
    if hasattr(os, "sched_getaffinity"):
        n_cores = len(os.sched_getaffinity(0))
    else:
        n_cores = os.cpu_count() or 1
    slurm = os.environ.get("SLURM_CPUS_PER_TASK", "")
    return min(n_cores, int(slurm)) if slurm.isdigit() else n_cores


def run_path(run_dir, graph_id, beta_eff, rep):
    """
    Builds the file path of one run.

    Args:
        run_dir (str or Path): The runs folder.
        graph_id (int): The graph id.
        beta_eff (float): The effective inverse temperature.
        rep (int): The replicate index.

    Returns:
        Path: run_dir / graph_{id:02d}_beta_{beta}_rep_{rep}.npz, with beta in
            the shortest form, such as 0.25 or 4.

    Structure:
        Formats beta with 15 significant digits, so betas that seed differently
        never share a file, while common values keep short names.
    """
    return Path(run_dir) / f"graph_{graph_id:02d}_beta_{beta_eff:.15g}_rep_{rep}.npz"


def write_atomically(path, data):
    """
    Writes bytes to a file so that readers never see a partial file.

    Args:
        path (str or Path): The destination.
        data (bytes): The file contents.

    Returns:
        None

    Structure:
        Writes to a temporary name in the same folder, then renames it into
        place with os.replace. The name ends in .part and holds the host name
        and process id, so it never matches the run-file pattern and jobs on
        a shared filesystem never share it. A job killed mid-write therefore
        leaves no truncated run file for --resume to skip or for the summary
        to choke on.
    """
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{socket.gethostname()}.{os.getpid()}.part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def run_seeds(base_seed, graph_id, beta_eff, rep):
    """
    Derives independent, reproducible generators for one run.

    Args:
        base_seed (int): The base seed of the sweep.
        graph_id (int): The graph id.
        beta_eff (float): The effective inverse temperature.
        rep (int): The replicate index.

    Returns:
        tuple: A NumPy generator for the initial phases, and an integer seed
            in [0, 2**32) for the compiled noise generator.

    Structure:
        Builds a SeedSequence from the run's identity, with beta_eff in
        millionths so the seed does not depend on the order of --betas, and
        spawns one child stream for the phases and one for the noise.
    """
    ss = np.random.SeedSequence([base_seed, graph_id, int(round(beta_eff * 1e6)), rep])
    phase_ss, noise_ss = ss.spawn(2)
    return np.random.default_rng(phase_ss), int(noise_ss.generate_state(1)[0])


def run_one(task):
    """
    Runs one (graph, beta_eff, replicate) simulation and saves it.

    Args:
        task (dict): graph_path, out_path, beta_eff, rep and the sweep settings
            seed, t_max, dt, record_dt, n_snaps, burn_frac, sync_threshold and
            sync_window_frac.

    Returns:
        dict: The summary row, with the keys in SUMMARY_FIELDS.

    Structure:
        Loads the CSR graph, seeds the run, draws uniform initial phases and
        integrates with D_theta = nu / beta_eff. It then computes the
        post-burn-in means r_eq and r_edge_eq, the susceptibility chi and
        tau_sync. It saves the series, snapshots, unwrapped final phases,
        scalars and settings atomically.
    """
    g = load_npz(task["graph_path"])
    rng, seed = run_seeds(task["seed"], g["graph_id"], task["beta_eff"], task["rep"])
    D_theta = NU / task["beta_eff"]
    out = simulate_xy(g["indptr"], g["indices"], random_phases(g["n"], rng), D_theta,
                      task["t_max"], dt=task["dt"], nu=NU, record_dt=task["record_dt"],
                      n_snaps=task["n_snaps"], seed=seed)
    burn = task["burn_frac"]
    row = dict(graph_id=g["graph_id"], family=g["family"], beta_eff=task["beta_eff"],
               rep=task["rep"], r_eq=float(post_burn(out["r_hat"], burn).mean()),
               r_edge_eq=float(post_burn(out["r_edge"], burn).mean()),
               chi=susceptibility(out["r_hat"], g["n"], burn),
               tau_sync=sync_time(out["t"], out["r_hat"], task["sync_threshold"],
                                  task["sync_window_frac"] * task["t_max"]))
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **out, **row, D_theta=D_theta, nu=NU, base_seed=task["seed"],
                        noise_seed=seed, t_max=task["t_max"], dt=task["dt"], burn_frac=burn,
                        sync_threshold=task["sync_threshold"],
                        sync_window=task["sync_window_frac"] * task["t_max"])
    write_atomically(task["out_path"], buffer.getvalue())
    return row


def write_summary(run_dir, out_csv):
    """
    Rebuilds the summary table from every run file on disk.

    Args:
        run_dir (str or Path): The runs folder.
        out_csv (str or Path): The summary file to write.

    Returns:
        int: The number of rows written.

    Structure:
        Reads the scalar results of each run file and sorts the rows by graph,
        beta_eff and replicate. File names do not record t_max, dt or the
        seed, so it warns when the files were made with different settings.
        It then writes the table atomically with the csv module.
    """
    rows, settings = [], set()
    for path in Path(run_dir).glob("graph_*_beta_*_rep_*.npz"):
        run = load_npz(path)
        rows.append({k: run[k] for k in SUMMARY_FIELDS})
        settings.add(tuple(run.get(k) for k in SETTING_KEYS))
    if len(settings) > 1:
        print(f"warning: run files mix {len(settings)} settings of {SETTING_KEYS}.", flush=True)
    rows.sort(key=lambda r: (r["graph_id"], r["beta_eff"], r["rep"]))
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=SUMMARY_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    write_atomically(out_csv, text.getvalue().encode())
    return len(rows)


def build_tasks(args, run_dir):
    """
    Lists the runs to perform.

    Args:
        args (argparse.Namespace): The sweep settings.
        run_dir (Path): The runs folder.

    Returns:
        list: One task dict per run, skipping existing files when resuming.

    Raises:
        SystemExit: If no graph files are found, if a requested graph id has
            no file, or if dt is too large for a graph's maximum degree.

    Structure:
        Loads each graph file once, checks the Euler stability bound
        dt * nu * max_degree < 1 before any work starts, and adds one task per
        (beta_eff, replicate) pair. Requested ids without a file stop the
        sweep, so an off-by-one cluster array index cannot pass silently.
    """
    settings = {k: getattr(args, k) for k in ("seed", "t_max", "dt", "record_dt", "n_snaps",
                                              "burn_frac", "sync_threshold", "sync_window_frac")}
    paths = sorted(Path(args.graph_dir).glob("graph_*.npz"))
    if not paths:
        raise SystemExit(f"no graph files in {args.graph_dir}; "
                         "run python -m experiments.generate_graphs first.")
    tasks, found = [], set()
    for path in paths:
        g = load_npz(path)
        found.add(g["graph_id"])
        if args.graphs and g["graph_id"] not in args.graphs:
            continue
        if args.dt * NU * np.diff(g["indptr"]).max() >= 1.0:
            raise SystemExit(f"--dt {args.dt} is unstable for graph {g['graph_id']}; "
                             "need dt * max_degree < 1.")
        for beta in args.betas:
            for rep in range(args.reps):
                out_path = run_path(run_dir, g["graph_id"], beta, rep)
                if not (args.resume and out_path.exists()):
                    tasks.append(dict(settings, graph_path=str(path), out_path=str(out_path),
                                      beta_eff=beta, rep=rep))
    missing = set(args.graphs or ()) - found
    if missing:
        raise SystemExit(f"no graph files for ids {sorted(missing)} in {args.graph_dir}.")
    return tasks


def iter_results(tasks, workers):
    """
    Runs tasks and yields their summary rows as they finish.

    Args:
        tasks (list): The task dicts.
        workers (int): The number of processes. One runs everything in this process.

    Yields:
        dict: One summary row per finished run, in completion order.

    Structure:
        Maps run_one over the tasks directly for one worker. Otherwise submits
        every task to a process pool. If a run fails, queued runs are cancelled,
        so the error surfaces after the runs in progress, not after all of them.
    """
    if workers == 1:
        yield from map(run_one, tasks)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, t) for t in tasks]
        try:
            for future in as_completed(futures):
                yield future.result()
        finally:
            for future in futures:
                future.cancel() #no-op for finished or running futures


def main(argv=None):
    """
    Runs the sweep and rebuilds the summary table.

    Args:
        argv (list, optional): Command-line arguments. Defaults to sys.argv.

    Returns:
        int: The number of rows in the summary table.

    Structure:
        Builds the task list, compiles the kernel once with a tiny run so that
        errors surface before any worker starts, then runs the tasks serially
        (one worker) or in a process pool. Finally rebuilds the summary from
        all run files.
    """
    args = parse_args(argv)
    run_dir = Path(args.out_dir) / "runs"
    if not args.summary_only:
        tasks = build_tasks(args, run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        if tasks:
            simulate_xy([0, 1, 2], [1, 0], [0.0, 1.0], 0.0, 0.02) #compiles or loads the cached kernel
        for i, row in enumerate(iter_results(tasks, args.workers), 1):
            print(f"[{i}/{len(tasks)}] graph {row['graph_id']:02d} beta {row['beta_eff']:g} "
                  f"rep {row['rep']}: r_eq = {row['r_eq']:.3f}, tau_sync = {row['tau_sync']:.1f}",
                  flush=True)
    n_rows = write_summary(run_dir, Path(args.out_dir) / "results_summary.csv")
    print(f"summary has {n_rows} runs", flush=True)
    return n_rows


if __name__ == "__main__":
    main()

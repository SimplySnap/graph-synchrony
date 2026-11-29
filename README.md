# graph-synchrony

Ecological oscillators on dispersal networks. The repository holds a
deterministic two-patch Rosenzweig–MacArthur experiment and a stochastic XY
(phase-reduced) pipeline. The pipeline studies how graph topology governs
synchronization, susceptibility and synchronization time.

## Setup

```bash
pip install -r requirements.txt
pytest
```

## Stochastic XY pipeline

The phases obey `dphi_i/dt = nu * sum_j A_ij sin(phi_j - phi_i) + xi_i`, with
`<xi_i xi_j> = 2 D_theta delta_ij delta(t - t')`. We set `nu = 1` and sweep
`beta_eff = nu / D_theta`. The Euler–Maruyama kernel is compiled with Numba and
runs on CSR arrays. Runs are spread over CPU processes, so no GPU is needed.

### 1. Generate the graph ensemble

```bash
python -m experiments.generate_graphs            #writes data/graphs/
```

This builds 32 connected graphs with n = 512 and fixed seeds (`1000 + graph_id`):

| ids   | family | details |
|-------|--------|---------|
| 0–5   | SBM    | 4 or 8 equal blocks; 1%, 5% or 20% of edges between blocks; exactly 1024 edges |
| 6–7   | Barabási–Albert | `m_ba = 2`, so 1020 edges |
| 8–22  | Watts–Strogatz | `k = 4`, 1024 edges, `p = np.geomspace(1e-3, 1, 16)[:15]` (p = 1 dropped to give 15 graphs) |
| 23    | ring   | cycle graph, 512 edges |
| 24–31 | RGG    | unit square; smallest radius that is connected and gives at least 1024 edges |

SBM graphs start from random spanning trees, so they are connected by
construction. The RGG radius is the longest edge of the Euclidean minimum
spanning tree, unless 1024 edges need a larger one. In practice, connectivity
needs radius 0.067–0.10, so the RGGs have 1745–3620 edges (⟨k⟩ ≈ 7–14) and the
1024-edge floor never applies. Therefore compare families using `mean_degree`
from the metadata table. Each graph file records the numpy and networkx
versions that built it, since seeded streams can change between releases.

Outputs:
- `data/graphs/graph_{id:02d}.npz`: `indptr`, `indices`, `pos` (layout),
  `laplacian_eigvals`, `graph_id`, `family`, `params_json`, `seed`, `n`.
- `data/graphs/graphs_metadata.csv`: `num_edges`, `mean_degree`, `max_degree`,
  `diameter`, `spectral_dim`, `clustering`, `triangle_count`,
  `eigenratio_global` (λ_n/λ_2), `lambda_2`, `spectral_gap`
  (max over 2 ≤ k ≤ 16 of λ_{k+1}/λ_k) and `gap_index` (the k at that maximum).

The spectral dimension uses the number of eigenvalues at or below λ, which
scales as λ^(d_s/2). We fit log j against log λ_j over the lowest 10% of nonzero
Laplacian eigenvalues (j = 1…51 for n = 512); d_s is twice the slope. Reference
values with this fit: a 512-ring gives 1.07 and a 32×32 torus gives 2.15.
Unit-square RGGs give about 1.4–1.8, partly because of the square's edges.
Expander-like graphs have no low-λ power law, so their d_s value is only
indicative. Likewise, `gap_index` signals modules only in graphs without
ring-like structure; a ring gives a gap near 4 at k = 3 from paired modes.

### 2. Run the XY sweep

```bash
python -m experiments.run_xy_sweep --workers 32                 #full sweep
python -m experiments.run_xy_sweep --graphs 0 8 23 --betas 0.5 2 --reps 2
python -m experiments.run_xy_sweep --resume                     #skip finished runs
python -m experiments.run_xy_sweep --summary-only               #rebuild the CSV
```

Defaults: `--betas 0.25 0.5 1 2 4`, `--reps 6`, `--t-max 5000`, `--dt 0.01`,
`--record-dt 0.5`, `--n-snaps 100`, `--burn-frac 0.5`, `--sync-threshold 0.8`,
`--sync-window-frac 0.05`, `--seed 2026`. `--workers` defaults to the cores the
job may use (capped by `SLURM_CPUS_PER_TASK`). Each run seeds itself from
`(seed, graph_id, beta_eff, rep)`, so results do not depend on the worker count.
The kernel caches its compiled code next to the source; if that folder is
read-only on the cluster, set `NUMBA_CACHE_DIR` to a writable path.

Outputs:
- `data/runs/graph_{id:02d}_beta_{beta}_rep_{rep}.npz`: `t`, `r_hat`, `r_edge`,
  `t_snaps`, `phi_snapshots` (float32, `(n_snaps, n)`), `phi_final` (unwrapped
  float64 phases at `t_max`), the scalar results and the run settings. Files are
  written atomically, so a killed job leaves no truncated run file.
- `data/results_summary.csv`: `graph_id, family, beta_eff, rep, r_eq,
  r_edge_eq, chi, tau_sync`. It is rebuilt from every run file on disk, so
  separate cluster jobs (for example one per `--graphs` id) merge into one table.
  For such job arrays, finish with one `--summary-only` job. It warns if the
  files mix different `t_max`, `dt`, seed or analysis settings.

Definitions: `r_eq` and `r_edge_eq` are post-burn-in means.
`chi = n * var(r_hat)` after burn-in. `tau_sync` is the first time `r_hat ≥ 0.8`
holds for a full window of 5% of `t_max`; it is `NaN` if never confirmed.

### 3. Plot and animate

```python
from synchrony.graphs import load_npz
from synchrony.visualize import animate_phases, plot_order_parameter

g = load_npz("data/graphs/graph_08.npz")
run = load_npz("data/runs/graph_08_beta_2_rep_0.npz")
plot_order_parameter([run], labels=["WS, beta 2"], filename="r_hat.png")
animate_phases(g["indptr"], g["indices"], run["phi_snapshots"], g["pos"],
               run["t_snaps"], filename="phases.gif")
```

Both helpers accept any CSR graph. Therefore they also work on small custom
graphs; use `synchrony.graphs.to_csr(G)` to convert one.

## Two-patch RMA experiment

```bash
python -m experiments.two_patch
```

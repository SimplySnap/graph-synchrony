# CLAUDE.md

## Code formatting

### Comments
- Write comments with no space after the marker: `//comment`, `#comment`.
- Single-line comments are lower case.

### Function docstrings
Directly beneath every function declaration, write a multi-line comment. It must contain:
1. A brief description of the function's purpose.
2. The inputs and outputs, as lists.
3. The basic structure of the implementation.

Use full sentences with correct grammar. Follow the language's docstring conventions.

Python:
```python
def area(length, width):
    """
    Calculates the area of a rectangle.

    Args:
        length (float): The length of the rectangle.
        width (float): The width of the rectangle.

    Returns:
        float: The calculated area of the rectangle.

    Structure:
        Multiplies the length by the width and returns the result.
    """
```

C++/CUDA and other compiled languages: put the docstring in this structure in `.h` and `.cuh` files. In `.cpp`, `.cu`, main files, etc., place the same structure inside the function body:
```cpp
__global__ void vectorAdd(const float *a, const float *b, float *c, int n) {
/**
 * @brief Computes the sum of two vectors on the GPU.
 *
 * @param a Pointer to the first input vector.
 * @param b Pointer to the second input vector.
 * @param c Pointer to the output vector.
 * @param n Number of elements in the vectors.
 *
 * @Structure of implementation
 * Each thread computes one index and adds a[i] + b[i] into c[i] if i < n.
 */
```

## Tests
- After any major addition or generation, add tests in `tests/`.
- Tests must cover: extreme parameter ranges, basic system behaviour, breaking parameters, and inter-component dynamics.

## Code size
- Be conservative with additions. Good documentation (per the schema above) is wanted; excess code is not, because it causes bloat.

## Git
- Never push changes to a GitHub repo. Instead, show the change and say where to find it.

## Communication style
- Use short, sharp sentences.
- Use linking adverbs (however, therefore, etc.) to aid readability.
- Avoid jargon in explanations.

# Project context: ecological oscillators on dispersal networks

Graduate statistical-physics project on ecological synchronization and persistence.

**Core question:** How does habitat-network structure permit migration-driven rescue without making population lows occur simultaneously across the entire landscape?

Starting point: a deterministic Rosenzweig–MacArthur (RMA) predator–prey model on two habitat patches, joined by two directed migration edges (one each way). Later extensions may include larger graphs, demographic stochasticity, environmental perturbations, and phase-reduced models. This section is context, not an instruction to implement future extensions. Parameter values, initial conditions, durations, perturbation protocols, and outputs will be specified separately.

## Notation (use consistently)
- `R_i`: resource/prey abundance or density in patch i.
- `P_i`: predator abundance or density in patch i.
- `N`: system-size/population-scaling parameter, reserved for a later stochastic formulation. Never use N for prey abundance, carrying capacity, or patch count.
- `n_patches`: number of habitat patches.
- `nu_ij`: per-individual migration rate from patch i to patch j.
- `mu`: prey consumption required per predator per unit time for maintenance. It is NOT a migration coefficient and NOT directly a mortality rate.
- `K`: resource carrying capacity, in the same units as R.
- `e`: conversion factor from consumption above maintenance into predator growth.
- `r`: intrinsic resource growth rate.
- `a`: maximum consumption per predator per unit time.
- `b`: half-saturation resource abundance/density.

## Local model
```
C(R) = a * R / (b + R)

dR_i/dt = r * R_i * (1 - R_i/K) - C(R_i) * P_i + resource_migration_i
dP_i/dt = e * (C(R_i) - mu) * P_i + predator_migration_i
```
- `C(R)` is consumption per predator per unit time; `mu` has the same units.
- To translate to a predator-mortality form, use `m = e * mu`.
- Keep abundance vs density conventions explicit and consistent. The stochastic count-to-density scaling, and how K scales with N, are not yet chosen.

## Graph and migration
- Use a NetworkX `DiGraph`. Nodes are habitat patches; directed edges are movement routes, NOT predator–prey interactions. Opposite-direction edges do not need a `MultiDiGraph`.
- Start with identical local parameters and symmetric migration. Both species initially share migration rates; keep species-specific rates easy to add.
- Weighted adjacency: `W[i, j] = nu_ij` (source i → destination j).
- Migration for either species' column vector x: `migration(x) = W.T @ x - W.sum(axis=1) * x` (immigration minus emigration; conserves totals under migration alone).
- Symmetric two-patch case: `migration_0 = nu * (x_1 - x_0)`, `migration_1 = nu * (x_0 - x_1)`.
- Rates are fixed parameters unless an experiment changes them. They are not redrawn each timestep.

## Numerical stack and organization
- NetworkX (graphs), NumPy (states, parameters, operators), SciPy `solve_ivp` (deterministic integration), Matplotlib (plots).
- Convert the graph to an array once, with explicit node ordering. Never traverse NetworkX objects inside the RHS.
- Internal state shape `(n_patches, 2)`, columns `[R, P]`; flatten for `solve_ivp`.
- Prefer accurate deterministic integration before stochastic simulation or an XY approximation.
- Keep local dynamics, migration, integration, and diagnostics separable.

## Scientific caveats
Motivating paper: Golmohammadi, Zarei, and Grilli, "Modeling Spatial Synchronization of Predator-Prey Oscillations via the XY Model under Demographic Stochasticity and Migration", https://arxiv.org/abs/2511.13501. We are not yet reproducing their parameterization or results exactly.
- Require an attracting limit cycle at each isolated node, not oscillatory transients or Lotka–Volterra's neutrally stable orbits.
- A community phase is a position along the whole predator–prey cycle, not a separate phase per species.
- Migration affects both timing and departures from the isolated cycle. A phase-only model assumes those departures are small; XY-like sinusoidal coupling is a further approximation, not a default.
- Phase synchronization and ecological persistence are separate observables.
- Very small deterministic abundances are not demographic extinctions. Threshold-based losses must be labeled quasi-extinction unless an explicit extinction mechanism exists.
- Identical patches with identical initial states stay synchronized, and migration terms vanish. Use different initial phases to test synchronization.
- Validate migration conservation, the uncoupled limit, and the synchronized solution before interpreting results.
- Future Gillespie: fixed per-individual `nu_ij` gives event propensity `nu_ij * X_i` for source count `X_i`. Derive any extra system-size scaling explicitly; do not copy it uncritically from the preprint.

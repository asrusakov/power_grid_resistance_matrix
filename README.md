# VLSI Power-Grid Resistance Matrix

Generator and solver example for the **resistive-mesh Laplacian** of a VLSI
power distribution network. The topology — orthogonal mesh per metal layer,
alternating wire directions, vias between layers — follows

> S. R. Nassif, *"Power Grid Analysis Benchmarks"* (IBM, IBMPG1–6 suite).

The single problem exposed by these files is **effective resistance**
between two nodes of the network:

```
   L v = b ,    b = e_a − e_b     ⇒    R_eff(a, b) = v[a] − v[b]
```

`L` is the pure mesh+via Laplacian; `b` is a unit current injection (`+1 A`
at node `a`, `−1 A` at node `b`).

---

## 1. The physical model

A power grid is modelled as a connected resistor network on one or more
orthogonal metal layers:

```
   layer L-1 (top)       ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─
                              │   via │   via
   layer ...            ─ ─ ─┴───────┴ ─ ─ ─ ─ ─
                              │       │
   layer 0  (bottom, M1) ────●───────●────────
```

- A **layer** is an `Nx × Ny` array of nodes.
- With 1 layer the layer carries both horizontal and vertical wires
  (a standard 2-D mesh).
- With ≥ 2 layers each layer carries wires in one direction only —
  horizontal on even-indexed layers, vertical on odd-indexed layers,
  matching the M1/M2/M3/… alternation of real designs.
- **Vias** of resistance `r_via` connect every `(x, y, k)` to
  `(x, y, k+1)` for `k = 0 … layers−2`.

Default values (from the paper's worked example):
`r_seg = 1.25 Ω`, `r_via = 0.1 Ω`. Per-edge conductances are
`g_seg = 1/r_seg = 0.8 S` and `g_via = 1/r_via = 10 S`.

---

## 2. The matrix L

`L` is the weighted graph Laplacian of the mesh+via graph:

```
   L[i, i]  =  Σ (conductances of resistors incident to i)
   L[i, j]  =  −(conductance of the resistor between i and j)     i ≠ j
              0                                                   otherwise
   ⇒  L · 1 = 0      (row sums are exactly zero)
```

Properties:

- **Symmetric.**
- **Sparse**, ≈ 5 non-zeros per row in a single-layer mesh, more with vias.
- **Off-diagonals are non-positive** (`−g_seg` or `−g_via`).
- **Positive semi-definite of rank n−1.** Its single zero eigenvalue has
  eigenvector `1 = (1, 1, …, 1)ᵀ` (no pinning to ground anywhere).
- **Connected** (the mesh+via graph is connected by construction), so the
  zero eigenvalue has algebraic multiplicity exactly 1.

The singularity is what makes the *physics* clean: `L` describes only
resistors, with no reference to any external voltage source.

---

## 3. From L to effective resistance

For a connected resistor network with Laplacian `L`, the **effective
resistance** between two distinct nodes `a` and `b` is defined by the
unit-injection thought experiment:

```
   inject  +1 A  at node a
   draw    +1 A  at node b
   solve  L v = e_a − e_b           ( any particular solution )
   R_eff(a, b)  =  v[a] − v[b]
```

Because `L` is singular, any particular solution suffices: the all-ones
null vector cancels out of the difference `v[a] − v[b]`.

The MATLAB driver picks the simplest particular solution — **grounding
node b**. Delete row/col `b` from `L` and entry `b` from the RHS. The
resulting `(n−1) × (n−1)` reduced Laplacian is SPD, factor it with sparse
Cholesky:

```matlab
keep        = true(n, 1);
keep(b_idx) = false;
L_red       = L(keep, keep);
rhs_red     = b(keep);              % the -1 at row b is dropped here
p           = amd(L_red);
R           = chol(L_red(p, p));    % SPD: CHOLMOD supernodal factor
v_red(p)    = R \ (R' \ rhs_red(p));
v(keep)     = v_red;                % v(b_idx) = 0  (grounded)
R_eff       = v(a_idx) - v(b_idx);
```

Equivalently with the Moore–Penrose pseudo-inverse,
`R_eff(a, b) = (e_a − e_b)ᵀ L⁺ (e_a − e_b)`.

Sanity check (the chain preset):
- `N5` is a 5-node chain of 4 resistors of 1.25 Ω →
  `R_eff(1, 5) = 4 · 1.25 = 5 Ω`, **exact**.

For all other presets the generator computes a reference value with
`scipy.sparse.linalg.spsolve` on the grounded Laplacian and stores it in
`pg_<name>.meta.txt`; the MATLAB driver checks against this reference
and prints the relative error.

---

## 4. Files written per preset

For each preset name `<NAME>` (e.g. `N5`, `N20`, `N200`, `N1k`, `N1M`)
the generator emits **three** files into the output directory:

| file                  | contents                                         |
|-----------------------|--------------------------------------------------|
| `pg_<NAME>.L.txt`     | triplet `i j val` for the Laplacian `L`          |
| `pg_<NAME>.b.txt`     | one value per line, RHS `e_a − e_b` for `L v = b`|
| `pg_<NAME>.meta.txt`  | `key = value` metadata (see below)               |

### Triplet (matrix) format

Plain ASCII, one nonzero per line, three whitespace-separated columns,
**1-indexed** (so it loads straight into MATLAB):

```
   i   j   val
```

By default the full matrix is written (both upper and lower triangles).
Pass `--upper-only` to halve the file size; the MATLAB loader detects
upper-only files and symmetrises automatically. Diagonal entries appear
once.

The file has **no header line** — `np.savetxt` writes only the data,
and both MATLAB `load()` and Python `np.loadtxt` accept it directly.

### Vector format

Plain ASCII, one value per line, in row order. `numel(b) == n`. The RHS
has only two nonzeros: `+1` at row `a` and `−1` at row `b`.

### Metadata format

Plain ASCII, one `key = value` per line:

```
   name            = N1k
   nx              = 25
   ny              = 20
   layers          = 2
   n               = 1000
   r_seg_ohm       = 1.25
   r_via_ohm       = 0.1
   reff_a_1idx     = 1
   reff_b_1idx     = 500
   reff_reference  = 5.171588353        (or 'nan' if N was too large)
```

`reff_a_1idx` and `reff_b_1idx` are the 1-indexed nodes used to build
the unit-injection RHS — the opposite layer-0 corners.

---

## 5. Sparse storage end-to-end

Nothing in the pipeline materialises an `n × n` dense matrix:

| stage                       | storage                                              |
|-----------------------------|------------------------------------------------------|
| edge construction (Python)  | COO triplets in numpy arrays, single CSR build       |
| diagonal addition           | `scipy.sparse.diags + A` (stays sparse)              |
| symmetry / row-sum verify   | sparse `L − Lᵀ`, sparse row-sum                      |
| connectivity check          | `scipy.sparse.csgraph.connected_components`          |
| reference R_eff             | `scipy.sparse.linalg.spsolve` on grounded reduced L  |
| triplet write               | `np.savetxt` in 200 k-row chunks                     |
| MATLAB load                 | `sparse(i, j, val, n, n)`                            |
| MATLAB solve                | `amd` reordering + sparse `chol` (CHOLMOD supernodal)|

Only the RHS vector and the diagonal of `L` are dense, of length `n`.
For `N = 1 000 000` that is 16 MB — unavoidable, and tiny next to the
`~4·N` nonzero matrix entries.

---

## 6. Usage

### Generate matrices (Python ≥ 3.9, numpy + scipy)

```bash
# default: emit N5, N20, N200, N1k into ./data
python pg_matrix.py

# include the 1M case (slower; ~50 MB of text file for L.txt):
python pg_matrix.py --sizes N5 N20 N200 N1k N1M

# upper-triangle-only output to halve disk:
python pg_matrix.py --upper-only
```

The generator verifies each matrix (symmetry, single connected component,
zero row-sum to machine precision) and computes a reference `R_eff` for
sizes up to ~200 k.

### Solve in MATLAB

```matlab
edit solve_pg.m       % set 'name' to the preset you want
solve_pg              % runs the grounded-Laplacian Cholesky solve
```

The script independently solves `L v = b` via the grounding trick, then
cross-checks against the Python reference.

---

## 7. Preset sizes

| name   | `nx × ny × layers` | n         | nnz of L  | use                              |
|--------|-------------------:|----------:|----------:|----------------------------------|
| `N5`   |   5 × 1 × 1        |     5     |     13    | hand-checkable chain             |
| `N20`  |   5 × 4 × 1        |    20     |     82    | tiny 2-D mesh                    |
| `N200` |  10 × 10 × 2       |   200     |    760    | 2-layer mesh with vias           |
| `N1k`  |  25 × 20 × 2       | 1 000     |  3 910    | 2-layer mesh                     |
| `N1M`  | 500 × 500 × 4      | 1 000 000 | ~4·10⁶    | full benchmark scale (4 layers)  |

The `N1M` case writes ~50 MB of text data; expect about a minute of
generation time on a modern laptop. Its reference `R_eff` is skipped
(`reff_reference = nan` in the meta file) because a direct sparse solve
at that size in SciPy is too slow to be useful for a sanity reference —
the MATLAB AMD + CHOLMOD path is the recommended large-N solver.

---

## License

Copyright (C) 2026 power_grid_resistance_matrix contributors.

This program is free software: you can redistribute it and/or modify it
under the terms of the GNU General Public License version 3 as published
by the Free Software Foundation. See [`LICENSE`](LICENSE) for the full
license text.

This program is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General
Public License for more details.

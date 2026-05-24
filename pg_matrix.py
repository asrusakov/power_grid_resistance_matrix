# Copyright (C) 2026  power_grid_resistance_matrix contributors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
Resistive-mesh Laplacian generator for VLSI power-grid topologies.

For each preset size N this script writes THREE files into the output dir:

  pg_<name>.L.txt     singular resistive Laplacian L (mesh + vias)
  pg_<name>.b.txt     unit-injection RHS  b = e_a - e_b
  pg_<name>.meta.txt  key-value metadata: nx, ny, layers, r_seg, r_via,
                      reff_a_1idx, reff_b_1idx, reff_reference, ...

The matrix L is symmetric positive *semi*definite (rank n-1, null space =
span of the all-ones vector). Effective resistance between nodes a, b is

    R_eff(a, b) = v[a] - v[b]    where  L v = e_a - e_b

with the singular system solved by grounding one node (the MATLAB driver
grounds node b, factors the (n-1)x(n-1) SPD reduced Laplacian with Cholesky).

Topology rules
--------------
- A 'layer' is an Nx-by-Ny array of nodes.
- For layers == 1 the single layer carries both horizontal and vertical
  edges (a standard 2-D mesh).
- For layers >= 2 each layer carries wires in ONE direction only --
  horizontal on even-indexed layers, vertical on odd-indexed layers --
  mirroring the M1/M2/M3/... alternation of real designs.
- A via resistor connects every (x,y,k) to (x,y,k+1) for k = 0..layers-2.

Storage format
--------------
- Matrix:  plain text, three columns "i j val", one nonzero per line,
           1-indexed for direct MATLAB load. Full matrix (not upper-only)
           unless --upper-only is passed.
- Vector:  plain text, one value per line, in row order.
- Meta:    plain text, "key = value" per line.

Reference: S. R. Nassif, 'Power Grid Analysis Benchmarks' (IBM, IBMPG1-6).
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csg
import scipy.sparse.linalg as spla


# ------------------------------------------------------------------ config

@dataclass
class PGConfig:
    nx: int
    ny: int
    layers: int = 1
    r_seg: float = 1.25       # ohm per wire segment        (paper example)
    r_via: float = 0.1        # ohm per inter-layer via

    @property
    def n(self) -> int:
        return self.nx * self.ny * self.layers


# ------------------------------------------------------------------ build

def _add_edges(buf, a, b, g):
    """Append symmetric off-diagonal -g entries for the edges (a,b)."""
    buf["row"].append(np.concatenate([a, b]))
    buf["col"].append(np.concatenate([b, a]))
    buf["val"].append(np.full(2 * a.size, -g, dtype=np.float64))


def build(cfg: PGConfig):
    """Return the resistive Laplacian L (CSR, symmetric PSD, rank n-1)."""
    nx, ny, L = cfg.nx, cfg.ny, cfg.layers
    if nx < 1 or ny < 1 or L < 1:
        raise ValueError("nx, ny, layers must be >= 1")

    npl = nx * ny
    n   = L * npl
    g_seg = 1.0 / cfg.r_seg
    g_via = 1.0 / cfg.r_via

    buf = {"row": [], "col": [], "val": []}

    def lid(ix, iy, k):
        return k * npl + iy * nx + ix

    # in-layer edges ---------------------------------------------------
    for k in range(L):
        if L == 1:
            do_h = nx > 1
            do_v = ny > 1
        else:
            do_h = (k % 2 == 0) and (nx > 1)
            do_v = (k % 2 == 1) and (ny > 1)

        if do_h:
            iy = np.repeat(np.arange(ny), nx - 1)
            ix = np.tile(np.arange(nx - 1), ny)
            a  = lid(ix, iy, k)
            _add_edges(buf, a, a + 1, g_seg)

        if do_v:
            iy = np.repeat(np.arange(ny - 1), nx)
            ix = np.tile(np.arange(nx), ny - 1)
            a  = lid(ix, iy, k)
            _add_edges(buf, a, a + nx, g_seg)

    # vias between consecutive layers (every (x,y)) -------------------
    for k in range(L - 1):
        a = k * npl + np.arange(npl, dtype=np.int64)
        _add_edges(buf, a, a + npl, g_via)

    rows = np.concatenate(buf["row"]) if buf["row"] else np.empty(0, np.int64)
    cols = np.concatenate(buf["col"]) if buf["col"] else np.empty(0, np.int64)
    vals = np.concatenate(buf["val"]) if buf["val"] else np.empty(0, np.float64)

    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))

    # diag = +sum of incident conductances (Laplacian rule):
    # off-diag row sum is -sum(g), so diag = -row_sum(A).
    diag = -np.asarray(A.sum(axis=1)).ravel()
    return (A + sp.diags(diag)).tocsr()


# ----------------------------------------------------- R_eff endpoints

def reff_endpoints(cfg: PGConfig) -> tuple[int, int]:
    """Canonical (a, b) pair: layer-0 opposite corners.

    0-indexed internally; stored 1-indexed in the meta and RHS files.
    """
    a = 0
    b = cfg.nx * cfg.ny - 1
    return a, b


def reff_rhs(cfg: PGConfig) -> np.ndarray:
    """RHS for unit current injection: +1 at node a, -1 at node b."""
    a, b = reff_endpoints(cfg)
    v = np.zeros(cfg.n, dtype=np.float64)
    v[a] = +1.0
    v[b] = -1.0
    return v


def effective_resistance(L, a: int, b: int,
                         max_n_direct: int = 200_000) -> Optional[float]:
    """Compute R_eff(a, b) by grounding node b and solving the reduced system.

    Returns None for n > max_n_direct (direct sparse solve is too expensive
    for a reference value; the MATLAB driver uses AMD + sparse Cholesky on
    the (n-1) x (n-1) reduced matrix, which scales much better).
    """
    n = L.shape[0]
    if n > max_n_direct:
        return None
    keep  = np.r_[0:b, b + 1:n]
    L_red = (L.tocsc())[keep][:, keep]
    rhs   = np.zeros(n, dtype=np.float64)
    rhs[a] = +1.0
    rhs[b] = -1.0
    v_red = spla.spsolve(L_red, rhs[keep])
    v          = np.zeros(n, dtype=np.float64)
    v[keep]    = v_red
    return float(v[a] - v[b])


# ------------------------------------------------------------------ I/O

def write_triplets(L, path: str, upper_only: bool = False,
                   chunk: int = 200_000) -> None:
    """Write sparse nonzeros as 'i j val' (1-indexed). Sparse end-to-end."""
    L = L.tocoo(copy=False)
    r, c, v = L.row, L.col, L.data
    if upper_only:
        m = r <= c
        r, c, v = r[m], c[m], v[m]
    nz = v != 0.0
    r, c, v = r[nz] + 1, c[nz] + 1, v[nz]

    # Chunked np.savetxt keeps peak string-buffer RAM at O(chunk) instead of
    # O(nnz), important for the N1M case (~4M lines).
    with open(path, "wb", buffering=1 << 20) as f:
        for s in range(0, r.size, chunk):
            e = min(s + chunk, r.size)
            block = np.column_stack((r[s:e], c[s:e], v[s:e]))
            np.savetxt(f, block, fmt="%d %d %.10g")


def write_vector(b: np.ndarray, path: str) -> None:
    with open(path, "wb", buffering=1 << 20) as f:
        np.savetxt(f, b, fmt="%.10g")


def write_meta(path: str, items: dict) -> None:
    with open(path, "w") as f:
        for k, v in items.items():
            f.write(f"{k} = {v}\n")


# ------------------------------------------------------------------ verify

def verify(L):
    """Quick structural sanity checks. All operations stay sparse."""
    n = L.shape[0]
    sym_err = float(abs(L - L.T).max()) if n > 0 else 0.0

    # off-diagonal sparse adjacency (sparse subtract, no LIL densification)
    diag = L.diagonal()
    A = L - sp.diags(diag, format="csr")
    A.eliminate_zeros()
    nc, _ = csg.connected_components(A, directed=False)

    # For a pure Laplacian: diag(L) = -row_sum_offdiag, so row_sum(L) == 0
    # for every row. Verifying this also doubles as a sanity check on the
    # Laplacian rule used in build().
    row_sum = np.asarray(L.sum(axis=1)).ravel()
    laplacian_residual = float(np.abs(row_sum).max())

    return dict(n=n, nnz=int(L.nnz),
                symmetric_max_err=sym_err,
                components=int(nc),
                laplacian_row_sum_max_abs=laplacian_residual)


# ------------------------------------------------------------------ presets

# nx*ny*layers exactly equals N. For N > 100 we use >= 2 metal layers.
PRESETS = {
    "N5":   PGConfig(nx=5,    ny=1,    layers=1),
    "N20":  PGConfig(nx=5,    ny=4,    layers=1),
    "N200": PGConfig(nx=10,   ny=10,   layers=2),
    "N1k":  PGConfig(nx=25,   ny=20,   layers=2),
    "N1M":  PGConfig(nx=500,  ny=500,  layers=4),
}


# ------------------------------------------------------------------ CLI

def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--out", default="data", help="output directory")
    ap.add_argument(
        "--sizes", nargs="*", default=["N5", "N20", "N200", "N1k"],
        help="subset of: " + " ".join(PRESETS.keys()) + "  (N1M opt-in)",
    )
    ap.add_argument(
        "--upper-only", action="store_true",
        help="write only upper-triangular triplets (saves ~2x disk)",
    )
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)

    for name in args.sizes:
        if name not in PRESETS:
            raise SystemExit(f"unknown preset {name!r}; "
                             f"choose from {list(PRESETS)}")
        cfg = PRESETS[name]
        n   = cfg.n
        print(f"[{name}] nx={cfg.nx} ny={cfg.ny} layers={cfg.layers} n={n}")

        L = build(cfg)
        info = verify(L)
        print(f"  L:  nnz={info['nnz']}  components={info['components']}"
              f"  sym_err={info['symmetric_max_err']:.1e}"
              f"  row_sum_max_abs={info['laplacian_row_sum_max_abs']:.1e}")
        if info["components"] != 1:
            raise SystemExit(f"matrix {name} has {info['components']} "
                             "disconnected components")

        a, b   = reff_endpoints(cfg)
        rhs_b  = reff_rhs(cfg)
        r_eff  = effective_resistance(L, a, b)
        r_eff_str = "skipped (N too large)" if r_eff is None else f"{r_eff:.10g}"
        print(f"  R_eff(node {a+1}, node {b+1}) = {r_eff_str} ohm")

        lpath = os.path.join(args.out, f"pg_{name}.L.txt")
        bpath = os.path.join(args.out, f"pg_{name}.b.txt")
        mpath = os.path.join(args.out, f"pg_{name}.meta.txt")
        write_triplets(L, lpath, upper_only=args.upper_only)
        write_vector(rhs_b, bpath)
        write_meta(mpath, {
            "name":           name,
            "nx":             cfg.nx,
            "ny":             cfg.ny,
            "layers":         cfg.layers,
            "n":              cfg.n,
            "r_seg_ohm":      cfg.r_seg,
            "r_via_ohm":      cfg.r_via,
            "reff_a_1idx":    a + 1,
            "reff_b_1idx":    b + 1,
            "reff_reference": ("nan" if r_eff is None else f"{r_eff:.10g}"),
        })
        print(f"  wrote {lpath} ({os.path.getsize(lpath)/1e6:.1f} MB)")
        print(f"  wrote {bpath}")
        print(f"  wrote {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

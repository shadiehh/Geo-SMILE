"""Li (2024) kernel GeoShapley, same arithmetic, hoisted out of the per-reference loop.

A copy of `geoshapley_provenance/vendor/geoshapley_2024.py` -- the 2024 estimator, which is the
one the paper is required to use. Nothing in that file is modified; this is a separate
implementation whose outputs are asserted equal to it by `test_fast_equivalence.py`.

WHY. The 2024 code rebuilds, for every (explained row x reference) pair, quantities that depend
only on k: the coalition matrix Z, the Shapley kernel weights, and therefore Z'W and Z'WZ. At
Hull's k=9 that is a 1,024-iteration Python loop plus a 1,024x1,024 `np.diag(weights)`
allocation, repeated 4,704 x 100 = 470,400 times. Measured cost on the refit 9-player model:
6.0 s per explained row, i.e. 7.9 h for the panel.

WHAT IS HOISTED (all of it provably row-independent):
  * the powerset, Z, and `weights`               -- functions of k alone
  * `ZTw = Z.T * weights`                        -- replaces `np.dot(Z.T, np.diag(weights))`,
    which is O(2^(2k+2)) in memory for no reason. The two are bitwise identical: the dot product
    sums Z.T[i,c] * diag[c,j] over c, and every term except c == j is exactly zero.
    This allocation is what made the earlier Seattle/Hull run die with exit 139.
  * `A = ZTw @ Z`                                -- the WLS normal matrix
  * `Vmask`, a boolean (2^(k+1), M) table saying which columns a coalition takes from x rather
    than from the reference. Derived with the original loop's own logic, so it reproduces it.

WHAT IS NOT CHANGED. The normal equations are still solved with `np.linalg.solve(A, ZTw @ y)`,
not by forming A^-1, so the numerical path is the same one the 2024 code takes. Averaging over
the background is still a plain mean of the per-reference solutions.

The remaining win is batching: all `n_background` design matrices for one row are stacked into a
single `predict_f` call, so the model sees 100 x 1,024 rows at once instead of 100 calls of
1,024. That is where most of the speedup comes from, and it changes nothing about the estimand.
"""
from __future__ import annotations

import itertools
from math import ceil

import numpy as np
import pandas as pd
import scipy.special
from joblib import Parallel, delayed
from tqdm.auto import tqdm


def _powerset(iterable):
    s = list(iterable)
    return itertools.chain.from_iterable(itertools.combinations(s, r) for r in range(len(s) + 1))


def _shapley_kernel(M: int, s: int) -> float:
    if s == 0 or s == M:
        return 100000000
    return (M - 1) / (scipy.special.binom(M, s) * s * (M - s))


class GeoShapleyExplainerFast:
    def __init__(self, predict_f, background=None, g: int = 2, ref_batch: int = 25):
        self.predict_f = predict_f
        self.background = np.asarray(background, dtype=float)
        self.g = g
        self.n, self.M = self.background.shape
        self.k = self.M - g
        self.ref_batch = max(1, int(ref_batch))   # caps peak memory; see _phi_row
        self._build()

    def _build(self) -> None:
        """Z, weights and the x/reference column mask -- exactly the 2024 loop, run once."""
        k, M = self.k, self.M
        nco = 2 ** (k + 1)
        Z = np.zeros((nco, 2 * k + 2))
        Z[:, -1] = 1                                  # intercept
        weights = np.zeros(nco)
        take_x = np.zeros((nco, M), dtype=bool)

        for i, s in enumerate(_powerset(range(k + 1))):
            s = list(s)
            Z[i, s] = 1
            take_x[i, s] = True                       # mirrors V[i, s] = x[s]
            if k in s:                                # location player in the coalition
                take_x[i, (k + 1):] = True            # mirrors V[i, (k+1):] = x[(k+1):]
                if len(s) > 1:                        # mark the interaction columns
                    for j in s:
                        if j < k:
                            Z[i, k + 1 + j] = 1
            weights[i] = _shapley_kernel(k + 1, len(s))

        self.Z, self.weights, self.take_x = Z, weights, take_x
        # `np.ascontiguousarray` is not cosmetic. `Z.T * weights` is bitwise identical to the
        # 2024 code's `np.dot(Z.T, np.diag(weights))` but comes out as a non-C-contiguous view,
        # and BLAS then accumulates `A = ZTw @ Z` in a different order, shifting entries of
        # magnitude 1e8 by 2.98e-08 (relative machine epsilon). `A` has cond ~ 6.6e9 because
        # `_shapley_kernel` returns 1e8 for the empty and full coalitions, so that last bit is
        # amplified into the 7th significant digit of every phi. Copying to the layout the
        # reference's `np.dot` returns makes `A` bitwise equal and the equivalence test exact.
        self.ZTw = np.ascontiguousarray(Z.T * weights)
        self.A = self.ZTw @ Z
        self.n_coalitions = nco

    def _phi_row(self, x: np.ndarray) -> np.ndarray:
        """Mean over the background of the per-reference WLS solution, for one explained row.

        The solve stays inside a per-reference loop, one `matvec` per reference, because that is
        what the 2024 code does: a batched `solve` with the references as columns of the right-hand
        side is matrix-matrix rather than matrix-vector and accumulates in a different order, which
        `A`'s cond ~ 6.6e9 (see `_build`) amplifies into the 7th significant digit. The expensive
        part -- the model call -- is batched across all references, and that is where the speedup
        comes from, so keeping the solve unbatched costs almost nothing.

        References are batched `ref_batch` at a time rather than all at once. Materialising all of
        them gave a (n_background, nco, M) float64 array -- 8.6 MB at n=100, k=9 -- which the
        model's own DataFrame conversion then copies again in Fortran order, per joblib worker.
        That is small in isolation and still died with `_ArrayMemoryError` when another experiment
        was running on the same machine, so peak memory here is bounded by `ref_batch` instead of
        by the background size. Batching does not touch the arithmetic: each reference's solve is
        independent and they are summed in the same index order either way.
        """
        x = np.asarray(x, dtype=float)
        nco, M, nb = self.n_coalitions, self.M, self.ref_batch
        phi = np.zeros(2 * self.k + 2)
        for start in range(0, self.n, nb):
            refs = self.background[start:start + nb]
            # (n_refs, nco, M): take x where the coalition includes the player, else the reference
            V = np.where(self.take_x[None, :, :], x[None, None, :], refs[:, None, :])
            y = np.asarray(self.predict_f(V.reshape(-1, M)), dtype=float).reshape(len(refs), nco)
            del V
            for i in range(len(refs)):
                phi = phi + np.linalg.solve(self.A, self.ZTw @ y[i])
        return phi / self.n

    def explain(self, X_geo, n_jobs: int = -1, batch_rows: int = 1):
        """Explain the rows of `X_geo`; returns the same tuple layout as the 2024 class."""
        self.X_geo = X_geo
        values = np.asarray(X_geo.values if hasattr(X_geo, "values") else X_geo, dtype=float)
        n, M = values.shape
        if M != self.M:
            raise ValueError(f"X_geo has {M} columns, background has {self.M}")

        if n_jobs in (1, None):
            phis = [self._phi_row(values[i]) for i in tqdm(range(n))]
        else:
            phis = Parallel(n_jobs=n_jobs)(
                delayed(self._phi_row)(values[i]) for i in tqdm(range(n))
            )
        phi = np.vstack(phis)

        k = self.k
        base_value = float(phi[0, -1])
        geoshap_values = phi[:, :-1]
        return GeoShapleyResultsFast(self, base_value, geoshap_values[:, :k],
                                     geoshap_values[:, k], geoshap_values[:, (k + 1):])


class GeoShapleyResultsFast:
    """Minimal stand-in for the 2024 GeoShapleyResults: the four arrays the callers read."""

    def __init__(self, explainer, base_value, primary, geo, geo_intera):
        self.explainer = explainer
        self.base_value = base_value
        self.primary = primary
        self.geo = geo
        self.geo_intera = geo_intera

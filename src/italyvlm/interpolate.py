"""Spatial interpolation of vertical velocities with honest (spatially blocked) validation.

Two interpolators are compared:

* **Gaussian process** (Matérn covariance + nugget, hyper-parameters by maximum
  likelihood, per-station measurement variance on the diagonal). This is
  simple kriging with an estimated covariance model, and it returns a
  prediction standard deviation.
* **Inverse-distance weighting** as a baseline.

Random K-fold cross-validation would leak information: neighbouring stations
share signal, so a held-out station's neighbours sit in the training set.
Stations are therefore grouped into square blocks (default 75 km) and whole
blocks are held out (Roberts et al. 2017, Ecography 40).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import GroupKFold


class CenteredGP:
    """GP on mean-removed data, so per-station variances stay in physical units (mm/yr)^2.

    (scikit-learn's ``normalize_y=True`` would rescale the targets but not ``alpha``.)
    """

    def __init__(self, gp: GaussianProcessRegressor):
        self.gp = gp
        self.offset = 0.0

    def fit(self, X, y):
        self.offset = float(np.median(y))
        self.gp.fit(X, np.asarray(y) - self.offset)
        return self

    def predict(self, X, return_std: bool = False):
        if return_std:
            m, s = self.gp.predict(X, return_std=True)
            return m + self.offset, s
        return self.gp.predict(X) + self.offset

    @property
    def kernel_(self):
        return self.gp.kernel_


def make_gp(length_scale_km: float, nu: float, sigma: np.ndarray, seed: int = 0) -> CenteredGP:
    """Matérn x amplitude + nugget. The nugget captures site-specific motion that a
    regional field can't represent (monument, very local subsidence), on top of each
    station's own MIDAS uncertainty passed as ``alpha``."""
    kernel = (ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=length_scale_km, length_scale_bounds=(5, 1000), nu=nu)
              + WhiteKernel(0.3, (1e-2, 25)))
    gp = GaussianProcessRegressor(kernel=kernel, alpha=np.asarray(sigma) ** 2, normalize_y=False,
                                  n_restarts_optimizer=3, random_state=seed)
    return CenteredGP(gp)


def idw(xy_train, v_train, xy_pred, power: float = 2.0, k: int = 12) -> np.ndarray:
    tree = cKDTree(xy_train)
    k = min(k, len(xy_train))
    d, j = tree.query(xy_pred, k=k)
    d = np.atleast_2d(d)
    j = np.atleast_2d(j)
    w = 1.0 / np.maximum(d, 1e-6) ** power
    return np.sum(w * v_train[j], axis=1) / np.sum(w, axis=1)


def spatial_blocks(xy_km: np.ndarray, block_km: float) -> np.ndarray:
    ij = np.floor(xy_km / block_km).astype(int)
    _, groups = np.unique(ij, axis=0, return_inverse=True)
    return groups.ravel()


@dataclass
class CVResult:
    method: str
    rmse: float
    mae: float
    bias: float
    coverage_2sigma: float | None
    predictions: np.ndarray


def block_cv(xy_km, v, s, block_km: float, folds: int, gp_kw: dict, idw_kw: dict) -> list[CVResult]:
    groups = spatial_blocks(xy_km, block_km)
    n_folds = min(folds, len(np.unique(groups)))
    pred = {"Gaussian process": np.full(len(v), np.nan), "IDW": np.full(len(v), np.nan),
            "Global median": np.full(len(v), np.nan)}
    gp_std = np.full(len(v), np.nan)
    for tr, te in GroupKFold(n_splits=n_folds).split(xy_km, v, groups):
        gp = make_gp(sigma=s[tr], **gp_kw).fit(xy_km[tr], v[tr])
        m, sd = gp.predict(xy_km[te], return_std=True)
        pred["Gaussian process"][te] = m
        gp_std[te] = np.sqrt(sd**2 + s[te] ** 2)
        pred["IDW"][te] = idw(xy_km[tr], v[tr], xy_km[te], **idw_kw)
        pred["Global median"][te] = np.median(v[tr])
    out = []
    for name, p in pred.items():
        r = p - v
        cov = float(np.mean(np.abs(r) <= 2 * gp_std)) if name == "Gaussian process" else None
        out.append(CVResult(name, float(np.sqrt(np.mean(r**2))), float(np.mean(np.abs(r))), float(np.mean(r)),
                            cov, p))
    return out


def regular_grid(bounds_km, step_km: float):
    xmin, ymin, xmax, ymax = bounds_km
    xs = np.arange(np.floor(xmin / step_km) * step_km, xmax + step_km, step_km)
    ys = np.arange(np.floor(ymin / step_km) * step_km, ymax + step_km, step_km)
    return xs, ys

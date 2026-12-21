"""Lightweight site (scanner) harmonisation for connectivity edge features.

ABIDE pools ~20 acquisition sites, and models easily learn the site instead of the
diagnosis. ``SiteHarmonizer`` is a ComBat-style location/scale adjustment without the
empirical-Bayes step: for every edge it fits

    x = mu_site + beta * diagnosis + e,   e ~ (0, sigma_site^2)

removes ``mu_site`` and rescales ``e`` to the pooled residual scale, while keeping the
diagnosis effect ``beta`` (so the site offset is not confused with the label even when
class balance differs between sites). Everything is fitted on the training split only;
applying it needs the site of a subject but never the label.
"""

from __future__ import annotations

import numpy as np

_POOLED = "__pooled__"


class SiteHarmonizer:
    def __init__(self, min_site_size: int = 8, eps: float = 1e-6):
        self.min_site_size = min_site_size
        self.eps = eps

    def fit(self, X: np.ndarray, sites, y: np.ndarray) -> "SiteHarmonizer":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        sites = np.asarray(sites).astype(str)

        uniq, counts = np.unique(sites, return_counts=True)
        small = {s for s, c in zip(uniq, counts) if c < self.min_site_size}
        keys = np.array([_POOLED if s in small else s for s in sites])
        groups = np.unique(keys)

        Xc = np.empty_like(X)
        yc = np.empty_like(y)
        for g in groups:
            m = keys == g
            Xc[m] = X[m] - X[m].mean(axis=0)
            yc[m] = y[m] - y[m].mean()

        denom = max(float((yc**2).sum()), self.eps)
        self.beta_ = (yc[:, None] * Xc).sum(axis=0) / denom
        resid = Xc - self.beta_ * yc[:, None]

        n, n_groups = len(X), len(groups)
        self.sigma_pool_ = np.sqrt((resid**2).sum(axis=0) / max(n - n_groups - 1, 1)) + self.eps
        self.mu_global_ = X.mean(axis=0) - self.beta_ * y.mean()

        self.mu_: dict[str, np.ndarray] = {}
        self.sigma_: dict[str, np.ndarray] = {}
        for g in groups:
            m = keys == g
            n_g = int(m.sum())
            if n_g < 3:  # too few samples for a scale estimate: keep identity scaling
                self.mu_[g] = X[m].mean(axis=0) - self.beta_ * y[m].mean()
                self.sigma_[g] = self.sigma_pool_
                continue
            self.mu_[g] = X[m].mean(axis=0) - self.beta_ * y[m].mean()
            self.sigma_[g] = (
                np.sqrt((resid[m] ** 2).sum(axis=0) / max(n_g - 2, 1)) + self.eps
            )
        self.known_ = set(uniq) - small
        return self

    def transform(self, X: np.ndarray, sites) -> np.ndarray:
        X = np.asarray(X)
        sites = np.asarray(sites).astype(str)
        out = np.empty(X.shape, dtype=np.float32)
        keys = np.array(
            [s if s in self.known_ else (_POOLED if _POOLED in self.mu_ else "") for s in sites]
        )
        for g in np.unique(keys):
            m = keys == g
            if g == "":  # unseen site and no pooled group: only centre globally
                out[m] = X[m]
                continue
            scaled = (X[m] - self.mu_[g]) / self.sigma_[g] * self.sigma_pool_
            out[m] = scaled + self.mu_global_
        return out

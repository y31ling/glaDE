"""Straighten a curved posterior before sampling it.

Every wide-prior chain in this project shows the same signature: acceptance
decays to <0.02, ESJD/var to ~0.0017, tau_AR1 to ~2400 steps.  That is not a
rough likelihood (measured smooth) and not a bad move -- a bake-off over
DE at four gamma0 values, snooker, KDE and stretch put emcee's default DE
first, and a 20-dimensional synthetic with a matched bend reproduces the
production numbers almost exactly (accept 0.028, tau ~3000).  The cause is
curvature: walkers spread over +-3 sigma along the leading principal component
all sit at log-prob -3.5 to -6, while the straight line joining them dips to
-75.  Every walker is on the ridge; the chords between them are not, and
affine invariance cannot straighten a bend.

The fix is to sample in coordinates where the ridge is straight.  Rotate into
the posterior's principal axes, then subtract a low-order polynomial in the
leading ("driver") axes from every remaining axis::

    u = R (x - mu)                      R orthogonal
    y_d = u_d                           d < ndrv
    y_j = u_j - poly_j(u_0..u_ndrv-1)   j >= ndrv

Both stages have unit Jacobian -- the rotation because it is orthogonal, the
shear because it is triangular with unit diagonal -- so the target transforms
with *no* Jacobian correction and samples map back by applying the inverse.
That exactness is the reason for this particular family: a general nonlinear
whitening would need a log-det term evaluated per proposal, and getting it
subtly wrong would tilt the posterior rather than fail loudly.

The polynomial is fit to an existing chain, so this needs a pilot run -- which
is what the 1600-step chains are.  On the matched synthetic it takes tau from
826 to 84 at a 7x bend and from 2854 to 497 at a 20x bend, and it recovers a
marginal width the raw chain was underestimating by 6%.
"""
from __future__ import annotations

import numpy as np


class ShearMap:
    """Unit-Jacobian map that straightens a polynomial bend in a posterior."""

    def __init__(self, mu, rot, coef, ndrv: int, deg: int):
        self.mu = np.asarray(mu, dtype=float)
        self.rot = np.asarray(rot, dtype=float)      # rows are principal axes
        self.coef = np.asarray(coef, dtype=float)
        self.ndrv = int(ndrv)
        self.deg = int(deg)

    # -- construction ----------------------------------------------------
    @classmethod
    def fit(cls, samples, ndrv: int = 1, deg: int = 2) -> "ShearMap":
        s = np.asarray(samples, dtype=float)
        mu = s.mean(axis=0)
        c = s - mu
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        u = c @ vt.T
        a = cls._design(u[:, :ndrv], ndrv, deg)
        coef, *_ = np.linalg.lstsq(a, u[:, ndrv:], rcond=None)
        return cls(mu, vt, coef, ndrv, deg)

    @staticmethod
    def _design(drv, ndrv: int, deg: int):
        drv = np.atleast_2d(np.asarray(drv, dtype=float))
        cols = [np.ones(len(drv))]
        for d in range(ndrv):
            for p in range(1, deg + 1):
                cols.append(drv[:, d] ** p)
        for d1 in range(ndrv):
            for d2 in range(d1 + 1, ndrv):
                cols.append(drv[:, d1] * drv[:, d2])
        return np.column_stack(cols)

    # -- the map ---------------------------------------------------------
    def forward(self, x):
        """Original parameters -> sampling coordinates."""
        single = np.asarray(x).ndim == 1
        u = (np.atleast_2d(np.asarray(x, dtype=float)) - self.mu) @ self.rot.T
        y = u.copy()
        y[:, self.ndrv:] -= self._design(u[:, :self.ndrv], self.ndrv, self.deg) @ self.coef
        return y[0] if single else y

    def inverse(self, y):
        """Sampling coordinates -> original parameters."""
        single = np.asarray(y).ndim == 1
        y2 = np.atleast_2d(np.asarray(y, dtype=float))
        u = y2.copy()
        u[:, self.ndrv:] += self._design(y2[:, :self.ndrv], self.ndrv, self.deg) @ self.coef
        x = self.mu + u @ self.rot
        return x[0] if single else x

    # -- persistence -----------------------------------------------------
    def to_dict(self) -> dict:
        return {"mu": self.mu, "rot": self.rot, "coef": self.coef,
                "ndrv": self.ndrv, "deg": self.deg}

    @classmethod
    def from_dict(cls, d) -> "ShearMap":
        return cls(d["mu"], d["rot"], d["coef"], int(d["ndrv"]), int(d["deg"]))


class ShearedLogProb:
    """``logp`` seen through a :class:`ShearMap` (picklable for a worker pool)."""

    def __init__(self, logp, shear: ShearMap):
        self.logp = logp
        self.shear = shear

    def __call__(self, y) -> float:
        # unit Jacobian: no log-det correction belongs here
        return self.logp(self.shear.inverse(np.asarray(y, dtype=float)))

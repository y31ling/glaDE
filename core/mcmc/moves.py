"""Ensemble moves for posteriors whose degeneracies are curved.

emcee's stretch and DE moves are affine invariant, so an arbitrarily
ill-conditioned *linear* correlation costs them nothing.  That is not the
situation here.  Measured on the wide-prior chains (tools/mcmc_roughness.py,
and the log-prob-vs-PC0 binning): walkers spread over +-3 sigma along the
leading principal component all sit at log-prob -3.5 to -6, while the straight
line joining them dips to -75.  Every walker is on the ridge; the chords
between them are not.  Affine invariance cannot straighten a bent ridge, and
the consequence is the acceptance decay every model shows -- 0.09 -> 0.007 over
1600 steps, ESJD/var 0.0017, tau ~ 2400 steps.

The usual escape is to shrink gamma0 until chords stay on the ridge, which
trades acceptance for step size and leaves tau roughly where it was.
:class:`LocalDEMove` instead keeps the full step size but draws the difference
vector from the *k nearest* complementary walkers, so the vector already points
along the ridge as it runs locally rather than along the chord across its bend.

Detailed balance
----------------
Restricting the donors to a neighbourhood makes the proposal asymmetric: the
donor pair available from ``x`` is generally not available from ``x'``.  With
no jitter the proposal is a discrete uniform draw over the ordered donor pairs
of the current point, and because the pair set is closed under swapping the two
donors, the reverse density is nonzero exactly when the same two donors are
also among the k nearest neighbours of ``x'``.  Both directions then draw from
the same number of pairs, so the Hastings factor is 1 when that holds and 0
when it does not.  Returning ``-inf`` for the latter rejects those proposals,
which is what preserves the stationary distribution -- it is a correction, not
a heuristic filter, and dropping it would bias the posterior toward the
low-density edges where neighbourhoods are asymmetric.
"""
from __future__ import annotations

import numpy as np
from emcee.moves import RedBlueMove


class LocalDEMove(RedBlueMove):
    """Differential-evolution move with donors drawn from a local neighbourhood.

    Parameters
    ----------
    k : int, optional
        Neighbourhood size.  Defaults to ``ceil(2*sqrt(Nc))`` of the
        complementary half, which keeps the neighbourhood large enough to span
        ``ndim`` directions while staying small compared with the ridge's bend.
    gamma0 : float, optional
        Step scale.  Defaults to emcee's ``2.38/sqrt(2*ndim)``.  The local
        difference vectors are shorter than global ones, so this is not the
        same absolute step as :class:`emcee.moves.DEMove` with the same value.
    """

    def __init__(self, k: int | None = None, gamma0: float | None = None, **kwargs):
        self.k = k
        self.gamma0 = gamma0
        super().__init__(**kwargs)

    def get_proposal(self, s, c, random):
        c = np.concatenate(c, axis=0)
        ns, ndim = s.shape
        nc = len(c)
        k = self.k or int(np.ceil(2.0 * np.sqrt(nc)))
        k = int(min(max(k, 3), nc))
        g0 = self.gamma0 if self.gamma0 is not None else 2.38 / np.sqrt(2 * ndim)

        # Distances are taken in units of the complementary ensemble's per-dim
        # spread: "nearest" has to mean nearest relative to the posterior, not
        # nearest in whatever units the parameters happen to carry (a position
        # in arcsec and a position angle in degrees are not comparable).
        scale = np.std(c, axis=0)
        scale[scale <= 0] = 1.0
        cs = c / scale
        ss = s / scale

        q = np.empty_like(s)
        factors = np.zeros(ns, dtype=float)
        for i in range(ns):
            d = np.sum((cs - ss[i]) ** 2, axis=1)
            nb = np.argpartition(d, k - 1)[:k]
            a, b = random.choice(nb, 2, replace=False)
            q[i] = s[i] + g0 * (c[a] - c[b])
            d2 = np.sum((cs - q[i] / scale) ** 2, axis=1)
            nb2 = np.argpartition(d2, k - 1)[:k]
            if a in nb2 and b in nb2:
                factors[i] = 0.0
            else:
                factors[i] = -np.inf          # reverse move impossible
        return q, factors

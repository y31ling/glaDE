"""Translate between glafic input files and glade ``.dat`` files.

* ``glafic_to_glade`` / ``glafic_file_to_glade`` -- import a glafic fit: the
  input file plus the observation (``readobs_point``) and prior (``parprior``)
  files it names. The result runs as it is. A parameter glafic flags free
  becomes a real ``{lo, hi}`` search box -- the glafic ``range`` prior, a
  ``gauss`` prior's mean +/- 5 sigma, or a default window around the glafic
  value (``core.translate.ranges``); ``match`` ties become shared variables;
  and the cost function is glafic's own chi2, written as a ``Loss`` block.
  Whatever GLADE cannot express comes back as ``notes``.
* ``glade_to_glafic`` -- export a glade config to a runnable glafic input file
  plus separate observation / prior files. ``{lo, hi}`` collapses to a single
  starting value (geometric mean for mass-like parameters, so ``{1E5, 1E7}`` ->
  ``1E6``; arithmetic mean otherwise). When ANY ``{lo, hi}`` is present the input
  also gains a ``start_setopt`` matrix and an ``optimize`` command (glafic's
  amoeba) plus the matching ``readobs_point`` / ``parprior`` files.
"""
from __future__ import annotations

from .convert import (
    UNUSED_SIGMA,
    combined_text,
    glade_to_glafic,
    glafic_file_to_glade,
    glafic_to_glade,
)
from .glafic_io import (
    GlaficLens,
    GlaficModel,
    GlaficObs,
    GlaficPrior,
    looks_like_glafic_input,
    parse_glafic_input,
    parse_glafic_point_obs,
    parse_glafic_prior,
    render_glafic_input,
    render_glafic_obs,
    render_glafic_point_constraint,
    render_glafic_prior,
)

__all__ = [
    "glafic_to_glade", "glafic_file_to_glade", "combined_text", "glade_to_glafic",
    "UNUSED_SIGMA",
    "GlaficModel", "GlaficLens", "GlaficObs", "GlaficPrior",
    "parse_glafic_input", "parse_glafic_point_obs", "parse_glafic_prior",
    "render_glafic_input", "render_glafic_obs",
    "render_glafic_point_constraint", "render_glafic_prior",
    "looks_like_glafic_input",
]

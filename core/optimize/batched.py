"""Batched GPU objective (whole DE population in one CUDA pass).

Generalized in V0.5.0 from the legacy point-mass-only pipeline to EVERY
GPU-supported deflector model: per DE generation, the optimizable components'
parameters become per-candidate ``(C, 1, 1)`` tensors fed through the
tensorized Rhongomyniad kernels, the LOCKED components' deflection field is
still cached once on the fine grid, the lens equation is solved by a batched
triangle-seed + Newton refine, and the per-candidate loss reuses the exact
same ``point_source_loss`` helper as the CPU path (so the optional
``missing_img_penalty`` behaves identically on GPU).

Configurations whose optimizable components are all point masses with a fixed
source keep the original analytic pipeline untouched (at the default
``gpu_precision = 64`` same-seed DE trajectories stay bit-identical with
pre-V0.5.0 runs); everything else takes the generalized tensor-kernel path,
chunked over the population (``GLADE_GPU_CHUNK``; default 32 when a
Schramm-quadrature model is optimizable, else 128 — doubled to 64/256 when
the field phase runs fp32, same memory envelope) to bound the 256-node
quadrature memory.

``gpu_precision`` (a .dat algorithm key; 64 default) selects the compute
precision of BOTH batched modes: 64 = fp64 everywhere; 48 = mixed — the
deflection-field + triangle-test phase runs fp32 (where consumer cards are
~64x faster and the Schramm quadrature dominates) while the Newton refine and
magnifications keep fp64; 32 = fp32 everywhere. Candidate decoding (10**log
mass) always happens in fp64 before casting.

Scope (:func:`can_batch_gpu`): single lens plane, every deflector model
GPU-supported, fixed component redshifts and fixed ``zs_fid`` (the kernels
resolve cosmological distances once), fixed ``hubble`` (the point loss never
uses time delays, so h would be a dead search dimension). The source position
MAY be optimizable. Any rejected configuration falls back to the per-candidate
:class:`~core.optimize.objective.Objective` with ``backend='gpu'`` (correct,
slower).
"""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np

from ..format import schema
from ..format.config import GladeConfig
from ..format.values import Bounds, Fixed, SharedBounds
from .loss import LossConfig
from .objective import INVALID_LOSS, point_source_loss
from .problem import OptProblem
from .scene import ObsData

# population chunk size for the generalized tensor-kernel path (also consumed
# by core.optimize.batched_extend)
_CHUNK_ENV = "GLADE_GPU_CHUNK"
# models treated as memory-heavy by the chunk heuristic: the Schramm density
# forms materialize (256, C, ny, nx) quadrature intermediates (linear + log
# rules) on the fine grid. 'pow' is actually the closed-form TM15 series (its
# host-synced convergence loop, not memory, is the cost) but is kept in the
# conservative set; the CSE models (anfw/ahern, 44-term) are light.
_SCHRAMM = {"nfw", "king", "sers", "hern", "pow", "gnfw", "tnfw", "ein"}


def resolve_chunk(cfg=None, heavy: bool = True,
                  fp32_fields: bool = False) -> "tuple[int, str]":
    """``(chunk, origin)`` — how many candidates go through one CUDA pass.

    Precedence: the ``chunk_size`` .dat key (the only knob a WebUI-only user
    can reach) › the ``GLADE_GPU_CHUNK`` environment override (non-fatal on a
    malformed value) › the 32/128 heavy-model heuristic, doubled when the field
    phase runs fp32 (gpu_precision 48/32 halves the bytes per candidate, so
    64/256 keeps the same memory envelope and is measurably faster: 6.4 -> 4.8
    ms/cand on the 20-dim nfw_only benchmark).

    ``origin`` is 'chunk_size' / 'env' / 'auto'; an explicit origin is never
    lowered up front — only an actual out-of-memory halves it.
    """
    ck = getattr(cfg, "algorithm", {}).get("chunk_size") if cfg is not None else None
    if ck is not None:
        try:
            return max(1, int(ck)), "chunk_size"
        except (TypeError, ValueError):
            print(f"[warn] ignoring malformed chunk_size={ck!r} "
                  f"(expected an integer)", flush=True)
    raw = os.environ.get(_CHUNK_ENV)
    if raw is not None:
        try:
            return max(1, int(raw)), "env"
        except ValueError:
            print(f"[warn] ignoring malformed {_CHUNK_ENV}={raw!r} "
                  f"(expected an integer)", flush=True)
    base = 32 if heavy else 128
    return (base * 2 if fp32_fields else base), "auto"


def _chunk_from_env(heavy: bool, fp32_fields: bool = False) -> int:
    """Back-compatible shim: :func:`resolve_chunk` without a config."""
    return resolve_chunk(None, heavy, fp32_fields)[0]


# consecutive whole-population failures tolerated before a run is stopped: a
# single bad generation can be a transient driver hiccup, but a run that cannot
# score ANY candidate is not optimizing -- it silently early-stops on a flat
# INVALID_LOSS landscape and reports a random point as the best fit.
_MAX_FAIL_STREAK = 3


def _is_oom(exc: BaseException) -> bool:
    """A CUDA out-of-memory, however this torch version spells it."""
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _legacy_eligible(cfg: GladeConfig) -> bool:
    """The original analytic point-mass pipeline applies: every optimizable
    component is a point mass and the source position is fixed. Kept untouched
    so same-seed DE trajectories stay bit-identical with pre-V0.5.0 runs; also
    consumed by webui.runjob to tune the GPU MCMC walker default."""
    src = cfg.source
    if isinstance(src.get("source_x"), Bounds) or isinstance(src.get("source_y"), Bounds):
        return False
    # shared user variables need the dim-keyed generalized slots (the legacy
    # label-keyed point map cannot express a shared dimension)
    if any(isinstance(p, SharedBounds)
           for comp in cfg.components for p in (comp.z, *comp.params)):
        return False
    return all(comp.type == "point" or not comp.is_optimizable()
               for comp in cfg.components)


def can_batch_gpu(cfg: GladeConfig) -> tuple[bool, str]:
    """Whether the batched whole-population GPU path applies.

    Returns ``(ok, reason)``; ``reason`` explains why not when ``ok`` is False.
    """
    if isinstance(cfg.cosmology.get("hubble"), Bounds):
        # Cosmological distances are h-independent in glafic's Mpc/h units and
        # the point loss never uses time delays: a hubble search dimension
        # would silently have no effect on the loss.
        return False, ("hubble is optimizable (a dead search dimension for the "
                       "point-source loss, which never uses time delays)")
    lens_z = cfg.redshifts.get("lens_z")
    # must mirror _build_cache's resolution (g(rs, "lens_z", 0.216)): a missing
    # lens_z is the default there, NOT the first component's redshift.
    zl = float(lens_z) if isinstance(lens_z, (int, float)) else 0.216
    has_opt = (isinstance(cfg.source.get("source_x"), Bounds)
               or isinstance(cfg.source.get("source_y"), Bounds))
    for comp in cfg.components:
        spec = schema.model(comp.type)
        if not schema.supports("gpu", comp.type):
            return False, f"lens model '{comp.type}' has no GPU kernel"
        if isinstance(comp.z, Bounds):
            return False, f"component '{comp.name}' has an optimizable redshift"
        zc = comp.z.value if isinstance(comp.z, Fixed) else zl
        if abs(zc - zl) > 1e-6:
            return False, "batched GPU is single-plane: components must share lens_z"
        for j, p in enumerate(comp.params):
            if not isinstance(p, Bounds):
                continue
            has_opt = True
            pname = spec.params[j].name if (spec and j < len(spec.params)) else ""
            if pname == "zs_fid":
                # the kernels resolve the fiducial-redshift distance scaling
                # with scipy on the CPU; it must stay a python scalar.
                return False, (f"component '{comp.name}' ({comp.type}) has an "
                               f"optimizable fiducial source redshift (p1)")
    if not has_opt:
        return False, "no optimizable parameters for the batched objective"
    return True, ""


class BatchedGPUObjective:
    """Vectorized objective for ``scipy`` DE (``vectorized=True``).

    Not picklable / single-process by design (CUDA). ``__call__`` receives an
    ``(ndim, popsize)`` array and returns ``(popsize,)`` losses.

    Two internal modes, chosen once at cache-build time:

    * **legacy point-mass mode** — every optimizable component is a point mass
      and the source position is fixed: the original analytic pipeline; at the
      default ``gpu_precision = 64`` it is operation-for-operation untouched,
      so same-seed DE trajectories are bit-identical with pre-V0.5.0 runs;
    * **generalized mode** — anything else :func:`can_batch_gpu` accepts:
      optimizable components of any GPU-supported model (and an optimizable
      source position) become per-candidate tensors through the tensorized
      kernels, with the locked components' grid deflection still cached once.

    Both modes honor ``gpu_precision`` (64 fp64 / 48 mixed / 32 fp32); in the
    mixed mode the field + triangle-test phase runs fp32 while the Newton
    refine and the magnifications keep fp64.
    """

    def __init__(self, problem: OptProblem, obs: ObsData, loss_cfg: LossConfig,
                 audit_gates: bool = True):
        self.problem = problem
        self.obs = obs
        self.loss_cfg = loss_cfg
        self._cache = None
        self._torch = None
        self._K = None
        # in-loop audit loss gates (V0.7.2): a candidate is scored unaudited
        # when even a BEST-CASE audit (triggered images' magnification terms
        # erased — the Sigma|mu| substitution can only raise |mu|) could not
        # beat the best loss of any COMPLETED generation, or stay under the
        # fixed AUDIT_GATE_CHI2. Any would-be record breaker still passes
        # both, in BOTH directions (fakes AND obs-boosted deficits), so a
        # fake can never be crowned unaudited and a blend-corrected true
        # solution is never hidden. The reference is frozen per _evaluate
        # call, keeping chunk order irrelevant and same-seed runs
        # reproducible. MCMC wraps this objective with audit_gates=False:
        # walker likelihoods away from the optimum shape the posterior, so
        # they must stay audited.
        self._audit_gates = bool(audit_gates)
        self._gate_best = float("inf")

    # -- lazy engine import --------------------------------------------------
    def _ensure_engine(self):
        if self._torch is not None:
            return
        import torch  # noqa: PLC0415
        from rhongomyniad import constants as K  # noqa: PLC0415
        from rhongomyniad.cosmology import Cosmology  # noqa: PLC0415
        from rhongomyniad.image_finder import sum_lensmodel  # noqa: PLC0415
        from rhongomyniad.lens_models import LensContext  # noqa: PLC0415
        import rhongomyniad as rh  # noqa: PLC0415
        self._torch = torch
        self._K = K
        self._Cosmology = Cosmology
        self._sum_lensmodel = sum_lensmodel
        self._LensContext = LensContext
        self.device = rh.get_device()
        self.dtype = torch.float64

    # -- one-time cache ------------------------------------------------------
    def _build_cache(self):
        self._ensure_engine()
        torch = self._torch
        cfg = self.problem.cfg
        cos, grid, rs = cfg.cosmology, cfg.grid, cfg.redshifts

        def g(d, k, default):
            v = d.get(k, default)
            return float(v) if isinstance(v, (int, float)) else float(default)

        lens_z = g(rs, "lens_z", 0.216)
        source_z = g(rs, "source_z", 0.409)
        source_x = g(cfg.source, "source_x", 0.0)
        source_y = g(cfg.source, "source_y", 0.0)
        xmin, ymin = g(grid, "xmin", -0.5), g(grid, "ymin", -0.5)
        xmax, ymax = g(grid, "xmax", 0.5), g(grid, "ymax", 0.5)
        pix_poi = g(grid, "pix_poi", 0.2)
        maxlev = int(g(grid, "maxlev", 5))

        # legacy mode keeps the original analytic point-mass pipeline (and its
        # bit-identical same-seed DE trajectories); anything else accepted by
        # can_batch_gpu takes the generalized tensor-kernel path.
        legacy = self._legacy_eligible(cfg)

        # classify components; build the optimizable index maps
        fixed_lenses = []
        points = []  # legacy: per optimizable point: dict(mass, x, y) each = ('dim', row) | ('fix', value)
        opt_lenses = []  # generalized: (glafic_key, [8 slots]); slot = ('fix', v) | ('dim', k, is_log)
        labels = [d.label for d in self.problem.dims]
        dim_of = {d.target: k for k, d in enumerate(self.problem.dims)}
        for comp in cfg.components:
            spec = schema.model(comp.type)
            if spec is None or not schema.supports("gpu", comp.type):
                raise ValueError(f"GPU backend cannot run model '{comp.type}'")
            zc = comp.z.value if isinstance(comp.z, Fixed) else lens_z
            if abs(zc - lens_z) > 1e-6:
                raise ValueError("batched GPU is single-plane: all components must share lens_z")
            if legacy and comp.type == "point" and comp.is_optimizable():
                slot = {}
                for name, j in (("mass", 0), ("x", 1), ("y", 2)):
                    p = comp.params[j] if j < len(comp.params) else Fixed(0.0)
                    lbl = f"{comp.name}.{name}"
                    if isinstance(p, Bounds) and lbl in labels:
                        slot[name] = ("dim", labels.index(lbl))
                    elif isinstance(p, Fixed):
                        slot[name] = ("fix", float(p.value))
                    else:
                        slot[name] = ("fix", 0.0)
                points.append(slot)
            elif not legacy and comp.is_optimizable():
                scales = getattr(comp, "unit_scales", None)
                slots = [("fix", float(zc))]
                for j, p in enumerate(comp.params):
                    if isinstance(p, SharedBounds):
                        k = dim_of[("var", p.name)]
                        # shared vars are dimensionless: the slot's unit
                        # factor (non-default UnitSetting) applies on decode
                        sc = scales[j] if scales is not None else 1.0
                        slots.append(("dim", k, self.problem.dims[k].log, sc))
                    elif isinstance(p, Bounds):
                        k = dim_of[("comp_param", comp.index, j)]
                        slots.append(("dim", k, self.problem.dims[k].log))
                    elif isinstance(p, Fixed):
                        slots.append(("fix", float(p.value)))
                    else:
                        slots.append(("fix", 0.0))
                slots = (slots + [("fix", 0.0)] * 8)[:8]
                opt_lenses.append((spec.glafic_key, slots))
            else:
                p7 = [pp.value if isinstance(pp, Fixed) else 0.0 for pp in comp.params]
                p7 = (p7 + [0.0] * 7)[:7]
                fixed_lenses.append((spec.glafic_key, (zc, *p7)))

        # generalized mode: source position may be optimizable
        src_slots = []
        for axis, fallback in (("source_x", source_x), ("source_y", source_y)):
            k = dim_of.get(("source", axis))
            src_slots.append(("fix", fallback) if k is None else ("dim", k, False))

        # GPU compute precision (gpu_precision), honored by BOTH the legacy
        # point pipeline and the generalized path. 48 = mixed: the field /
        # triangle-test phase runs fp32, the Newton refine (and the
        # magnifications) keeps fp64. At the default 64 every cast below is a
        # no-op, preserving the legacy pipeline's bit-parity guarantee.
        gp = cfg.algorithm.get("gpu_precision", 64)
        prec = int(gp) if isinstance(gp, (int, float)) and int(gp) in (32, 48, 64) else 64
        dt_grid = torch.float32 if prec in (32, 48) else self.dtype
        dt_newton = torch.float32 if prec == 32 else self.dtype

        chunk, chunk_origin = resolve_chunk(
            cfg, any(name in _SCHRAMM for name, _ in opt_lenses),
            fp32_fields=(dt_grid == torch.float32))
        # a resumed run starts at the chunk its predecessor had settled on
        # after any OOM halving (pure batching: losses are unaffected)
        hint = getattr(self, "_chunk_hint", None)
        if hint and int(hint) < chunk:
            chunk, chunk_origin = int(hint), "checkpoint"
        if prec != 64:
            desc = ("fp32 fields + fp64 Newton refine" if prec == 48
                    else "full fp32")
            how = {"chunk_size": " (.dat chunk_size)", "env": f" ({_CHUNK_ENV})"}
            print(f"  [gpu] gpu_precision={prec}: {desc}"
                  + (f", chunk={chunk}{how.get(chunk_origin, '')}."
                     if not legacy else "."), flush=True)
        elif chunk_origin != "auto" and not legacy:
            print(f"  [gpu] chunk={chunk}"
                  f"{'  (.dat chunk_size)' if chunk_origin == 'chunk_size' else f'  ({_CHUNK_ENV})'}",
                  flush=True)

        ctx = self._LensContext.build(
            self._Cosmology(omega=g(cos, "omega", 0.3), lam=g(cos, "lambda_cosmo", 0.7),
                            weos=g(cos, "weos", -1.0), hubble=g(cos, "hubble", 0.7)),
            zl=lens_z, zs=source_z)

        dp = pix_poi / (2 ** (maxlev - 1))
        nx = int(math.ceil((xmax - xmin) / dp)) + 1
        ny = int(math.ceil((ymax - ymin) / dp)) + 1
        xs_ax = torch.linspace(xmin, xmin + (nx - 1) * dp, nx, device=self.device, dtype=dt_grid)
        ys_ax = torch.linspace(ymin, ymin + (ny - 1) * dp, ny, device=self.device, dtype=dt_grid)
        gx, gy = torch.meshgrid(xs_ax, ys_ax, indexing="xy")

        if fixed_lenses:
            ax_f, ay_f, kap_f, g1_f, g2_f, _phi, _ = self._sum_lensmodel(
                ctx, fixed_lenses, gx, gy, need_kg=True, need_phi=False)
        else:
            z = torch.zeros_like(gx)
            ax_f = ay_f = kap_f = g1_f = g2_f = z

        # auto_check (hidden .dat key, default True): in-loop micro-image
        # protection (plan §5a). False leaves every original tensor op — and
        # therefore the same-seed bit-identity guarantees — untouched.
        # 2 = strict audit gates (V0.7.3): micro-solve only a candidate whose
        # PLAIN loss beats the previous generation's best AND whose actual
        # fixed-convention chi2 is within AUDIT_GATE_CHI2 (no optimistic
        # erasure — see _losses_checked).
        from ..micro_audit import auto_check_mode
        _ac_mode = auto_check_mode(cfg.algorithm)
        auto_check = bool(_ac_mode)
        auto_check_strict = (_ac_mode == 2)

        self._cache = dict(
            ctx=ctx, gx=gx, gy=gy, dp=dp, nx=nx, ny=ny,
            ax=ax_f.contiguous(), ay=ay_f.contiguous(), kap=kap_f.contiguous(),
            g1=g1_f.contiguous(), g2=g2_f.contiguous(), fixed_lenses=fixed_lenses,
            points=points, source_x=source_x, source_y=source_y,
            legacy=legacy, opt_lenses=opt_lenses, src_slots=src_slots,
            chunk=chunk, precision=prec, dt_grid=dt_grid, dt_newton=dt_newton,
            auto_check=auto_check, auto_check_strict=auto_check_strict,
            lens_z=lens_z)

    @staticmethod
    def _legacy_eligible(cfg: GladeConfig) -> bool:
        return _legacy_eligible(cfg)

    # -- batched physics (ported from legacy v_pointmass_gpu) ----------------
    def _re2_point(self, mass, ctx):
        K = self._K
        d = ctx.dis_ls / (K.COVERH_MPCH * ctx.dis_ol * ctx.dis_os)
        return (2.0 * (K.R_SCHWARZ * mass / K.MPC2METER) * d) / (K.ARCSEC2RADIAN ** 2)

    def _pm_fields(self, sx, sy, log_m, ctx, gx, gy):
        torch = self._torch
        smallcore = self._K.DEF_SMALLCORE
        C, Kk = sx.shape
        ny, nx = gx.shape
        # decode 10**log in the master (fp64) dtype, THEN cast to the field
        # dtype — no-op at gpu_precision=64, ~30x less mass rounding at 48/32
        re2 = self._re2_point(torch.pow(10.0, log_m), ctx).to(sx.dtype)
        sx_b, sy_b, re2_b = sx.view(C, Kk, 1, 1), sy.view(C, Kk, 1, 1), re2.view(C, Kk, 1, 1)
        dx = gx.view(1, 1, ny, nx) - sx_b
        dy = gy.view(1, 1, ny, nx) - sy_b
        r2 = dx * dx + dy * dy
        sc2 = smallcore * smallcore
        rr = re2_b / (r2 + sc2)
        ax = (rr * dx).sum(dim=1)
        ay = (rr * dy).sum(dim=1)
        return ax, ay

    def _tri_contains(self, xs, ys, ax, ay, bx, by, cx, cy):
        d1x, d1y = xs - ax, ys - ay
        d2x, d2y = xs - bx, ys - by
        d3x, d3y = xs - cx, ys - cy
        d12 = d1x * d2y - d1y * d2x
        d23 = d2x * d3y - d2y * d3x
        d31 = d3x * d1y - d3y * d1x
        return (((d12 >= 0) & (d23 >= 0) & (d31 >= 0))
                | ((d12 <= 0) & (d23 <= 0) & (d31 <= 0)))

    def _solve(self, sx_t, sy_t, log_m_t, xs_src, ys_src, max_iter=8):
        torch, K = self._torch, self._K
        c = self._cache
        gx, gy, dp, ctx = c["gx"], c["gy"], c["dp"], c["ctx"]
        dt_grid, dt_newton = c["dt_grid"], c["dt_newton"]
        C, Kk = sx_t.shape

        # field/triangle phase at dt_grid (no-op casts at gpu_precision=64);
        # log_m_t stays fp64 — _pm_fields decodes 10**log first, then casts
        ax_p, ay_p = self._pm_fields(sx_t.to(dt_grid), sy_t.to(dt_grid),
                                     log_m_t, ctx, gx, gy)
        ax = c["ax"].unsqueeze(0) + ax_p
        ay = c["ay"].unsqueeze(0) + ay_p
        sx_grid = gx.unsqueeze(0) - ax
        sy_grid = gy.unsqueeze(0) - ay
        bl_x, bl_y = sx_grid[:, :-1, :-1], sy_grid[:, :-1, :-1]
        br_x, br_y = sx_grid[:, :-1, 1:], sy_grid[:, :-1, 1:]
        tl_x, tl_y = sx_grid[:, 1:, :-1], sy_grid[:, 1:, :-1]
        tr_x, tr_y = sx_grid[:, 1:, 1:], sy_grid[:, 1:, 1:]
        in_A = self._tri_contains(xs_src, ys_src, bl_x, bl_y, tr_x, tr_y, br_x, br_y)
        in_B = self._tri_contains(xs_src, ys_src, bl_x, bl_y, tr_x, tr_y, tl_x, tl_y)
        ox = gx[:-1, :-1].unsqueeze(0).expand_as(in_A)
        oy = gy[:-1, :-1].unsqueeze(0).expand_as(in_A)
        idx_A = torch.nonzero(in_A, as_tuple=False)
        idx_B = torch.nonzero(in_B, as_tuple=False)
        if idx_A.numel() + idx_B.numel() == 0:
            return [[] for _ in range(C)]

        def _seeds(idx, ofx, ofy):
            cfg_i, j, i = idx[:, 0], idx[:, 1], idx[:, 2]
            return cfg_i, ox[cfg_i, j, i] + ofx * dp, oy[cfg_i, j, i] + ofy * dp

        cA, xA, yA = _seeds(idx_A, 0.667, 0.333)
        cB, xB, yB = _seeds(idx_B, 0.333, 0.667)
        cand_cfg = torch.cat([cA, cB])
        cand_x0 = torch.cat([xA, xB]).to(dt_newton)
        cand_y0 = torch.cat([yA, yB]).to(dt_newton)

        # Newton refine at dt_newton (fp64 in mixed mode; per-point params
        # gathered from the fp64 master tensors so the decode stays exact)
        xi, yi = cand_x0.clone(), cand_y0.clone()
        sub_sx = sx_t[cand_cfg].to(dt_newton)
        sub_sy = sy_t[cand_cfg].to(dt_newton)
        sub_re2 = self._re2_point(torch.pow(10.0, log_m_t[cand_cfg]), ctx).to(dt_newton)
        fixed = c["fixed_lenses"]
        sc2 = K.DEF_SMALLCORE ** 2
        kap_t = g1_t = g2_t = None

        for _ in range(max_iter):
            if fixed:
                ax_fix, ay_fix, kap_fix, g1_fix, g2_fix, _, _ = self._sum_lensmodel(
                    ctx, fixed, xi, yi, need_kg=True, need_phi=False)
            else:
                ax_fix = ay_fix = kap_fix = g1_fix = g2_fix = torch.zeros_like(xi)
            dx = xi.unsqueeze(1) - sub_sx
            dy = yi.unsqueeze(1) - sub_sy
            r2 = dx * dx + dy * dy
            r2s = torch.clamp(r2, min=sc2)
            rr = sub_re2 / r2s
            ax_c = (rr * dx).sum(dim=1)
            ay_c = (rr * dy).sum(dim=1)
            inv_r4 = 1.0 / (r2s * r2s)
            g1_c = (sub_re2 * (dy * dy - dx * dx) * inv_r4).sum(dim=1)
            g2_c = (sub_re2 * (-2.0 * dx * dy) * inv_r4).sum(dim=1)
            ax_t, ay_t = ax_fix + ax_c, ay_fix + ay_c
            kap_t, g1_t, g2_t = kap_fix, g1_fix + g1_c, g2_fix + g2_c
            pxx, pyy, pxy = kap_t + g1_t, kap_t - g1_t, g2_t
            ff = xs_src - xi + ax_t
            gg = ys_src - yi + ay_t
            mm = (1.0 - pxx) * (1.0 - pyy) - pxy * pxy
            xi = xi + ((1.0 - pyy) * ff + pxy * gg) / mm
            yi = yi + ((1.0 - pxx) * gg + pxy * ff) / mm

        muinv = (1.0 - kap_t) ** 2 - (g1_t * g1_t + g2_t * g2_t)
        mag = 1.0 / (muinv + K.DEF_IMAG_CEIL)
        dist2 = (xi - cand_x0) ** 2 + (yi - cand_y0) ** 2
        keep = dist2 <= (2.0 * dp * dp)

        cfg_cpu = cand_cfg.cpu().numpy()
        xi_cpu, yi_cpu, mag_cpu = xi.cpu().numpy(), yi.cpu().numpy(), mag.cpu().numpy()
        keep_cpu = keep.cpu().numpy()
        # fp32 Newton iterates only converge to ~ulp of the root: duplicate
        # seeds land 1-10 ulp apart, far above the fp64-scaled mag tolerance.
        # Floor the merge test with an absolute ulp-scale distance; 0.0 at
        # fp64 keeps the gpu_precision=64/48 predicate bit-identical.
        pos_tol2 = ((128.0 * torch.finfo(dt_newton).eps) ** 2
                    if dt_newton == torch.float32 else 0.0)
        out = [[] for _ in range(C)]
        for i in range(len(cfg_cpu)):
            if not keep_cpu[i]:
                continue
            ci = int(cfg_cpu[i])
            x, y, m = float(xi_cpu[i]), float(yi_cpu[i]), float(mag_cpu[i])
            dup = False
            for xj, yj, mj in out[ci]:
                d2 = (x - xj) ** 2 + (y - yj) ** 2
                s = max(1.0, abs(x), abs(y))
                if (d2 <= pos_tol2 * s * s
                        or d2 / max(abs(m * mj), 1e-300) <= 10.0 * K.DEF_MAX_POI_TOL ** 2):
                    dup = True
                    break
            if not dup:
                out[ci].append((x, y, m))
        return out

    # -- generalized path: any GPU model as per-candidate tensors -------------
    def _slot_tensor(self, slot, arr_t):
        """slot -> float or (C,) tensor from the (ndim, C) candidate tensor.
        Log (mass-like) dims are searched in log10 and decoded to linear; a
        4th slot element is the shared-variable unit factor (skipped at the
        default 1.0 so the operation stream stays bit-identical)."""
        kind = slot[0]
        if kind == "fix":
            return slot[1]
        dim_idx, is_log = slot[1], slot[2]
        col = arr_t[dim_idx]
        val = self._torch.pow(10.0, col) if is_log else col
        if len(slot) > 3 and slot[3] != 1.0:
            val = val * slot[3]
        return val

    def _opt_lenses_t(self, arr_t):
        """[(glafic_key, params)] for the optimizable components; optimizable
        slots become per-candidate ``(C, 1, 1)`` tensors (broadcast against the
        grid by the kernels), locked slots stay python floats."""
        torch = self._torch
        C = arr_t.shape[1]
        out = []
        for name, slots in self._cache["opt_lenses"]:
            params = []
            for s in slots:
                v = self._slot_tensor(s, arr_t)
                params.append(v.view(C, 1, 1) if torch.is_tensor(v) else v)
            out.append((name, tuple(params)))
        return out

    def _source_xy_t(self, arr_t):
        """Per-candidate ``(C,)`` source-position tensors (fixed values are
        broadcast; optimizable ones come from their search dimension)."""
        torch = self._torch
        C = arr_t.shape[1]
        xy = []
        for s in self._cache["src_slots"]:
            v = self._slot_tensor(s, arr_t)
            if not torch.is_tensor(v):
                v = torch.full((C,), float(v), device=self.device, dtype=self.dtype)
            xy.append(v)
        return xy[0], xy[1]

    def _solve_general(self, arr_t, max_iter=8):
        """Batched lens-equation solve for the generalized path: the cached
        locked-component field + optimizable components through the tensorized
        kernels, per-candidate source positions. Same seed/Newton/dedup scheme
        (and contract) as :meth:`_solve`."""
        torch, K = self._torch, self._K
        c = self._cache
        gx, gy, dp, ctx = c["gx"], c["gy"], c["dp"], c["ctx"]
        dt_grid, dt_newton = c["dt_grid"], c["dt_newton"]
        C = arr_t.shape[1]

        # decode in fp64 (exact 10**log), cast per phase (no-op at 64). The
        # casts are mandatory in fp32 mode: a single fp64 parameter tensor
        # would silently promote the whole field phase back to fp64.
        opt = self._opt_lenses_t(arr_t)
        opt_grid = [(name, tuple(v.to(dt_grid) if torch.is_tensor(v) else v
                                 for v in p)) for name, p in opt]
        ax_o, ay_o, *_ = self._sum_lensmodel(ctx, opt_grid, gx, gy,
                                             need_kg=False, need_phi=False)
        if ax_o.dim() == 2:                    # every optimizable slot locked
            ax_o = ax_o.unsqueeze(0).expand(C, -1, -1)
            ay_o = ay_o.unsqueeze(0).expand(C, -1, -1)
        ax = c["ax"].unsqueeze(0) + ax_o
        ay = c["ay"].unsqueeze(0) + ay_o
        sx_grid = gx.unsqueeze(0) - ax
        sy_grid = gy.unsqueeze(0) - ay
        xs_src, ys_src = self._source_xy_t(arr_t)
        xsv = xs_src.to(dt_grid).view(C, 1, 1)
        ysv = ys_src.to(dt_grid).view(C, 1, 1)

        bl_x, bl_y = sx_grid[:, :-1, :-1], sy_grid[:, :-1, :-1]
        br_x, br_y = sx_grid[:, :-1, 1:], sy_grid[:, :-1, 1:]
        tl_x, tl_y = sx_grid[:, 1:, :-1], sy_grid[:, 1:, :-1]
        tr_x, tr_y = sx_grid[:, 1:, 1:], sy_grid[:, 1:, 1:]
        in_A = self._tri_contains(xsv, ysv, bl_x, bl_y, tr_x, tr_y, br_x, br_y)
        in_B = self._tri_contains(xsv, ysv, bl_x, bl_y, tr_x, tr_y, tl_x, tl_y)
        ox = gx[:-1, :-1].unsqueeze(0).expand_as(in_A)
        oy = gy[:-1, :-1].unsqueeze(0).expand_as(in_A)
        idx_A = torch.nonzero(in_A, as_tuple=False)
        idx_B = torch.nonzero(in_B, as_tuple=False)
        if idx_A.numel() + idx_B.numel() == 0:
            return [[] for _ in range(C)]

        def _seeds(idx, ofx, ofy):
            cfg_i, j, i = idx[:, 0], idx[:, 1], idx[:, 2]
            return cfg_i, ox[cfg_i, j, i] + ofx * dp, oy[cfg_i, j, i] + ofy * dp

        cA, xA, yA = _seeds(idx_A, 0.667, 0.333)
        cB, xB, yB = _seeds(idx_B, 0.333, 0.667)
        cand_cfg = torch.cat([cA, cB])
        cand_x0 = torch.cat([xA, xB]).to(dt_newton)
        cand_y0 = torch.cat([yA, yB]).to(dt_newton)

        # one combined stack at the seed points: locked params stay floats,
        # per-candidate tensors are gathered per seed from the fp64 decode
        # and cast to the Newton dtype (fp64 in mixed mode)
        lenses_pts = list(c["fixed_lenses"])
        for name, p in opt:
            q = tuple(v.view(-1)[cand_cfg].to(dt_newton) if torch.is_tensor(v)
                      else v for v in p)
            lenses_pts.append((name, q))
        xs_tgt = xs_src[cand_cfg].to(dt_newton)
        ys_tgt = ys_src[cand_cfg].to(dt_newton)

        xi, yi = cand_x0.clone(), cand_y0.clone()
        kap = g1 = g2 = None
        for _ in range(max_iter):
            ax_t, ay_t, kap, g1, g2, _phi, _mi = self._sum_lensmodel(
                ctx, lenses_pts, xi, yi, need_kg=True, need_phi=False)
            pxx, pyy, pxy = kap + g1, kap - g1, g2
            ff = xs_tgt - xi + ax_t
            gg = ys_tgt - yi + ay_t
            mm = (1.0 - pxx) * (1.0 - pyy) - pxy * pxy
            xi = xi + ((1.0 - pyy) * ff + pxy * gg) / mm
            yi = yi + ((1.0 - pxx) * gg + pxy * ff) / mm

        muinv = (1.0 - kap) ** 2 - (g1 * g1 + g2 * g2)
        mag = 1.0 / (muinv + K.DEF_IMAG_CEIL)
        dist2 = (xi - cand_x0) ** 2 + (yi - cand_y0) ** 2
        keep = dist2 <= (2.0 * dp * dp)

        cfg_cpu = cand_cfg.cpu().numpy()
        xi_cpu, yi_cpu, mag_cpu = xi.cpu().numpy(), yi.cpu().numpy(), mag.cpu().numpy()
        keep_cpu = keep.cpu().numpy()
        tol2 = 10.0 * K.DEF_MAX_POI_TOL ** 2
        # see _solve: absolute ulp-scale dedup floor for fp32 Newton iterates
        pos_tol2 = ((128.0 * torch.finfo(dt_newton).eps) ** 2
                    if dt_newton == torch.float32 else 0.0)
        out = [[] for _ in range(C)]
        for i in range(len(cfg_cpu)):
            if not keep_cpu[i]:
                continue
            ci = int(cfg_cpu[i])
            x, y, m = float(xi_cpu[i]), float(yi_cpu[i]), float(mag_cpu[i])
            dup = False
            for xj, yj, mj in out[ci]:
                d2 = (x - xj) ** 2 + (y - yj) ** 2
                s = max(1.0, abs(x), abs(y))
                if (d2 <= pos_tol2 * s * s
                        or d2 / max(abs(m * mj), 1e-300) <= tol2):
                    dup = True
                    break
            if not dup:
                out[ci].append((x, y, m))
        return out


    # -- point-mass secondary completion (sub-grid Chang-Refsdal roots) --------
    _PM_SEC_ITERS = 14

    def _pm_secondaries(self, images_list, arr_t=None, legacy_tensors=None):
        """Append to every candidate's root list the Chang-Refsdal secondary
        image of each point-mass component that the grid finder left out.

        A point mass of Einstein radius theta_E in a smooth field always casts a
        saddle image on the far side of the singularity, about theta_E^2/|s|
        away from it (s = source position minus the macro-mapped position of
        the point mass). For 1e7-1e8 h^-1 Msun perturbers 50-150 mas from a
        bright image that root sits 3-15 mas from the singularity -- often
        inside ONE finest grid cell (dp) -- yet can carry |mu| ~ 0.1-0.2, above
        ignore_global_mag. Scored on the grid roots alone, an optimizer learns
        to park perturbers exactly where the finder is blind (2026-11-05, the
        three-point-mass run: loss 100 with a hidden |mu| = 0.14 image 5.5 mas
        from a 1e7 point mass; a zoomed glafic findimg found it and the parity
        count n+ - n- = 1 - N_pm confirmed it).

        The local lens equation around each point mass,
            A r - theta_E^2 r / |r|^2 = s,   A = Jacobian of ALL OTHER components
        is solved by Newton from the weak-field start r0 = -theta_E^2 s/|s|^2;
        the root (theta_pm + r, mu = 1/det J) is appended unless a finder root
        already lies within max(2 dp, |r|) of it. Appended roots then pass
        through the ordinary selection rules -- |mu| >= ignore_global_mag
        counts as an image (an over-imaged candidate is rejected), fainter ones
        are ignored like any resolved faint root -- so candidates whose
        secondaries the finder DID resolve score bit-identically. The strong
        regime (|s| < theta_E/2: the perturber sits on the image path and
        splits it) is left to the micro-image audit, which zooms there anyway.
        Fail-safe: any exception leaves the root lists untouched.
        """
        torch, c = self._torch, self._cache
        ctx, dp = c["ctx"], c["dp"]
        dt = self.dtype
        fixed = list(c["fixed_lenses"])
        specs = []                      # (mass (C,), x (C,), y (C,), other lenses)

        def _flat(v, C):
            if torch.is_tensor(v):
                return v.reshape(-1).to(dt)
            return torch.full((C,), float(v), device=self.device, dtype=dt)

        if legacy_tensors is not None:
            sx_t, sy_t, lm_t = legacy_tensors
            C, Kk = sx_t.shape
            z = float(c["lens_z"])
            pm = [(torch.pow(10.0, lm_t[:, k]).to(dt), sx_t[:, k].to(dt), sy_t[:, k].to(dt)) for k in range(Kk)]
            for k in range(Kk):
                others = fixed + [("point", (z, pm[j][0], pm[j][1], pm[j][2], 0.0, 0.0, 0.0, 0.0))
                                  for j in range(Kk) if j != k]
                specs.append((pm[k][0], pm[k][1], pm[k][2], others))
            xs_src = torch.full((C,), float(c["source_x"]), device=self.device, dtype=dt)
            ys_src = torch.full((C,), float(c["source_y"]), device=self.device, dtype=dt)
        else:
            C = arr_t.shape[1]
            opt = self._opt_lenses_t(arr_t)
            opt_flat = [(name, tuple(_flat(v, C) if torch.is_tensor(v) else v for v in p)) for name, p in opt]
            for k, (name, p) in enumerate(opt_flat):
                if name != "point":
                    continue
                others = fixed + [opt_flat[j] for j in range(len(opt_flat)) if j != k]
                specs.append((_flat(p[1], C), _flat(p[2], C), _flat(p[3], C), others))
            for k, (name, p) in enumerate(fixed):
                if name != "point":
                    continue
                others = [fixed[j] for j in range(len(fixed)) if j != k] + opt_flat
                specs.append((_flat(p[1], C), _flat(p[2], C), _flat(p[3], C), others))
            xs_src, ys_src = self._source_xy_t(arr_t)
            xs_src, ys_src = xs_src.to(dt), ys_src.to(dt)
        if not specs:
            return
        r_dup2 = (2.0 * dp) ** 2
        for mass, x, y, others in specs:
            if others:
                ax, ay, kap, g1, g2, _phi, _mi = self._sum_lensmodel(
                    ctx, others, x, y, need_kg=True, need_phi=False)
            else:
                ax = ay = kap = g1 = g2 = torch.zeros_like(x)
            re2 = self._re2_point(mass, ctx).to(dt)
            sx = xs_src - (x - ax)
            sy = ys_src - (y - ay)
            s2 = sx * sx + sy * sy
            a11, a22, a12 = 1.0 - kap - g1, 1.0 - kap + g1, -g2
            s2s = torch.clamp(s2, min=1e-30)
            rx, ry = -re2 * sx / s2s, -re2 * sy / s2s
            det = torch.ones_like(rx)
            for _ in range(self._PM_SEC_ITERS):
                r2 = torch.clamp(rx * rx + ry * ry, min=1e-30)
                fx = a11 * rx + a12 * ry - re2 * rx / r2 - sx
                fy = a12 * rx + a22 * ry - re2 * ry / r2 - sy
                j11 = a11 - re2 * (1.0 - 2.0 * rx * rx / r2) / r2
                j22 = a22 - re2 * (1.0 - 2.0 * ry * ry / r2) / r2
                j12 = a12 + 2.0 * re2 * rx * ry / (r2 * r2)
                det = j11 * j22 - j12 * j12
                dets = torch.where(det.abs() < 1e-300, torch.full_like(det, 1e-300), det)
                rx = rx - (j22 * fx - j12 * fy) / dets
                ry = ry - (-j12 * fx + j11 * fy) / dets
            r2 = torch.clamp(rx * rx + ry * ry, min=1e-30)
            fx = a11 * rx + a12 * ry - re2 * rx / r2 - sx
            fy = a12 * rx + a22 * ry - re2 * ry / r2 - sy
            j11 = a11 - re2 * (1.0 - 2.0 * rx * rx / r2) / r2
            j22 = a22 - re2 * (1.0 - 2.0 * ry * ry / r2) / r2
            j12 = a12 + 2.0 * re2 * rx * ry / (r2 * r2)
            det = j11 * j22 - j12 * j12
            conv = ((fx * fx + fy * fy) < 1e-20) & (s2 > 0.25 * re2) & (r2 < 9.0 * re2) & torch.isfinite(det) & (det.abs() > 1e-12)
            mu = 1.0 / torch.where(conv, det, torch.ones_like(det))
            xs_, ys_, mu_, ok_, r2_ = ((x + rx).cpu().numpy(), (y + ry).cpu().numpy(), mu.cpu().numpy(),
                                       conv.cpu().numpy(), r2.cpu().numpy())
            for ci in range(C):
                ims = images_list[ci]
                if ims is None or not ok_[ci] or abs(mu_[ci]) > 1e3:
                    continue
                xr, yr = float(xs_[ci]), float(ys_[ci])
                tol2 = max(r_dup2, float(r2_[ci]))
                # a root of OPPOSITE parity is a different image even inside the dedup
                # radius (2026-11-06: a |mu| = 0.20 saddle 1.6 mas from a 7e5 point mass sat
                # 9.8 mas from the magnified Img4 root and was swallowed by the 2 dp radius)
                if any((xr - im[0]) ** 2 + (yr - im[1]) ** 2 <= tol2 and im[2] * float(mu_[ci]) > 0.0 for im in ims):
                    continue
                ims.append((xr, yr, float(mu_[ci])))


    # -- perturber-zone root completion (numerical, any compact profile) -------
    _ZONE_N = 17             # Newton seeds per side of each perturber box
    _ZONE_MIN_MAS = 10.0     # box half-width = clamp(10 theta_scale, MIN, MAX) [mas]
    _ZONE_MAX_MAS = 60.0

    def _zone_completion(self, arr, images_list, arr_t=None, legacy_tensors=None):
        """Numerical counterpart of :meth:`_pm_secondaries` for EVERY compact
        perturber (point / king / nfw / ...): a dense Newton seed grid in a box
        of half-width clamp(10 theta_scale, 10, 60) mas around each perturber,
        stage-1 Newton at the field dtype with the loose back-projection cut,
        dedup at theta_scale/10, stage-2 fp64 polish with the strict 1e-8
        arcsec verdict (the micro-audit's own two-stage scheme), and every
        validated root farther than 2 dp from all grid roots is appended to
        the candidate's root list. It closes the finder's blind spot for
        extended compact perturbers, where no closed form exists: on
        2026-11-05 a 1e8 h^-1 Msun King (e = 0.86, r_t = 29 mas) hid a
        |mu| = 0.156 saddle 18 mas -- three finest cells -- from its centre
        from both the GPU grid and glafic's maxlev-6 findimg; a zoomed glafic
        found it and the official run built on it was invalid. Appended roots
        go through the ordinary selection rules (>= ignore_global_mag counts
        as an image). Fail-safe: any exception leaves the root lists alone.
        """
        from ..micro_audit import _merge_roots, find_compact_perturbers

        torch, K = self._torch, self._K
        cache = self._cache
        ctx, dp = cache["ctx"], cache["dp"]
        dev = self.device
        boxes = []                                  # (cand, cx, cy, half, theta_scale_mas)
        for c, ims in enumerate(images_list):
            if ims is None:
                continue
            try:
                scene = self.problem.make_scene(np.asarray(arr[:, c], dtype=float))
            except Exception:  # noqa: BLE001
                continue
            for pert in find_compact_perturbers(scene):
                half = min(max(10.0 * pert.theta_scale, self._ZONE_MIN_MAS), self._ZONE_MAX_MAS) / 1000.0
                boxes.append((c, pert.x, pert.y, half, pert.theta_scale))
        if not boxes:
            return
        n = self._ZONE_N
        per_box = n * n
        heavy = (any(name in _SCHRAMM for name, _ in cache["opt_lenses"])
                 or any(name in _SCHRAMM for name, _ in cache["fixed_lenses"]))
        max_seeds = 32768 if heavy else 131072
        dt1 = cache["dt_grid"]
        if dt1 == torch.float32:
            max_seeds *= 2
        max_boxes = max(1, max_seeds // per_box)
        u = torch.linspace(-1.0, 1.0, n, device=dev, dtype=dt1)
        ux, uy = torch.meshgrid(u, u, indexing="xy")
        ux, uy = ux.reshape(-1), uy.reshape(-1)
        reps = []                                   # (box index, x, y)
        for s0 in range(0, len(boxes), max_boxes):
            sl = boxes[s0:s0 + max_boxes]
            B = len(sl)
            cx_t = torch.tensor([b[1] for b in sl], device=dev, dtype=dt1).view(B, 1)
            cy_t = torch.tensor([b[2] for b in sl], device=dev, dtype=dt1).view(B, 1)
            h_t = torch.tensor([b[3] for b in sl], device=dev, dtype=dt1).view(B, 1)
            xi = (cx_t + h_t * ux.view(1, per_box)).reshape(-1)
            yi = (cy_t + h_t * uy.view(1, per_box)).reshape(-1)
            x0, y0 = xi.clone(), yi.clone()
            sp = (2.0 * h_t / (n - 1)).expand(B, per_box).reshape(-1)
            seed_box = torch.arange(B, device=dev).view(B, 1).expand(B, per_box).reshape(-1)
            cand_t = torch.tensor([b[0] for b in sl], device=dev)
            seed_cand = cand_t[seed_box]
            lenses, xs_tgt, ys_tgt = self._gather_local_lenses(seed_cand, dt1, arr_t, legacy_tensors)
            for _ in range(K.DEF_NMAX_POI_ITE):
                ax_t, ay_t, kap, g1, g2, _phi, _mi = self._sum_lensmodel(
                    ctx, lenses, xi, yi, need_kg=True, need_phi=False)
                pxx, pyy, pxy = kap + g1, kap - g1, g2
                ff = xs_tgt - xi + ax_t
                gg = ys_tgt - yi + ay_t
                mm = (1.0 - pxx) * (1.0 - pyy) - pxy * pxy
                xi = xi + ((1.0 - pyy) * ff + pxy * gg) / mm
                yi = yi + ((1.0 - pxx) * gg + pxy * ff) / mm
            ax_t, ay_t, *_rest = self._sum_lensmodel(ctx, lenses, xi, yi, need_kg=False, need_phi=False)
            res2 = (xs_tgt - xi + ax_t) ** 2 + (ys_tgt - yi + ay_t) ** 2
            loose2 = 1.0e-10 if dt1 == torch.float32 else self._BETA_TOL2
            keep = (((xi - x0) ** 2 + (yi - y0) ** 2) <= (2.0 * sp * sp)) & (res2 <= loose2) \
                & torch.isfinite(xi) & torch.isfinite(yi)
            k_idx = torch.nonzero(keep, as_tuple=False).reshape(-1)
            if k_idx.numel() == 0:
                continue
            kb = seed_box[k_idx].cpu().numpy()
            kx = xi[k_idx].cpu().numpy()
            ky = yi[k_idx].cpu().numpy()
            by_box = [[] for _ in range(B)]
            for j in range(len(kb)):
                by_box[int(kb[j])].append((float(kx[j]), float(ky[j]), 0.0))
            for bi in range(B):
                if by_box[bi]:
                    for (x, y, _m) in _merge_roots([by_box[bi]], sl[bi][4] / 10.0):
                        reps.append((s0 + bi, x, y))
        if not reps:
            return
        dt2 = self.dtype
        rb = torch.tensor([r[0] for r in reps], device=dev)
        xr = torch.tensor([r[1] for r in reps], device=dev, dtype=dt2)
        yr = torch.tensor([r[2] for r in reps], device=dev, dtype=dt2)
        cand_all = torch.tensor([b[0] for b in boxes], device=dev)
        rep_cand = cand_all[rb]
        lenses2, xs2, ys2 = self._gather_local_lenses(rep_cand, dt2, arr_t, legacy_tensors)
        kap = g1 = g2 = None
        for _ in range(3):
            ax_t, ay_t, kap, g1, g2, _phi, _mi = self._sum_lensmodel(
                ctx, lenses2, xr, yr, need_kg=True, need_phi=False)
            pxx, pyy, pxy = kap + g1, kap - g1, g2
            ff = xs2 - xr + ax_t
            gg = ys2 - yr + ay_t
            mm = (1.0 - pxx) * (1.0 - pyy) - pxy * pxy
            xr = xr + ((1.0 - pyy) * ff + pxy * gg) / mm
            yr = yr + ((1.0 - pxx) * gg + pxy * ff) / mm
        ax_t, ay_t, kap, g1, g2, _phi, _mi = self._sum_lensmodel(
            ctx, lenses2, xr, yr, need_kg=True, need_phi=False)
        muinv = (1.0 - kap) ** 2 - (g1 * g1 + g2 * g2)
        mag = 1.0 / (muinv + K.DEF_IMAG_CEIL)
        res2 = (xs2 - xr + ax_t) ** 2 + (ys2 - yr + ay_t) ** 2
        ok = (res2 <= self._BETA_TOL2) & torch.isfinite(mag)
        ok_idx = torch.nonzero(ok, as_tuple=False).reshape(-1)
        if ok_idx.numel() == 0:
            return
        oc = rep_cand[ok_idx].cpu().numpy()
        ox = xr[ok_idx].cpu().numpy()
        oy = yr[ok_idx].cpu().numpy()
        om = mag[ok_idx].cpu().numpy()
        r_dup2 = (2.0 * dp) ** 2
        for j in range(len(oc)):
            ims = images_list[int(oc[j])]
            if ims is None:
                continue
            x, y, m = float(ox[j]), float(oy[j]), float(om[j])
            if abs(m) > 1e4:
                continue
            # same-parity duplicates only (see _pm_secondaries): opposite parity = distinct image
            if any((x - im[0]) ** 2 + (y - im[1]) ** 2 <= r_dup2 and im[2] * m > 0.0 for im in ims):
                continue
            ims.append((x, y, m))

    # -- in-loop micro-image protection (auto_check; plan §5a) ----------------
    # AUDIT_N x AUDIT_N uniform seeds per local box; two boxes per triggered
    # (candidate, image) pair: perturber +-20 theta and image +-max(3d, 5 theta)
    _AUDIT_N = 21
    _BETA_TOL2 = 1.0e-16          # (1e-8 arcsec)^2 back-projection validation

    def _losses_for_chunk(self, arr, images_list, offset, loss_out,
                          arr_t=None, legacy_tensors=None):
        """Score one chunk of candidates.

        With auto_check off this is exactly a ``point_source_loss`` loop.
        With auto_check on, selection/Hungarian matching runs first (same
        operations, same floats), triggered (candidate, image) pairs are
        collected across the WHOLE chunk, all their local micro-solves run as
        ONE flat batched Newton pass (:meth:`_flat_local_solve`), and the
        cluster Sigma|mu| replaces only those images' magnifications before
        ``ml_loss``. Untriggered candidates produce bit-identical losses.
        """
        obs, lc = self.obs, self.loss_cfg
        # sub-grid secondaries of point masses (see _pm_secondaries): the
        # finder's blind spot is the one place an optimizer can hide an image
        try:
            if any(n == "point" for n, _s in self._cache["opt_lenses"]) or \
                    any(n == "point" for n, _p in self._cache["fixed_lenses"]) or \
                    (legacy_tensors is not None):
                self._pm_secondaries(images_list, arr_t=arr_t, legacy_tensors=legacy_tensors)
        except Exception as exc:  # noqa: BLE001 -- never let the completion kill a generation
            if not getattr(self, "_pmsec_warned", False):
                self._pmsec_warned = True
                print(f"  [warn] point-mass secondary completion failed "
                      f"({type(exc).__name__}: {exc}); scoring the grid roots only.", flush=True)
        # dense local root search around every compact perturber (see _zone_completion)
        try:
            self._zone_completion(arr, images_list, arr_t=arr_t, legacy_tensors=legacy_tensors)
        except Exception as exc:  # noqa: BLE001
            if not getattr(self, "_zone_warned", False):
                self._zone_warned = True
                print(f"  [warn] perturber-zone root completion failed "
                      f"({type(exc).__name__}: {exc}); scoring without it.", flush=True)

        def _cand_scene(c, ims):
            # only the central-image rule needs the candidate's concrete lens
            # position; skip the decode otherwise (hot loop). None on ANY
            # failure: this also runs inside the per-candidate exception
            # fallback, where re-raising would invalidate the whole chunk —
            # a config-midpoint centre beats losing the generation.
            if not lc.center_image_ignore or not ims:
                return None
            try:
                return self.problem.make_scene(
                    np.asarray(arr[:, c], dtype=float))
            except Exception:  # noqa: BLE001
                return None

        if not self._cache["auto_check"]:
            for c, ims in enumerate(images_list):
                loss_out[offset + c] = point_source_loss(
                    ims, obs, lc, scene=_cand_scene(c, ims))
            return
        try:
            self._losses_checked(arr, images_list, offset, loss_out,
                                 arr_t, legacy_tensors)
        except Exception as exc:  # noqa: BLE001 — fail safe to the plain loss
            if not getattr(self, "_audit_warned", False):
                self._audit_warned = True
                print(f"  [warn] auto_check GPU micro-solve failed "
                      f"({type(exc).__name__}: {exc}); falling back to the "
                      f"unaudited loss for this chunk.", flush=True)
            for c, ims in enumerate(images_list):
                loss_out[offset + c] = point_source_loss(
                    ims, obs, lc, scene=_cand_scene(c, ims))

    def _losses_checked(self, arr, images_list, offset, loss_out,
                        arr_t, legacy_tensors):
        from ..micro_audit import (AUDIT_GATE_CHI2, audit_gate_chi2,
                                   find_compact_perturbers, optimistic_mags,
                                   protect_zones, triggered)
        from .loss import ml_loss
        from .matching import assign_images, select_images

        obs, lc = self.obs, self.loss_cfg
        allow_partial = lc.missing_img_penalty > 0.0
        co = np.asarray(obs.center_offset, dtype=float)
        # frozen at the end of the previous _evaluate call: every chunk of the
        # current generation compares against the same value
        best_prev = self._gate_best if self._audit_gates else float("inf")
        pend: list[dict] = []
        pairs: list[tuple] = []      # (pend_idx, matched_row, Perturber, d_mas)

        from .loss import scene_lens_center

        for c, ims in enumerate(images_list):
            if ims is None:
                loss_out[offset + c] = INVALID_LOSS
                continue
            # scene/perturbers BEFORE selection: trigger zones exempt faint
            # roots from the ignore_global_mag cut, and the candidate's actual
            # lens position drives the central-image rule (same as the CPU
            # checked path — identical floats).
            scene = self.problem.make_scene(np.asarray(arr[:, c], dtype=float))
            perts = find_compact_perturbers(scene)
            protect = protect_zones(perts, obs)
            lens_center = (scene_lens_center(scene)
                           if lc.center_image_ignore else None)
            sel = select_images(ims, obs.n, allow_partial=allow_partial,
                                cfg=lc, lens_center=lens_center,
                                protect=protect or None)
            if sel is None:
                loss_out[offset + c] = INVALID_LOSS
                continue
            n_pred = len(sel)
            if n_pred == 0:
                loss_out[offset + c] = float(obs.n * lc.missing_img_penalty)
                continue
            pred_pos = np.array([[im[0], im[1]] for im in sel], dtype=float)
            pred_mag = np.array([im[2] for im in sel], dtype=float)
            mpos, mmag, delta, oidx = assign_images(
                obs.positions, pred_pos, pred_mag, obs.center_offset)
            base = float(ml_loss(delta, mmag, obs.magnifications[oidx],
                                 obs.mag_errors[oidx], obs.pos_sigma_mas[oidx],
                                 lc, pred_pos=mpos, obs=obs, obs_idx=oidx,
                                 scene=scene)
                         + (obs.n - n_pred) * lc.missing_img_penalty)
            model_xy = mpos - co
            trigs = []
            if perts:
                for i in range(len(mmag)):
                    t = triggered(perts, float(model_xy[i, 0]),
                                  float(model_xy[i, 1]))
                    if t is not None:
                        trigs.append((i, t))
            if not trigs:
                loss_out[offset + c] = base
                continue
            # audit loss gates (V0.7.2): the substitution can only RAISE a
            # triggered image's |mu| (Sigma|mu| >= |mu_single|), so the
            # audited loss is bounded below by `base` with every triggered
            # image's magnification term erased. Gating on that OPTIMISTIC
            # bound keeps the invariant "a would-be record breaker is always
            # audited" in BOTH directions — including candidates whose |mu|
            # deficit only the blend can erase (obs-boosted flux anomalies,
            # the primary substructure use case).
            if self._audit_gates:
                mag_type = getattr(lc, "mag_type", "abs")
                if self._cache.get("auto_check_strict", False):
                    # auto_check = 2 (V0.7.3): strict gates on the ACTUAL
                    # values — audit only a would-be record breaker whose
                    # fixed-convention chi2 is already acceptable. When every
                    # image sits in a trigger zone (king-like rc of tens of
                    # mas) the optimistic bound below erases the whole mag
                    # chi2 and stops gating; this mode keeps the audit rare
                    # at the cost of not rescuing obs-boosted blends in-loop
                    # (the report layer still audits the winner).
                    if (base >= best_prev
                            or audit_gate_chi2(delta, mmag, obs, oidx, mag_type)
                            > AUDIT_GATE_CHI2):
                        loss_out[offset + c] = base
                        continue
                elif mag_type == "ratio":
                    # flux ratios: the free normalisation ties every image
                    # together, so neither bound has a closed-form relief --
                    # score the candidate with the triggered rows at their
                    # best case (micro_audit.optimistic_mags)
                    mm_opt = optimistic_mags(
                        mmag, obs.magnifications[oidx], obs.mag_errors[oidx],
                        [i for i, _t in trigs], "ratio")
                    gate_opt = audit_gate_chi2(delta, mm_opt, obs, oidx,
                                               "ratio")
                    opt_bound = float(
                        ml_loss(delta, mm_opt, obs.magnifications[oidx],
                                obs.mag_errors[oidx],
                                obs.pos_sigma_mas[oidx], lc,
                                pred_pos=mpos, obs=obs, obs_idx=oidx,
                                scene=scene)
                        + (obs.n - n_pred) * lc.missing_img_penalty)
                    if opt_bound > best_prev or gate_opt > AUDIT_GATE_CHI2:
                        loss_out[offset + c] = base
                        continue
                else:
                    ti = np.asarray([i for i, _t in trigs], dtype=int)
                    om, oe = (obs.magnifications[oidx][ti],
                              obs.mag_errors[oidx][ti])
                    terms = ((np.abs(mmag[ti]) - np.abs(om)) / oe) ** 2
                    relief_gate = float(np.sum(terms))
                    relief_user = relief_gate if lc.abs_mag else float(
                        np.sum(((mmag[ti] - om) / oe) ** 2))
                    gate_opt = (audit_gate_chi2(delta, mmag, obs, oidx)
                                - relief_gate)
                    if lc.loss_block is None:
                        opt_bound = base - lc.coef_b * relief_user
                    else:
                        # user Loss (V0.8): no closed-form relief — evaluate
                        # the block with the triggered images' magnification
                        # residuals erased (pred := obs), the best the
                        # Sigma|mu| substitution could do
                        mm_opt = mmag.copy()
                        mm_opt[ti] = om
                        opt_bound = float(
                            ml_loss(delta, mm_opt, obs.magnifications[oidx],
                                    obs.mag_errors[oidx],
                                    obs.pos_sigma_mas[oidx], lc,
                                    pred_pos=mpos, obs=obs, obs_idx=oidx,
                                    scene=scene)
                            + (obs.n - n_pred) * lc.missing_img_penalty)
                    if opt_bound > best_prev or gate_opt > AUDIT_GATE_CHI2:
                        loss_out[offset + c] = base
                        continue
            st = {"c": c, "delta": delta, "mmag": mmag.copy(), "oidx": oidx,
                  "n_pred": n_pred, "model_xy": model_xy, "mpos": mpos,
                  "scene": scene}
            pi = len(pend)
            pend.append(st)
            for (i, t) in trigs:
                pairs.append((pi, i, t[0], t[1]))

        if pend:
            self._flat_local_solve(pend, pairs, arr_t, legacy_tensors)
            for st in pend:
                oidx = st["oidx"]
                base = ml_loss(st["delta"], st["mmag"],
                               obs.magnifications[oidx],
                               obs.mag_errors[oidx],
                               obs.pos_sigma_mas[oidx], lc,
                               pred_pos=st["mpos"], obs=obs, obs_idx=oidx,
                               scene=st["scene"])
                loss_out[offset + st["c"]] = float(
                    base + (obs.n - st["n_pred"]) * lc.missing_img_penalty)

    def _flat_local_solve(self, pend, pairs, arr_t, legacy_tensors):
        """All triggered pairs of a chunk as batched Newton passes, SLICED so
        the seed count stays memory-bounded: with Schramm-quadrature models a
        (256, Nseed) intermediate materializes per kernel call, and a fully
        converged worst-case population (every candidate x every image
        triggered, ~1500 boxes = ~7e5 seeds) would otherwise blow past the
        GPU memory envelope and crawl in near-OOM mode."""
        per_box = self._AUDIT_N * self._AUDIT_N
        heavy = (any(name in _SCHRAMM for name, _ in self._cache["opt_lenses"])
                 or any(name in _SCHRAMM
                        for name, _ in self._cache["fixed_lenses"]))
        max_seeds = 32768 if heavy else 131072
        if self._cache["dt_grid"] == self._torch.float32:
            max_seeds *= 2                 # fp32 halves the bytes per seed
        max_pairs = max(1, max_seeds // (2 * per_box))
        reps: list[tuple] = []             # (global pair idx, x, y)
        for s in range(0, len(pairs), max_pairs):
            for (p_local, x, y) in self._stage1_reps(
                    pend, pairs[s:s + max_pairs], arr_t, legacy_tensors):
                reps.append((s + p_local, x, y))
        if reps:
            # stage 2 once, across ALL slices: per-call fixed overhead of the
            # kernels dominates at these sizes, so paying it per slice was
            # measurably slower than one aggregated pass.
            self._stage2_substitute(pend, pairs, reps, arr_t, legacy_tensors)

    def _gather_local_lenses(self, seed_cand, dt, arr_t, legacy_tensors):
        """Per-seed lens stack + source target for the local audit: locked
        components stay floats, per-candidate parameters are gathered from
        the chunk's fp64 master tensors and cast to ``dt``."""
        torch = self._torch
        cache = self._cache
        lenses = list(cache["fixed_lenses"])
        if legacy_tensors is not None:
            sx_t, sy_t, lm_t = legacy_tensors
            zl = cache["lens_z"]
            for k in range(sx_t.shape[1]):
                m_k = torch.pow(10.0, lm_t[:, k])[seed_cand].to(dt)
                x_k = sx_t[:, k][seed_cand].to(dt)
                y_k = sy_t[:, k][seed_cand].to(dt)
                lenses.append(("point", (zl, m_k, x_k, y_k,
                                         0.0, 0.0, 0.0, 0.0)))
            xs_tgt = float(cache["source_x"])
            ys_tgt = float(cache["source_y"])
        else:
            for name, p in self._opt_lenses_t(arr_t):
                q = tuple(v.view(-1)[seed_cand].to(dt)
                          if torch.is_tensor(v) else v for v in p)
                lenses.append((name, q))
            sx_src, sy_src = self._source_xy_t(arr_t)
            xs_tgt = sx_src[seed_cand].to(dt)
            ys_tgt = sy_src[seed_cand].to(dt)
        return lenses, xs_tgt, ys_tgt

    def _stage1_reps(self, pend, pairs, arr_t, legacy_tensors):
        """One memory-bounded slice of pairs, two-stage:

        Stage 1 (bulk, at ``dt_grid`` — fp32 under gpu_precision 32/48): all
        seeds Newton-refined; survivors of the runaway reject + a LOOSE
        back-projection cut (1e-5 arcsec at fp32, comfortably above fp32's
        ~1e-7 convergence floor) are deduped at theta_scale/10 into a handful
        of representative roots per pair.

        Stage 2 (polish, ALWAYS fp64, but only on those few representatives —
        negligible cost): 3 more Newton steps restore machine-precision
        roots, the STRICT 1e-8 arcsec validation rejects any surviving
        non-root (near-critical phantoms whose fp32 residual was
        magnification-compressed under the loose cut), and the
        magnifications are recomputed in fp64. Then re-dedup (polish can
        merge representatives), ownership-filter, and substitute Sigma|mu|.

        This keeps the expensive Schramm field work at fp32 speed while the
        accepted roots and their mu are fp64-trustworthy — the pure-fp32
        variant let DE dig into near-critical noise needles (SIE-pm @32:
        nominal 9.93 vs physical 215), and forcing the whole audit to fp64
        was ~an order of magnitude slower on Schramm-heavy models."""
        from ..micro_audit import _merge_roots

        torch, K = self._torch, self._K
        cache = self._cache
        ctx = cache["ctx"]
        dt1 = cache["dt_grid"]                 # fp32 at gpu_precision 32/48
        dev = self.device
        n = self._AUDIT_N
        per_box = n * n
        P = len(pairs)

        # unit grid in [-1, 1]^2, reused for every box
        u = torch.linspace(-1.0, 1.0, n, device=dev, dtype=dt1)
        ux, uy = torch.meshgrid(u, u, indexing="xy")
        ux = ux.reshape(-1)
        uy = uy.reshape(-1)

        cxs, cys, halves, cand_of_pair = [], [], [], []
        for (pi, i, pert, d_mas) in pairs:
            st = pend[pi]
            ts = pert.theta_scale / 1000.0
            ix, iy = st["model_xy"][i]
            cxs.extend([pert.x, float(ix)])
            cys.extend([pert.y, float(iy)])
            halves.extend([20.0 * ts,
                           max(3.0 * d_mas / 1000.0, 5.0 * ts)])
            cand_of_pair.append(st["c"])
        B = 2 * P
        cx_t = torch.tensor(cxs, device=dev, dtype=dt1).view(B, 1)
        cy_t = torch.tensor(cys, device=dev, dtype=dt1).view(B, 1)
        h_t = torch.tensor(halves, device=dev, dtype=dt1).view(B, 1)
        xi = (cx_t + h_t * ux.view(1, per_box)).reshape(-1)
        yi = (cy_t + h_t * uy.view(1, per_box)).reshape(-1)
        x0, y0 = xi.clone(), yi.clone()
        sp = (2.0 * h_t / (n - 1)).expand(B, per_box).reshape(-1)
        # seed -> chunk-candidate index / pair index
        box_pair = torch.tensor([p // 2 for p in range(B)], device=dev)
        seed_pair = box_pair.view(B, 1).expand(B, per_box).reshape(-1)
        cand_t = torch.tensor(cand_of_pair, device=dev)
        seed_cand = cand_t[seed_pair]

        lenses, xs_tgt, ys_tgt = self._gather_local_lenses(
            seed_cand, dt1, arr_t, legacy_tensors)

        for _ in range(K.DEF_NMAX_POI_ITE):
            ax_t, ay_t, kap, g1, g2, _phi, _mi = self._sum_lensmodel(
                ctx, lenses, xi, yi, need_kg=True, need_phi=False)
            pxx, pyy, pxy = kap + g1, kap - g1, g2
            ff = xs_tgt - xi + ax_t
            gg = ys_tgt - yi + ay_t
            mm = (1.0 - pxx) * (1.0 - pyy) - pxy * pxy
            xi = xi + ((1.0 - pyy) * ff + pxy * gg) / mm
            yi = yi + ((1.0 - pxx) * gg + pxy * ff) / mm
        ax_t, ay_t, *_rest = self._sum_lensmodel(
            ctx, lenses, xi, yi, need_kg=False, need_phi=False)
        # LOOSE back-projection cut: kill obvious non-roots cheaply. A true
        # root's residual sits at the stage-1 dtype's convergence floor
        # (fp32 ~1e-7 arcsec, fp64 ~1e-15); the strict verdict is stage 2's.
        res2 = (xs_tgt - xi + ax_t) ** 2 + (ys_tgt - yi + ay_t) ** 2
        loose2 = 1.0e-10 if dt1 == torch.float32 else self._BETA_TOL2
        keep = (((xi - x0) ** 2 + (yi - y0) ** 2) <= (2.0 * sp * sp)) \
            & (res2 <= loose2)

        k_idx = torch.nonzero(keep, as_tuple=False).reshape(-1)
        if k_idx.numel() == 0:
            return []
        kp = seed_pair[k_idx].cpu().numpy()
        kx = xi[k_idx].cpu().numpy()
        ky = yi[k_idx].cpu().numpy()
        cand_by_pair = [[] for _ in range(P)]
        for j in range(len(kp)):
            cand_by_pair[int(kp[j])].append((float(kx[j]), float(ky[j]), 0.0))

        # dedup to representatives BEFORE the fp64 polish: a handful of
        # points per pair, so the fp64 stage costs next to nothing.
        reps = []
        for p, (pi, i, pert, _d) in enumerate(pairs):
            if not cand_by_pair[p]:
                continue
            for (x, y, _m) in _merge_roots([cand_by_pair[p]],
                                           pert.theta_scale / 10.0):
                reps.append((p, x, y))
        return reps

    def _stage2_substitute(self, pend, pairs, reps, arr_t, legacy_tensors):
        """fp64 polish + strict validation of the stage-1 representatives
        (one aggregated pass for the whole chunk), then dedup / ownership /
        Sigma|mu| substitution — see :meth:`_stage1_reps`."""
        from ..micro_audit import _merge_roots

        torch, K = self._torch, self._K
        cache = self._cache
        ctx = cache["ctx"]
        dev = self.device
        P = len(pairs)
        cand_t = torch.tensor([pend[pi]["c"] for (pi, _i, _p, _d) in pairs],
                              device=dev)
        rep_pair = [r[0] for r in reps]
        rep_x = [r[1] for r in reps]
        rep_y = [r[2] for r in reps]

        dt2 = self.dtype
        rp_t = torch.tensor(rep_pair, device=dev)
        xr = torch.tensor(rep_x, device=dev, dtype=dt2)
        yr = torch.tensor(rep_y, device=dev, dtype=dt2)
        rep_cand = cand_t[rp_t]
        lenses2, xs2, ys2 = self._gather_local_lenses(
            rep_cand, dt2, arr_t, legacy_tensors)
        kap = g1 = g2 = None
        for _ in range(3):
            ax_t, ay_t, kap, g1, g2, _phi, _mi = self._sum_lensmodel(
                ctx, lenses2, xr, yr, need_kg=True, need_phi=False)
            pxx, pyy, pxy = kap + g1, kap - g1, g2
            ff = xs2 - xr + ax_t
            gg = ys2 - yr + ay_t
            mm = (1.0 - pxx) * (1.0 - pyy) - pxy * pxy
            xr = xr + ((1.0 - pyy) * ff + pxy * gg) / mm
            yr = yr + ((1.0 - pxx) * gg + pxy * ff) / mm
        ax_t, ay_t, kap, g1, g2, _phi, _mi = self._sum_lensmodel(
            ctx, lenses2, xr, yr, need_kg=True, need_phi=False)
        muinv = (1.0 - kap) ** 2 - (g1 * g1 + g2 * g2)
        mag = 1.0 / (muinv + K.DEF_IMAG_CEIL)
        res2 = (xs2 - xr + ax_t) ** 2 + (ys2 - yr + ay_t) ** 2
        ok = res2 <= self._BETA_TOL2            # strict fp64 verdict
        ok_idx = torch.nonzero(ok, as_tuple=False).reshape(-1)
        if ok_idx.numel() == 0:
            return
        op = rp_t[ok_idx].cpu().numpy()
        oxp = xr[ok_idx].cpu().numpy()
        oyp = yr[ok_idx].cpu().numpy()
        omp = mag[ok_idx].cpu().numpy()
        roots_of = [[] for _ in range(P)]
        for j in range(len(op)):
            roots_of[int(op[j])].append(
                (float(oxp[j]), float(oyp[j]), float(omp[j])))

        for p, (pi, i, pert, _d) in enumerate(pairs):
            if not roots_of[p]:
                continue                       # fail safe: keep single root
            st = pend[pi]
            ix, iy = st["model_xy"][i]
            # re-dedup: polish may have merged two stage-1 representatives
            roots = _merge_roots([roots_of[p]], pert.theta_scale / 10.0)
            total = 0.0
            found = False
            for (x, y, m) in roots:
                d_own = (x - ix) ** 2 + (y - iy) ** 2
                if all(d_own <= (x - st["model_xy"][j, 0]) ** 2
                       + (y - st["model_xy"][j, 1]) ** 2
                       for j in range(len(st["model_xy"])) if j != i):
                    total += abs(m)
                    found = True
            if found:
                st["mmag"][i] = total


    # -- objective -----------------------------------------------------------
    def __call__(self, params_arr):
        try:
            out = self._evaluate(params_arr)
        except Exception as exc:  # noqa: BLE001 - never let DE die on a GPU hiccup
            # ...but say WHY once: with the generalized path a config/memory
            # problem (e.g. CUDA OOM on a huge grid) would otherwise surface
            # only as a run stuck at loss 1e15 with no diagnostic.
            if not getattr(self, "_warned", False):
                self._warned = True
                print(f"  [warn] batched GPU objective failed "
                      f"({type(exc).__name__}: {exc}); returning INVALID_LOSS "
                      f"for the whole population. If this is a GPU "
                      f"out-of-memory, lower {_CHUNK_ENV} (default 32/128 at "
                      f"fp64, 64/256 with fp32 fields) or shrink the grid.",
                      flush=True)
            self._fail_streak = getattr(self, "_fail_streak", 0) + 1
            if self._fail_streak >= _MAX_FAIL_STREAK:
                # Returning INVALID forever is indistinguishable from a run
                # that is merely fitting badly: DE early-stops on the flat
                # landscape and writes a random candidate out as "the result".
                raise RuntimeError(
                    f"the batched GPU objective failed on {self._fail_streak} "
                    f"consecutive generations ({type(exc).__name__}: {exc}). "
                    f"Every candidate scored INVALID_LOSS, so this run is not "
                    f"optimizing; stopping instead of reporting a meaningless "
                    f"best fit.") from exc
            arr = np.asarray(params_arr)
            popsize = arr.shape[1] if arr.ndim == 2 else 1
            return np.full(popsize, INVALID_LOSS)
        self._fail_streak = 0
        return out

    def _batch_tensors(self, arr):
        """Build (sx, sy, log_m) torch tensors of shape (popsize, K) from an
        ``(ndim, popsize)`` candidate array."""
        torch = self._torch
        popsize = arr.shape[1]
        points = self._cache["points"]
        Kk = len(points)

        def col(slot_key, k):
            kind, val = points[k][slot_key]
            return arr[val] if kind == "dim" else np.full(popsize, val)

        sx = np.stack([col("x", k) for k in range(Kk)], axis=1)
        sy = np.stack([col("y", k) for k in range(Kk)], axis=1)
        lm = np.stack([_as_log10(points[k]["mass"], col("mass", k)) for k in range(Kk)], axis=1)
        dev, dt = self.device, self.dtype
        return (torch.tensor(sx, device=dev, dtype=dt),
                torch.tensor(sy, device=dev, dtype=dt),
                torch.tensor(lm, device=dev, dtype=dt))

    def images_for(self, candidate):
        """Images ``[(x, y, mag), ...]`` for a single candidate, via the SAME
        batched solver that drives the optimization (so a result figure matches
        what the optimizer saw)."""
        if self._cache is None:
            self._build_cache()
        arr = np.asarray(candidate, dtype=float).reshape(-1, 1)
        if not self._cache["legacy"]:
            arr_t = self._torch.tensor(arr, dtype=self.dtype, device=self.device)
            return self._solve_general(arr_t)[0]
        sx_t, sy_t, lm_t = self._batch_tensors(arr)
        out = self._solve(sx_t, sy_t, lm_t,
                          float(self._cache["source_x"]), float(self._cache["source_y"]))
        return out[0]

    def _evaluate(self, params_arr):
        if self._cache is None:
            self._build_cache()
        arr = np.asarray(params_arr, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        popsize = arr.shape[1]
        loss = np.empty(popsize)

        if not self._cache["legacy"]:
            torch = self._torch
            s = 0
            while s < popsize:
                # re-read every pass: an OOM below halves it in place, and the
                # smaller size must take effect from this slice onward
                chunk = self._cache["chunk"]
                sub = arr[:, s:s + chunk]
                try:
                    arr_t = torch.tensor(sub, dtype=self.dtype, device=self.device)
                    images = self._solve_general(arr_t)
                    self._losses_for_chunk(sub, images, s, loss, arr_t=arr_t)
                except Exception as exc:  # noqa: BLE001
                    if not _is_oom(exc) or chunk <= 1:
                        raise
                    # The Schramm quadrature materializes a
                    # (256, chunk, ny, nx) intermediate, so the memory envelope
                    # is linear in the chunk; halving it is the one knob that
                    # cannot change a single loss (chunking is pure batching).
                    # Retry the SAME slice: _losses_for_chunk runs only after
                    # _solve_general returns, and a partial write is covered by
                    # the sub-slices that replace it.
                    arr_t = images = None
                    self._cache["chunk"] = new = max(1, chunk // 2)
                    try:
                        torch.cuda.empty_cache()
                    except Exception:  # noqa: BLE001
                        pass
                    print(f"  [gpu] CUDA out of memory at chunk={chunk}; "
                          f"retrying this population slice at {new} (losses "
                          f"are unaffected -- the chunk size is pure "
                          f"batching). Put 'chunk_size = {new}' in the .dat "
                          f"to start here and skip the probing.", flush=True)
                    continue
                s += chunk
            self._note_generation(loss)
            return loss

        sx_t, sy_t, lm_t = self._batch_tensors(arr)
        all_images = self._solve(sx_t, sy_t, lm_t,
                                 float(self._cache["source_x"]),
                                 float(self._cache["source_y"]))
        self._losses_for_chunk(arr, all_images, 0, loss,
                               legacy_tensors=(sx_t, sy_t, lm_t))
        self._note_generation(loss)
        return loss

    def _note_generation(self, loss) -> None:
        """Fold a completed generation's losses into the gate-1 reference.
        Called once per _evaluate — AFTER all chunks — so the reference stays
        frozen within a generation (chunk order cannot matter)."""
        if self._audit_gates and loss.size:
            m = float(np.min(loss))
            if m < self._gate_best:
                self._gate_best = m

    # -- checkpoint hooks (V0.8.2) --------------------------------------------
    def state_dict(self) -> dict:
        """Per-run state an optimizer checkpoint must carry for an exact
        resume: the gate-1 reference (the best loss of any completed
        generation, which decides which candidates get micro-audited) and the
        chunk size the run had settled on."""
        return {"gate_best": float(self._gate_best),
                "chunk": (int(self._cache["chunk"]) if self._cache else
                          getattr(self, "_chunk_hint", None))}

    def load_state_dict(self, state: dict) -> None:
        gb = state.get("gate_best")
        if gb is not None:
            self._gate_best = float(gb)
        chunk = state.get("chunk")
        if chunk:
            self._chunk_hint = int(chunk)
            if self._cache is not None and int(chunk) < self._cache["chunk"]:
                self._cache["chunk"] = int(chunk)


def _as_log10(mass_slot, values):
    # mass dim candidates are already log10 (is_mass dims search in log space);
    # a fixed/locked mass is linear and must be converted.
    kind, _ = mass_slot
    if kind == "dim":
        return values
    return np.log10(np.maximum(values, 1e-300))

"""User-defined cost functions (V0.8): ``######`` ``Loss`` blocks.

A ``.dat`` may carry a fenced Python block

.. code-block:: text

    ######
    Loss = LOSS_COEF_A * chi2_pos + LOSS_COEF_B * chi2_mag + penalty + mag_trend
    ######

which the parser captures verbatim as a :class:`~core.format.values.CodeBlock`
under the ``Loss`` key (``Loss_1`` .. ``Loss_3`` for a fine_tuning round). This
module compiles such a block once and evaluates it per candidate with the
built-in variables listed in :data:`POINT_VARIABLES` / :data:`EXTEND_VARIABLES`
(the "building blocks" shown in the WebUI's locked header), keeps the shipped
presets, and reads/writes the per-workspace preset registry
(``InputFiles/.cost_functions.json``).

Precedence for the loss a run uses (resolved in :func:`core.format.api.load_config`):

1. a ``Loss`` block in the selected ``.dat`` files;
2. otherwise, explicitly written legacy keys (``LOSS_COEF_A/B``,
   ``LOSS_PENALTY_PL`` for the point path, ``W_*`` for the extend path):
   the historical formula, with a deprecation warning;
3. otherwise the registry's active preset for the file's mode;
4. otherwise the built-in ``legacy`` preset — which is the historical formula
   and runs on the native numpy path (no Python execution per candidate).

The evaluation namespace is deliberately small (``np``, ``math`` and a short
list of builtins); this guards against accidents, not against a hostile
``.dat`` — the file is the user's own input. Never imports torch.
"""
from __future__ import annotations

import ast
import builtins
import json
import keyword
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from ..format.values import CodeBlock

#: candidate-rejection sentinel (== core.optimize.objective.INVALID_LOSS)
INVALID_LOSS = 1.0e15

TARGETS = ("Loss", "Loss_1", "Loss_2", "Loss_3")
MODES = ("point", "extend")

REGISTRY_FILENAME = ".cost_functions.json"
REGISTRY_FORMAT = "glade-costfn-v1"
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")

_SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int",
    "isinstance", "len", "list", "max", "min", "pow", "range", "reversed",
    "round", "set", "sorted", "sum", "tuple", "zip", "True", "False", "None",
)
SAFE_BUILTINS = {n: getattr(builtins, n) for n in _SAFE_BUILTIN_NAMES
                 if hasattr(builtins, n)}


# --------------------------------------------------------------------------- #
# built-in variable catalogue (the locked header + completion items)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Variable:
    name: str
    doc_en: str
    doc_zh: str
    group: str = "scalar"      # 'scalar' | 'array' | 'per_image' | 'module'

    def doc(self, lang: str = "en") -> str:
        return self.doc_zh if lang == "zh" else self.doc_en


POINT_VARIABLES: tuple[Variable, ...] = (
    Variable("chi2_pos", "sum over matched images of (delta_pos / obs_pos_sigma)^2",
             "匹配像的 (delta_pos / obs_pos_sigma)^2 之和"),
    Variable("chi2_mag", "sum of ((mu_pred - mu_obs) / obs_mag_err)^2; |mu| on both "
             "sides when abs_mag = True (default). Under mag_type = 'ratio' mu_pred is "
             "mag_norm * mu and mu_obs the flux ratio",
             "((mu_pred - mu_obs) / obs_mag_err)^2 之和；abs_mag = True（默认）时两边取 |mu|。"
             "mag_type = 'ratio' 时 mu_pred 为 mag_norm * mu，mu_obs 为流量比"),
    Variable("penalty", "legacy over-tolerance term: sum over images with delta_pos > "
             "obs_pos_sigma of LOSS_PENALTY_PL * delta_pos",
             "旧版超容差罚项：对 delta_pos > obs_pos_sigma 的像求和 LOSS_PENALTY_PL * delta_pos"),
    Variable("mag_trend", "mag_trend_coef * mag_trend_raw (the one-sided |mu| headroom "
             "prior; 0 when mag_trend_coef = 0)",
             "mag_trend_coef * mag_trend_raw（单侧 |mu| 余量先验；mag_trend_coef = 0 时为 0）"),
    Variable("mag_trend_raw", "sum of max(0, |mu_pred| - |mu_obs|) over matched images "
             "(mu_pred = mag_norm * mu under mag_type = 'ratio')",
             "匹配像的 max(0, |mu_pred| - |mu_obs|) 之和（mag_type = 'ratio' 时 mu_pred = mag_norm * mu）"),
    Variable("LOSS_COEF_A", ".dat key LOSS_COEF_A (default 4); fine_tuning legacy tuples "
             "override it per round", ".dat 键 LOSS_COEF_A（默认 4）；旧式 fine_tuning 元组按轮覆盖"),
    Variable("LOSS_COEF_B", ".dat key LOSS_COEF_B (default 1)", ".dat 键 LOSS_COEF_B（默认 1）"),
    Variable("LOSS_PENALTY_PL", ".dat key LOSS_PENALTY_PL (default 10000)",
             ".dat 键 LOSS_PENALTY_PL（默认 10000）"),
    Variable("mag_trend_coef", ".dat key mag_trend_coef (default 0)", ".dat 键 mag_trend_coef（默认 0）"),
    Variable("abs_mag", ".dat key abs_mag (True/False)", ".dat 键 abs_mag（True/False）"),
    Variable("mag_type", ".dat key mag_type: 'abs' (obs_mag are magnifications) or "
             "'ratio' (obs_mag are flux ratios)",
             ".dat 键 mag_type：'abs'（obs_mag 是放大率）或 'ratio'（obs_mag 是流量比）"),
    Variable("mag_norm", "the free flux normalisation N of mag_type = 'ratio', solved for "
             "this candidate (model flux ratio = mag_norm * |pred_mag|); 1.0 under 'abs'",
             "mag_type = 'ratio' 下为本候选解出的自由流量归一化 N（模型流量比 = "
             "mag_norm * |pred_mag|）；'abs' 下为 1.0"),
    Variable("n_img", "number of observed images", "观测像数"),
    Variable("n_pred", "number of predicted images matched to observed ones",
             "与观测像匹配上的预测像数"),
    Variable("n_missing", "n_img - n_pred (only > 0 when missing_img_penalty > 0; the "
             "n_missing * missing_img_penalty term is added OUTSIDE Loss)",
             "n_img - n_pred（仅 missing_img_penalty > 0 时可能 > 0；n_missing * missing_img_penalty 在 Loss 之外另加）"),
    Variable("missing_img_penalty", ".dat key missing_img_penalty", ".dat 键 missing_img_penalty"),
    # arrays
    Variable("obs_pos_x", "observed image x [arcsec], engine frame (obs_x_flip applied)",
             "观测像 x [arcsec]，引擎坐标系（已应用 obs_x_flip）", "array"),
    Variable("obs_pos_y", "observed image y [arcsec]", "观测像 y [arcsec]", "array"),
    Variable("obs_pos_sigma", "observed position 1-sigma [mas]", "观测位置 1σ [mas]", "array"),
    Variable("obs_mag", "observed magnification (signed as written in the .dat); the "
             "flux ratio under mag_type = 'ratio'",
             "观测放大率（按 .dat 中的符号）；mag_type = 'ratio' 时为流量比", "array"),
    Variable("obs_mag_err", "observed magnification 1-sigma", "观测放大率 1σ", "array"),
    Variable("pred_pos_x", "matched predicted image x [arcsec] (+center_offset; NaN if unmatched)",
             "匹配的预测像 x [arcsec]（含 center_offset；未匹配为 NaN）", "array"),
    Variable("pred_pos_y", "matched predicted image y [arcsec]", "匹配的预测像 y [arcsec]", "array"),
    Variable("pred_mag", "matched predicted magnification, signed (Sigma|mu| when audited); "
             "always the model's own mu, never multiplied by mag_norm",
             "匹配的预测放大率，带符号（审计时为 Σ|mu|）；始终是模型自己的 mu，不乘 mag_norm", "array"),
    Variable("delta_pos", "|pred - obs| separation [mas]", "预测-观测距离 [mas]", "array"),
    Variable("delta_x", "pred_x - obs_x [mas]", "pred_x - obs_x [mas]", "array"),
    Variable("delta_y", "pred_y - obs_y [mas]", "pred_y - obs_y [mas]", "array"),
    Variable("chi2_pos_img", "(delta_pos / obs_pos_sigma)^2 per image (0 if unmatched)",
             "逐像 (delta_pos / obs_pos_sigma)^2（未匹配为 0）", "array"),
    Variable("chi2_mag_img", "magnification chi2 term per image (0 if unmatched)",
             "逐像放大率 chi2 项（未匹配为 0）", "array"),
    Variable("matched", "bool per image: True when a predicted image was matched",
             "逐像布尔：该观测像是否匹配到预测像", "array"),
    # per-image scalars
    Variable("obs_img{k}_pos_x", "observed x of image k [arcsec]", "第 k 像观测 x [arcsec]", "per_image"),
    Variable("obs_img{k}_pos_y", "observed y of image k [arcsec]", "第 k 像观测 y [arcsec]", "per_image"),
    Variable("obs_img{k}_pos_sigma", "position sigma of image k [mas]", "第 k 像位置 σ [mas]", "per_image"),
    Variable("obs_img{k}_mag", "observed magnification of image k", "第 k 像观测放大率", "per_image"),
    Variable("obs_img{k}_mag_err", "magnification sigma of image k", "第 k 像放大率 σ", "per_image"),
    Variable("pred_img{k}_pos_x", "predicted x of image k [arcsec] (NaN if unmatched)",
             "第 k 像预测 x [arcsec]（未匹配为 NaN）", "per_image"),
    Variable("pred_img{k}_pos_y", "predicted y of image k [arcsec]", "第 k 像预测 y [arcsec]", "per_image"),
    Variable("pred_img{k}_mag", "predicted magnification of image k (signed)",
             "第 k 像预测放大率（带符号）", "per_image"),
    Variable("delta_img{k}", "|pred - obs| of image k [mas]", "第 k 像预测-观测距离 [mas]", "per_image"),
    Variable("delta_img{k}_x", "pred_x - obs_x of image k [mas]", "第 k 像 pred_x - obs_x [mas]", "per_image"),
    Variable("delta_img{k}_y", "pred_y - obs_y of image k [mas]", "第 k 像 pred_y - obs_y [mas]", "per_image"),
    Variable("chi2_pos_img{k}", "position chi2 term of image k", "第 k 像位置 chi2 项", "per_image"),
    Variable("chi2_mag_img{k}", "magnification chi2 term of image k", "第 k 像放大率 chi2 项", "per_image"),
    # modules / sentinels
    Variable("np", "numpy", "numpy", "module"),
    Variable("math", "the math module", "math 模块", "module"),
    Variable("INVALID", "assign Loss = INVALID to reject the candidate outright",
             "令 Loss = INVALID 可直接拒绝该候选", "module"),
)

EXTEND_VARIABLES: tuple[Variable, ...] = (
    Variable("pos", "glafic c2calc image-position chi2 (0 when the SN is under-imaged and "
             "missing_img_penalty > 0)", "glafic c2calc 像位置 chi2（欠像且 missing_img_penalty > 0 时为 0）"),
    Variable("flux", "flux / magnitude chi2 (0 when under-imaged)", "流量/星等 chi2（欠像时为 0）"),
    Variable("td", "time-delay chi2 (0 when under-imaged)", "时间延迟 chi2（欠像时为 0）"),
    Variable("prior_pt", "point-source parameter prior chi2 (0 when under-imaged)",
             "点源参数先验 chi2（欠像时为 0）"),
    Variable("pixel", "extended-source pixel chi2", "扩展源像素 chi2"),
    Variable("prior_ext", "extended-source parameter prior chi2", "扩展源参数先验 chi2"),
    Variable("prior_lens", "lens parameter prior chi2", "透镜参数先验 chi2"),
    Variable("penalty", "glafic physical-range penalty (0 when under-imaged)",
             "glafic 物理范围罚项（欠像时为 0）"),
    Variable("W_POS", ".dat key W_POS (default 1)", ".dat 键 W_POS（默认 1）"),
    Variable("W_FLUX", ".dat key W_FLUX (default 1)", ".dat 键 W_FLUX（默认 1）"),
    Variable("W_TD", ".dat key W_TD (default 1)", ".dat 键 W_TD（默认 1）"),
    Variable("W_EXT", ".dat key W_EXT (default 1)", ".dat 键 W_EXT（默认 1）"),
    Variable("W_PRIOR", ".dat key W_PRIOR (default 1)", ".dat 键 W_PRIOR（默认 1）"),
    Variable("n_missing", "observed - predicted SN images (the n_missing * "
             "missing_img_penalty term is added OUTSIDE Loss)",
             "观测像数 - 预测像数（n_missing * missing_img_penalty 在 Loss 之外另加）"),
    Variable("missing_img_penalty", ".dat key missing_img_penalty", ".dat 键 missing_img_penalty"),
    Variable("np", "numpy", "numpy", "module"),
    Variable("math", "the math module", "math 模块", "module"),
    Variable("INVALID", "assign Loss = INVALID to reject the candidate outright",
             "令 Loss = INVALID 可直接拒绝该候选", "module"),
)

_PER_IMAGE_PREFIXES = ("obs_img", "pred_img", "delta_img", "chi2_pos_img", "chi2_mag_img")


# --------------------------------------------------------------------------- #
# model-parameter variables: the candidate's own lens / source / cosmology
# values, named after the .dat (V0.8, second round). A block may weight or
# bound a parameter -- ``Loss = chi2 + 2 * anfw1_c ** 2`` -- which is what a
# parameter prior is; the DE, the batched GPU objective, the MCMC log-prob and
# verify all pass the candidate's Scene, so one block behaves the same on every
# rail. Built-in names always win a collision (a component called ``delta``
# does not shadow the ``delta_x`` array).
# --------------------------------------------------------------------------- #

MODEL_SCALARS: tuple[tuple[str, str, str], ...] = (
    ("source_x", "candidate source x [arcsec]", "本候选的源 x [arcsec]"),
    ("source_y", "candidate source y [arcsec]", "本候选的源 y [arcsec]"),
    ("hubble", "candidate Hubble parameter h", "本候选的哈勃参数 h"),
)


def _ident(name) -> str:
    """A component name as a Python identifier prefix."""
    s = re.sub(r"\W+", "_", str(name))
    if not s or s[0].isdigit() or keyword.iskeyword(s):
        s = "c_" + s
    return s


def model_var_names(cfg) -> tuple:
    """``(components, extends)`` -- for each component of *cfg*, in the order
    :meth:`OptProblem._scene_from_overrides` emits them, ``(z_name,
    (param_names...))`` with ``None`` for a glafic placeholder slot (``_unused``).
    Split the way :class:`Scene` splits them so ``Scene.components[i]`` pairs
    with ``components[i]``. A duplicated component name gets ``_2``, ``_3``."""
    from ..format import schema
    comps: list = []
    exts: list = []
    seen: dict[str, int] = {}
    for comp in getattr(cfg, "components", ()):
        spec = schema.model(comp.type)
        base = _ident(comp.name)
        n = seen.get(base, 0) + 1
        seen[base] = n
        if n > 1:
            base = f"{base}_{n}"
        names: list = []
        for j in range(len(comp.params)):
            pn = (spec.params[j].name if (spec and j < len(spec.params))
                  else f"p{j + 1}")
            names.append(None if pn.startswith("_") else f"{base}_{pn}")
        entry = (f"{base}_z", tuple(names))
        (exts if schema.is_extend_model(comp.type) else comps).append(entry)
    return (tuple(comps), tuple(exts))


def model_name_set(names) -> frozenset:
    """Every variable name :func:`model_vars` can produce for *names*."""
    if not names:
        return frozenset()
    out = {n for n, _e, _z in MODEL_SCALARS}
    for group in names:
        for zn, pn in group:
            out.add(zn)
            out.update(n for n in pn if n is not None)
    return frozenset(out)


def model_vars(names, scene) -> dict:
    """The candidate's model parameters ``{name: float}`` for a Scene, or an
    empty dict when *scene* does not line up with *names* (a value under the
    wrong label would be worse than none)."""
    if not names or scene is None:
        return {}
    comps, exts = names
    sc_comps = getattr(scene, "components", None)
    sc_exts = getattr(scene, "extends", None) or ()
    if sc_comps is None or len(comps) != len(sc_comps) or len(exts) != len(sc_exts):
        return {}
    out = {"source_x": float(scene.source_x), "source_y": float(scene.source_y),
           "hubble": float(scene.hubble)}
    for group, sc_list in ((comps, sc_comps), (exts, sc_exts)):
        for (zn, pn), sc in zip(group, sc_list):
            out[zn] = float(sc.z)
            for name, v in zip(pn, sc.params):
                if name is not None:
                    out[name] = float(v)
    return out


def model_var_docs(cfg) -> list[dict]:
    """``[{"name", "doc_en", "doc_zh"}]`` for the header / completion list."""
    from ..format import schema
    out = [{"name": n, "doc_en": e, "doc_zh": z} for n, e, z in MODEL_SCALARS]
    comps, exts = model_var_names(cfg)
    entries = list(comps) + list(exts)
    comp_list = list(getattr(cfg, "components", ()))
    ordered = ([c for c in comp_list if not schema.is_extend_model(c.type)]
               + [c for c in comp_list if schema.is_extend_model(c.type)])
    for (zn, pn), comp in zip(entries, ordered):
        spec = schema.model(comp.type)
        out.append({"name": zn, "doc_en": f"{comp.name} ({comp.type}) redshift",
                    "doc_zh": f"{comp.name}（{comp.type}）红移"})
        for j, name in enumerate(pn):
            if name is None:
                continue
            desc = (spec.params[j].desc if (spec and j < len(spec.params))
                    else f"parameter {j + 1}")
            out.append({"name": name,
                        "doc_en": f"{comp.name} ({comp.type}) {desc}",
                        "doc_zh": f"{comp.name}（{comp.type}）{desc}"})
    return out


def config_model(cfg) -> dict:
    """The model variables of *cfg* evaluated at the search box's midpoint
    (the values a dry run sees); empty when the config cannot build a problem."""
    try:
        from ..format.validate import is_extend_mode
        from .problem import OptProblem
        problem = OptProblem(cfg, extend_mode=is_extend_mode(cfg))
        return model_vars(model_var_names(cfg), problem.baseline_scene())
    except Exception:  # noqa: BLE001 -- a broken config reports elsewhere
        return {}


def variables(mode: str = "point") -> tuple[Variable, ...]:
    return EXTEND_VARIABLES if mode == "extend" else POINT_VARIABLES


def variable_names(mode: str = "point", n_img: int = 4,
                   model: Optional[Sequence[dict]] = None) -> list[dict]:
    """``[{"name", "doc_en", "doc_zh"}]`` with the per-image patterns expanded
    for *n_img*; *model* (from :func:`model_var_docs`) appends the file's
    model-parameter variables."""
    out: list[dict] = []
    for v in variables(mode):
        if v.group == "per_image":
            for k in range(1, max(int(n_img), 1) + 1):
                out.append({"name": v.name.format(k=k),
                            "doc_en": v.doc_en.replace("image k", f"image {k}"),
                            "doc_zh": v.doc_zh.replace("第 k 像", f"第 {k} 像")})
        else:
            out.append({"name": v.name, "doc_en": v.doc_en, "doc_zh": v.doc_zh})
    taken = {d["name"] for d in out}
    for d in (model or ()):
        if d["name"] not in taken:              # built-ins win a collision
            out.append(dict(d))
    return out


def header_text(mode: str = "point", n_img: int = 4, lang: str = "en",
                model: Optional[Sequence[dict]] = None) -> str:
    """The locked header shown above the editor: every building block, as
    Python comments (never written into the .dat). *model* lists the file's
    model-parameter variables (:func:`model_var_docs`)."""
    zh = lang == "zh"
    n_img = max(int(n_img), 1)
    title = ("GLADE 损失函数 — 内置变量（只读）" if zh
             else "GLADE cost function — built-in variables (read-only)")
    lines = [f"# ==== {title} · {mode} ====",
             ("# 语法 = Python；把结果赋给 Loss（浮点数，越小越好）。所有名字都是本地变量。"
              if zh else
              "# Syntax = Python; assign the result to Loss (float, lower is better). "
              "Every name is a local variable.")]
    groups = (("scalar", "标量" if zh else "Scalars"),
              ("array", f"逐像数组（下标 0..{n_img - 1}，未匹配像为 NaN）" if zh
               else f"Per-image arrays (index 0..{n_img - 1}; NaN for an unmatched image)"),
              ("per_image", f"逐像标量，k = 1..{n_img}（本文件）" if zh
               else f"Per-image scalars, k = 1..{n_img} (this file)"),
              ("module", "模块 / 哨兵" if zh else "Modules / sentinels"))
    vs = variables(mode)
    for group, label in groups:
        items = [v for v in vs if v.group == group]
        if not items:
            continue
        lines.append(f"# -- {label}")
        for v in items:
            name = v.name
            if group == "per_image":
                name = v.name.format(k="{k}")
            lines.append(f"#   {name:<22s} {v.doc(lang)}")
        if group == "per_image":
            ex = ", ".join(v.name.format(k=1) for v in items[:4])
            lines.append(("#   例如 k = 1： " if zh else "#   e.g. k = 1: ") + ex + ", ...")
    if model:
        taken = {v.name for v in vs}
        lines.append("# -- " + ("本候选的模型参数（本文件；用来写参数先验，如 Loss = chi2 + 2 * anfw1_c ** 2）"
                                if zh else
                                "Model parameters of the candidate (this file; e.g. a prior: "
                                "Loss = chi2 + 2 * anfw1_c ** 2)"))
        for d in model:
            if d["name"] in taken:
                continue
            lines.append(f"#   {d['name']:<22s} {d.get('doc_zh' if zh else 'doc_en', '')}")
    lines.append("# " + "=" * 76)
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# built-in presets
# --------------------------------------------------------------------------- #

LEGACY_POINT_SOURCE = (
    "# GLADE <= V0.7 formula (bit-identical to the native path)\n"
    "Loss = LOSS_COEF_A * chi2_pos + LOSS_COEF_B * chi2_mag + penalty + mag_trend\n")
SIMPLE_POINT_SOURCE = "Loss = 1 * chi2_mag + 1 * chi2_pos\n"
HINGE_POINT_SOURCE = (
    "# per-image hinge: every mas beyond the 1-sigma position tolerance costs 10\n"
    "loss_penalty = 0.0\n"
    "for i in range(n_img):\n"
    "    if matched[i] and delta_pos[i] > obs_pos_sigma[i]:\n"
    "        loss_penalty += 10 * (delta_pos[i] - obs_pos_sigma[i])\n"
    "Loss = 1 * chi2_mag + 1 * chi2_pos + loss_penalty\n")
LEGACY_EXTEND_SOURCE = (
    "# GLADE <= V0.7 extend formula (weighted glafic c2calc components)\n"
    "Loss = (W_POS * pos + W_FLUX * flux + W_TD * td + W_EXT * pixel\n"
    "        + W_PRIOR * (prior_pt + prior_ext + prior_lens) + penalty)\n")
SIMPLE_EXTEND_SOURCE = (
    "# plain glafic c2calc: every component with unit weight\n"
    "Loss = pos + flux + td + pixel + prior_pt + prior_ext + prior_lens + penalty\n")

BUILTIN_PRESETS: tuple[dict, ...] = (
    {"name": "legacy", "mode": "point", "code": LEGACY_POINT_SOURCE, "builtin": True,
     "description_en": "GLADE <= V0.7 loss: A*chi2_pos + B*chi2_mag + over-tolerance penalty + mag_trend",
     "description_zh": "GLADE <= V0.7 损失：A*chi2_pos + B*chi2_mag + 超容差罚项 + mag_trend"},
    {"name": "simple", "mode": "point", "code": SIMPLE_POINT_SOURCE, "builtin": True,
     "description_en": "chi2_pos + chi2_mag, nothing else",
     "description_zh": "chi2_pos + chi2_mag，不加罚项"},
    {"name": "hinge", "mode": "point", "code": HINGE_POINT_SOURCE, "builtin": True,
     "description_en": "chi2_pos + chi2_mag + 10 per mas beyond each image's 1-sigma tolerance",
     "description_zh": "chi2_pos + chi2_mag + 每像超出 1σ 容差的部分每 mas 罚 10"},
    {"name": "legacy_ext", "mode": "extend", "code": LEGACY_EXTEND_SOURCE, "builtin": True,
     "description_en": "GLADE <= V0.7 extend loss: W_* weighted glafic c2calc components",
     "description_zh": "GLADE <= V0.7 扩展源损失：W_* 加权的 glafic c2calc 分量"},
    {"name": "simple_ext", "mode": "extend", "code": SIMPLE_EXTEND_SOURCE, "builtin": True,
     "description_en": "plain glafic c2calc (all components, unit weights)",
     "description_zh": "纯 glafic c2calc（全部分量，权重 1）"},
)
DEFAULT_ACTIVE = {"point": "legacy", "extend": "legacy_ext"}


def _norm(src: str) -> str:
    """Whitespace/comment/target-name-insensitive identity of a block body
    (an AST dump with ``Loss_n`` renamed to ``Loss``)."""
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError:
        return src
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and re.match(r"^Loss_[123]$", node.id):
            node.id = "Loss"
    return ast.dump(tree, annotate_fields=False)


_LEGACY_NORMS = {"point": _norm(LEGACY_POINT_SOURCE), "extend": _norm(LEGACY_EXTEND_SOURCE)}


def is_legacy_source(source: str, mode: str = "point") -> bool:
    """True when *source* IS the historical formula, so the native numpy path
    (no per-candidate Python) can be used — bit-identical by construction."""
    try:
        return _norm(source) == _LEGACY_NORMS[mode]
    except KeyError:
        return False


# --------------------------------------------------------------------------- #
# compile / evaluate
# --------------------------------------------------------------------------- #

class LossEvalError(Exception):
    """A block failed to compile or raised while evaluating."""

    def __init__(self, message: str, line: Optional[int] = None):
        super().__init__(message)
        self.line = line


def referenced_names(source: str) -> frozenset:
    tree = ast.parse(source, mode="exec")
    return frozenset(n.id for n in ast.walk(tree)
                     if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))


class LossFunction:
    """A compiled ``Loss`` block. Call with the variable namespace."""

    __slots__ = ("name", "source", "code", "needed", "wants_per_image", "_warned")

    def __init__(self, block: CodeBlock):
        self.name = block.name
        self.source = block.source
        try:
            self.code = compile(block.source, f"<{block.name}>", "exec")
            self.needed = referenced_names(block.source)
        except SyntaxError as exc:
            raise LossEvalError(f"invalid Python in {block.name} block: {exc.msg}",
                                exc.lineno) from None
        self.wants_per_image = any(n.startswith(_PER_IMAGE_PREFIXES) for n in self.needed)
        self._warned = False

    def __call__(self, env: dict) -> float:
        ns = dict(env)
        ns["__builtins__"] = SAFE_BUILTINS
        exec(self.code, ns)  # noqa: S102 — the user's own cost function
        if self.name not in ns:
            raise LossEvalError(f"{self.name} block did not assign {self.name}")
        val = ns[self.name]
        try:
            f = float(val)
        except (TypeError, ValueError):
            raise LossEvalError(
                f"{self.name} must be a number, got {type(val).__name__}") from None
        return f

    def safe_call(self, env: dict) -> float:
        """Evaluate; any exception or a non-finite result rejects the candidate
        (returns INVALID_LOSS) after one printed warning."""
        try:
            f = self(env)
        except Exception as exc:  # noqa: BLE001
            if not self._warned:
                self._warned = True
                print(f"  [warn] {self.name} block raised "
                      f"{type(exc).__name__}: {exc} — such candidates are "
                      f"rejected (loss = 1e15)", flush=True)
            return INVALID_LOSS
        if not math.isfinite(f):
            return INVALID_LOSS
        return f


_CACHE: dict[tuple[str, str], LossFunction] = {}


def compile_block(block: CodeBlock) -> LossFunction:
    key = (block.name, block.source)
    fn = _CACHE.get(key)
    if fn is None:
        fn = LossFunction(block)
        if len(_CACHE) > 64:
            _CACHE.clear()
        _CACHE[key] = fn
    return fn


def _eval_error(exc: BaseException, name: str) -> LossEvalError:
    """Turn an exception raised inside a block into a LossEvalError with the
    block-relative line number."""
    line = None
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == f"<{name}>":
            line = tb.tb_lineno
        tb = tb.tb_next
    if isinstance(exc, LossEvalError):
        return LossEvalError(str(exc), exc.line if exc.line is not None else line)
    if isinstance(exc, NameError):
        return LossEvalError(f"{exc} — not a built-in variable (see the header)", line)
    return LossEvalError(f"{type(exc).__name__}: {exc}", line)


# --------------------------------------------------------------------------- #
# variable namespaces
# --------------------------------------------------------------------------- #

def point_env(cfg, delta_pos_mas, pred_mag, obs_mag, obs_mag_err,
              obs_pos_sigma_mas, pred_pos=None, obs=None, obs_idx=None,
              per_image: bool = True, model: Optional[dict] = None) -> dict:
    """The point-source namespace. Row ``i`` of the matched arrays is observed
    image ``obs_idx[i]`` (ascending); ``obs`` (an ObsData) supplies the full
    observed table so unmatched images still have their observed values.
    The scalar sums are computed exactly like the native ``ml_loss`` so the
    ``legacy`` preset is bit-identical to it."""
    delta = np.asarray(delta_pos_mas, dtype=float)
    sigma = np.asarray(obs_pos_sigma_mas, dtype=float)
    pred_raw = np.asarray(pred_mag, dtype=float)
    obs_raw = np.asarray(obs_mag, dtype=float)
    err = np.asarray(obs_mag_err, dtype=float)
    n_pred = int(delta.shape[0])

    chi2_pos_terms = (delta / sigma) ** 2
    chi2_pos = float(np.sum(chi2_pos_terms))
    # mag_type 'ratio': the data are flux ratios, compared with N * mu (one
    # free normalisation per candidate) -- the same arithmetic as ml_loss
    mag_type = getattr(cfg, "mag_type", "abs")
    mag_norm = 1.0
    pred_cmp = pred_raw
    if mag_type == "ratio":
        from .loss import flux_norm
        mag_norm = flux_norm(pred_raw, obs_raw, err)
        pred_cmp = pred_raw * mag_norm
    if cfg.abs_mag:
        pred = np.abs(pred_cmp)
        obs_m = np.abs(obs_raw)
    else:
        pred, obs_m = pred_cmp, obs_raw
    chi2_mag_terms = ((pred - obs_m) / err) ** 2
    chi2_mag = float(np.sum(chi2_mag_terms))
    over = delta > sigma
    penalty = float(np.sum(cfg.penalty_pl * delta[over])) if np.any(over) else 0.0
    excess = np.abs(pred_cmp) - np.abs(obs_raw)
    trend_raw = float(np.sum(np.maximum(0.0, excess)))
    trend = cfg.mag_trend_coef * trend_raw if cfg.mag_trend_coef > 0.0 else 0.0

    if obs_idx is None:
        idx = np.arange(n_pred)
    else:
        idx = np.asarray(obs_idx, dtype=int)
    if obs is not None:
        n_img = int(obs.n)
        o_pos = np.asarray(obs.positions, dtype=float)
        o_sig = np.asarray(obs.pos_sigma_mas, dtype=float)
        o_mag = np.asarray(obs.magnifications, dtype=float)
        o_err = np.asarray(obs.mag_errors, dtype=float)
    else:
        n_img = n_pred
        o_pos = np.full((n_img, 2), np.nan)
        o_sig, o_mag, o_err = sigma, obs_raw, err

    def scatter(vals, fill=np.nan):
        out = np.full(n_img, fill, dtype=float)
        out[idx] = vals
        return out

    matched = np.zeros(n_img, dtype=bool)
    matched[idx] = True
    if pred_pos is not None and obs is not None:
        pp = np.asarray(pred_pos, dtype=float).reshape(-1, 2)
        dxy = (pp - o_pos[idx]) * 1000.0
        pred_x, pred_y = scatter(pp[:, 0]), scatter(pp[:, 1])
        d_x, d_y = scatter(dxy[:, 0]), scatter(dxy[:, 1])
    else:
        pred_x = pred_y = d_x = d_y = np.full(n_img, np.nan)

    env: dict[str, Any] = {
        "chi2_pos": chi2_pos, "chi2_mag": chi2_mag, "penalty": penalty,
        "mag_trend": trend, "mag_trend_raw": trend_raw,
        "LOSS_COEF_A": float(cfg.coef_a), "LOSS_COEF_B": float(cfg.coef_b),
        "LOSS_PENALTY_PL": float(cfg.penalty_pl),
        "mag_trend_coef": float(cfg.mag_trend_coef), "abs_mag": bool(cfg.abs_mag),
        "mag_type": mag_type, "mag_norm": float(mag_norm),
        "n_img": n_img, "n_pred": n_pred, "n_missing": n_img - n_pred,
        "missing_img_penalty": float(cfg.missing_img_penalty),
        "obs_pos_x": o_pos[:, 0].copy(), "obs_pos_y": o_pos[:, 1].copy(),
        "obs_pos_sigma": o_sig.copy(), "obs_mag": o_mag.copy(), "obs_mag_err": o_err.copy(),
        "pred_pos_x": pred_x, "pred_pos_y": pred_y, "pred_mag": scatter(pred_raw),
        "delta_pos": scatter(delta), "delta_x": d_x, "delta_y": d_y,
        "chi2_pos_img": scatter(chi2_pos_terms, 0.0),
        "chi2_mag_img": scatter(chi2_mag_terms, 0.0),
        "matched": matched,
        "np": np, "math": math, "INVALID": INVALID_LOSS,
    }
    if per_image:
        for k in range(n_img):
            s = str(k + 1)
            env[f"obs_img{s}_pos_x"] = float(env["obs_pos_x"][k])
            env[f"obs_img{s}_pos_y"] = float(env["obs_pos_y"][k])
            env[f"obs_img{s}_pos_sigma"] = float(env["obs_pos_sigma"][k])
            env[f"obs_img{s}_mag"] = float(env["obs_mag"][k])
            env[f"obs_img{s}_mag_err"] = float(env["obs_mag_err"][k])
            env[f"pred_img{s}_pos_x"] = float(pred_x[k])
            env[f"pred_img{s}_pos_y"] = float(pred_y[k])
            env[f"pred_img{s}_mag"] = float(env["pred_mag"][k])
            env[f"delta_img{s}"] = float(env["delta_pos"][k])
            env[f"delta_img{s}_x"] = float(d_x[k])
            env[f"delta_img{s}_y"] = float(d_y[k])
            env[f"chi2_pos_img{s}"] = float(env["chi2_pos_img"][k])
            env[f"chi2_mag_img{s}"] = float(env["chi2_mag_img"][k])
    if model:
        for k, v in model.items():
            env.setdefault(k, v)            # built-ins win a collision
    return env


def extend_env(cfg, comp: Sequence[float], n_missing: int = 0,
               model: Optional[dict] = None) -> dict:
    """The extended-source namespace over glafic's c2calc_each 8-tuple (plus
    the candidate's model parameters when *model* is given)."""
    pos, flux, td, prior_pt, pixel, prior_ext, prior_lens, penalty = (
        float(v) for v in comp)
    env = {
        "pos": pos, "flux": flux, "td": td, "prior_pt": prior_pt, "pixel": pixel,
        "prior_ext": prior_ext, "prior_lens": prior_lens, "penalty": penalty,
        "W_POS": float(cfg.w_pos), "W_FLUX": float(cfg.w_flux), "W_TD": float(cfg.w_td),
        "W_EXT": float(cfg.w_ext), "W_PRIOR": float(cfg.w_prior),
        "n_missing": int(n_missing),
        "missing_img_penalty": float(cfg.missing_img_penalty),
        "np": np, "math": math, "INVALID": INVALID_LOSS,
    }
    if model:
        for k, v in model.items():
            env.setdefault(k, v)
    return env


# --------------------------------------------------------------------------- #
# dry run (validation)
# --------------------------------------------------------------------------- #

class _DryPointCfg:
    coef_a = 4.0
    coef_b = 1.0
    penalty_pl = 10000.0
    missing_img_penalty = 0.0
    abs_mag = True
    mag_type = "abs"
    mag_trend_coef = 0.0


class _DryExtendCfg:
    w_pos = w_flux = w_td = w_ext = w_prior = 1.0
    missing_img_penalty = 0.0


class _DryObs:
    def __init__(self, n: int):
        rng = np.random.default_rng(8)
        self.n = n
        self.positions = rng.uniform(-1.0, 1.0, size=(n, 2))
        self.pos_sigma_mas = np.full(n, 5.0)
        self.magnifications = rng.uniform(2.0, 20.0, size=n) * np.where(
            np.arange(n) % 2, -1.0, 1.0)
        self.mag_errors = np.full(n, 1.0)


def dry_run(block: CodeBlock, mode: str = "point", n_img: int = 4,
            model: Optional[dict] = None) -> float:
    """Compile and evaluate *block* on synthetic data; raises
    :class:`LossEvalError` (with a block-relative line) on any problem.
    *model* supplies the file's model-parameter variables
    (:func:`config_model`) so a block that references ``anfw1_c`` validates."""
    fn = compile_block(block)
    n_img = max(int(n_img), 1)
    if mode == "extend":
        env = extend_env(_DryExtendCfg(), [1.5, 0.7, 0.0, 0.2, 120.0, 0.1, 0.3, 0.0],
                         model=model)
    else:
        obs = _DryObs(n_img)
        rng = np.random.default_rng(9)
        delta = rng.uniform(0.5, 8.0, size=n_img)
        pred_pos = obs.positions + rng.normal(0.0, 0.003, size=(n_img, 2))
        pred_mag = obs.magnifications * rng.uniform(0.8, 1.2, size=n_img)
        env = point_env(_DryPointCfg(), delta, pred_mag, obs.magnifications,
                        obs.mag_errors, obs.pos_sigma_mas, pred_pos=pred_pos,
                        obs=obs, obs_idx=np.arange(n_img), model=model)
    try:
        val = fn(env)
    except Exception as exc:  # noqa: BLE001
        raise _eval_error(exc, block.name) from None
    if not math.isfinite(val):
        raise LossEvalError(f"{block.name} evaluated to {val!r} on test data; "
                            f"it must be a finite number (use INVALID to reject)")
    return val


# --------------------------------------------------------------------------- #
# block text helpers (WebUI + exporters)
# --------------------------------------------------------------------------- #

def rename_target(source: str, new_name: str) -> str:
    """Rewrite every top-level assignment to ``Loss`` / ``Loss_n`` in *source*
    so it assigns *new_name* instead (preset bodies are stored with ``Loss``)."""
    if new_name not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {new_name!r}")
    tree = ast.parse(source, mode="exec")
    edits: list[tuple[int, int, int]] = []     # (line0, col, end_col)
    pat = re.compile(r"^Loss(_[123])?$")
    for node in tree.body:
        targets: list = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        for t in targets:
            if isinstance(t, ast.Name) and pat.match(t.id) and t.id != new_name:
                edits.append((t.lineno - 1, t.col_offset, t.end_col_offset))
    if not edits:
        return source
    lines = source.splitlines(keepends=True)
    for line0, col, end in sorted(edits, reverse=True):
        ln = lines[line0]
        lines[line0] = ln[:col] + new_name + ln[end:]
    return "".join(lines)


def fenced_text(source: str, target: str = "Loss") -> str:
    """The ``######`` block text for *source*, assigning *target*."""
    from ..format.parser import render_fenced_block
    body = rename_target(source, target)
    return render_fenced_block(CodeBlock(source=body, name=target))


# --------------------------------------------------------------------------- #
# preset registry (InputFiles/.cost_functions.json)
# --------------------------------------------------------------------------- #

def default_registry() -> dict:
    return {"format": REGISTRY_FORMAT,
            "active": dict(DEFAULT_ACTIVE),
            "presets": [dict(p) for p in BUILTIN_PRESETS]}


def _clean_registry(data: Any) -> dict:
    reg = default_registry()
    if not isinstance(data, dict):
        return reg
    presets = []
    seen = set()
    for p in data.get("presets", []) or []:
        if not isinstance(p, dict):
            continue
        name = str(p.get("name", "")).strip()
        mode = str(p.get("mode", "point"))
        code = p.get("code", "")
        if not NAME_RE.match(name) or mode not in MODES or not isinstance(code, str):
            continue
        if name in seen:
            continue
        seen.add(name)
        entry = {"name": name, "mode": mode, "code": code,
                 "builtin": bool(p.get("builtin", False)),
                 "description_en": str(p.get("description_en", "") or ""),
                 "description_zh": str(p.get("description_zh", "") or "")}
        presets.append(entry)
    reg["presets"] = presets
    active = data.get("active", {})
    if isinstance(active, dict):
        for mode in MODES:
            v = active.get(mode)
            reg["active"][mode] = v if isinstance(v, str) and v else None
    return reg


def load_registry(path: Optional[str]) -> dict:
    """Read the registry (a missing file = the built-in defaults, unwritten)."""
    if not path or not os.path.isfile(path):
        return default_registry()
    with open(path, "r", encoding="utf-8") as fh:
        try:
            data = json.load(fh)
        except ValueError as exc:
            raise ValueError(f"{path}: invalid JSON ({exc})") from None
    return _clean_registry(data)


def save_registry(path: str, reg: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    body = json.dumps(_clean_registry(reg), indent=2, ensure_ascii=False)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body + "\n")


def find_preset(reg: dict, name: str) -> Optional[dict]:
    for p in reg.get("presets", []):
        if p["name"] == name:
            return p
    return None


def active_preset(reg: dict, mode: str) -> Optional[dict]:
    name = (reg.get("active") or {}).get(mode)
    if not name:
        return None
    p = find_preset(reg, name)
    if p is not None and p["mode"] == mode:
        return p
    return None


def registry_search(search_dirs: Sequence[str]) -> Optional[str]:
    """First existing registry file among *search_dirs* (or None)."""
    for d in search_dirs:
        cand = os.path.join(d, REGISTRY_FILENAME)
        if os.path.isfile(cand):
            return cand
    return None


def resolve_active_loss(search_dirs: Sequence[str], mode: str
                        ) -> tuple[Optional[CodeBlock], Optional[str], Optional[str]]:
    """The active preset for *mode* as a CodeBlock — or ``None`` when the
    active preset IS the historical formula (native path). Returns
    ``(block, preset_name, registry_path)``; a corrupt registry raises."""
    path = registry_search(search_dirs)
    reg = load_registry(path)
    p = active_preset(reg, mode)
    if p is None:
        return None, None, path
    if is_legacy_source(p["code"], mode):
        return None, p["name"], path
    return CodeBlock(source=p["code"], name="Loss",
                     origin=f"preset:{p['name']}"), p["name"], path


def restore_builtins(reg: dict) -> dict:
    """Re-seed every built-in preset (overwriting same-name entries)."""
    others = [p for p in reg.get("presets", [])
              if p["name"] not in {b["name"] for b in BUILTIN_PRESETS}]
    reg["presets"] = [dict(b) for b in BUILTIN_PRESETS] + others
    for mode in MODES:
        if active_preset(reg, mode) is None:
            reg["active"][mode] = DEFAULT_ACTIVE[mode]
    return reg


# --------------------------------------------------------------------------- #
# Python API — what ``glade.set_loss()`` and friends are built on
# --------------------------------------------------------------------------- #
# The WebUI edits the block as text; a script edits it as Python. Both end at
# the same place: a CodeBlock under cfg.algorithm['Loss'] (or 'Loss_1..3'),
# validated by exactly the same rules the .dat parser applies to a ###### block.

#: a fence line, as ``core.format.parser`` sees it
_FENCE_LINE = re.compile(r"^\s*#{6,}\s*$")
_TARGET_RE = re.compile(r"^Loss(_[123])?$")


def _strip_fences(source: str) -> str:
    """Drop the ``######`` lines around a block, so a block copied out of a
    ``.dat`` can be pasted straight into :func:`make_block`."""
    lines = source.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) >= 2 and _FENCE_LINE.match(lines[0]) and _FENCE_LINE.match(lines[-1]):
        lines = lines[1:-1]
    return "\n".join(lines)


def _source_block(source: str, target: str, origin: str) -> CodeBlock:
    """Validate *source* the way the parser validates a fenced block."""
    import textwrap

    from ..format.diagnostics import GladeSyntaxError
    from ..format.parser import block_target

    src = textwrap.dedent(_strip_fences(source)).strip("\n")
    if not src.strip():
        raise LossEvalError(f"empty {target} block")
    src += "\n"
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as exc:
        raise LossEvalError(f"invalid Python in {target} block: {exc.msg}",
                            exc.lineno) from None
    # sugar: a bare expression means "<target> = <expression>"
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
        src = f"{target} = {src.strip()}\n"
    try:
        found = block_target(src, 1, None)
    except GladeSyntaxError as exc:
        raise LossEvalError(exc.message, exc.lineno) from None
    if found != target:
        src = rename_target(src, target)
    return CodeBlock(source=src, name=target, origin=origin)


def block_from_function(fn, target: str = "Loss",
                        origin: str = "python") -> CodeBlock:
    """Turn a plain Python function into a ``Loss`` block.

    Its parameters name built-in variables (see :func:`variable_names`), and a
    parameter that has a default is left alone — the default is a constant
    local to the block::

        def my_loss(chi2_pos, chi2_mag, w=4.0):
            return w * chi2_pos + chi2_mag

    becomes the block

    .. code-block:: python

        def my_loss(chi2_pos, chi2_mag, w=4.0):
            return w * chi2_pos + chi2_mag

        Loss = my_loss(chi2_pos, chi2_mag)

    The function's own source is kept verbatim (comments included), so what
    lands in the ``.dat`` reads exactly like what you wrote. The function is
    never called by GLADE — only its source travels, which is what makes the
    loss survive pickling into the worker processes.
    """
    import inspect
    import textwrap

    name = getattr(fn, "__name__", None) or repr(fn)
    if name == "<lambda>":         # its "source" is whatever line it sits on
        raise LossEvalError(
            "a lambda is not a plain 'def' function; write the loss as a def, "
            "or pass its source text to set_loss() instead")
    try:
        raw = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError, IndentationError) as exc:
        raise LossEvalError(
            f"cannot read the source of {name} ({exc}); define the loss in a "
            f"file, or pass its source text to set_loss() instead") from None
    try:
        tree = ast.parse(raw, mode="exec")
    except SyntaxError as exc:
        raise LossEvalError(f"cannot parse the source of {name}: {exc.msg}",
                            exc.lineno) from None
    node = tree.body[0] if len(tree.body) == 1 else None
    if not isinstance(node, ast.FunctionDef):
        raise LossEvalError(
            f"{name} is not a plain 'def' function (a lambda, a class or a "
            f"builtin has no usable source); pass the source text instead")
    a = node.args
    if a.posonlyargs or a.vararg or a.kwarg:
        raise LossEvalError(
            f"{name} must take plain named parameters only — no *args, "
            f"**kwargs or positional-only parameters")
    # parameters without a default are filled from the built-in variables;
    # parameters with one keep it and act as constants
    fixed = [p.arg for p in a.args[:len(a.args) - len(a.defaults)]]
    fixed += [f"{p.arg}={p.arg}" for p, d in zip(a.kwonlyargs, a.kw_defaults)
              if d is None]
    inner = node.name
    body = "".join(raw.splitlines(keepends=True)[node.lineno - 1:])  # drop decorators
    if _TARGET_RE.match(inner):          # 'def Loss(...)' would shadow the result
        inner = "_" + inner.lower()
        body = re.sub(r"^def\s+" + re.escape(node.name) + r"\b",
                      "def " + inner, body, count=1)
    head = f"{target} = {inner}("
    call = textwrap.fill(", ".join(fixed), width=79, initial_indent=head,
                         subsequent_indent=" " * len(head),
                         break_long_words=False, break_on_hyphens=False)
    src = f"{body.rstrip()}\n\n{call})\n"
    return _source_block(src, target, origin)


def make_block(loss, target: str = "Loss", origin: str = "python") -> CodeBlock:
    """A validated :class:`~core.format.values.CodeBlock` for *loss*, which is

    * source text — the body of a ``######`` block (the fences may be there or
      not), or just an expression such as ``"1 * chi2_mag + 1 * chi2_pos"``;
    * a plain Python function (see :func:`block_from_function`);
    * an existing :class:`~core.format.values.CodeBlock`.

    Raises :class:`LossEvalError` (``.line`` is the block-relative line) for
    anything the ``.dat`` parser would reject too: a syntax error, no ``Loss``
    assignment, more than one, ``import``, dunder names.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    if isinstance(loss, CodeBlock):
        return _source_block(loss.source, target, origin)
    if isinstance(loss, str):
        return _source_block(loss, target, origin)
    if callable(loss):
        return block_from_function(loss, target=target, origin=origin)
    raise TypeError("a loss must be source text, a function or a CodeBlock, "
                    f"got {type(loss).__name__}")


def check_loss(loss, mode: str = "point", n_img: int = 4,
               target: str = "Loss", model: Optional[dict] = None,
               cfg=None) -> float:
    """Compile *loss* and evaluate it once on synthetic data; returns that
    value and raises :class:`LossEvalError` on any problem. Pass *cfg* (a
    loaded config) to check against its mode, image count and model-parameter
    names, or *model* (``{name: value}``) for the names alone."""
    if cfg is not None:
        mode, n_img = config_mode(cfg), config_n_img(cfg)
        if model is None:
            model = config_model(cfg)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return dry_run(make_block(loss, target=target), mode, n_img, model=model)


# ---- config-level helpers -------------------------------------------------- #

def config_mode(cfg) -> str:
    """``'extend'`` for a config with an extended-source (FITS) fit, else
    ``'point'`` — the two variable catalogues."""
    from ..format.validate import is_extend_mode
    return "extend" if is_extend_mode(cfg) else "point"


def config_n_img(cfg) -> int:
    """Observed image count of *cfg* (4 when it does not say)."""
    pos = getattr(cfg, "obs", {}).get("obs_positions_mas_list")
    if isinstance(pos, (list, tuple)) and pos:
        return len(pos)
    return 4


def config_search_dirs(cfg) -> list[str]:
    """Where the preset registry is looked up for *cfg*: next to the files it
    was parsed from, and ``./InputFiles``."""
    from ..format.api import workspace_dirs
    paths = [p for p in dict.fromkeys(getattr(cfg, "provenance", {}).values())
             if isinstance(p, str) and os.path.isfile(p)]
    dirs = workspace_dirs(paths)
    for d in (os.path.join(os.getcwd(), "InputFiles"), os.getcwd()):
        if os.path.isdir(d) and d not in dirs:
            dirs.append(d)
    return dirs


def set_config_loss(cfg, loss=None, *, preset: Optional[str] = None,
                    target: str = "Loss", mode: Optional[str] = None,
                    validate: bool = True, origin: Optional[str] = None,
                    search_dirs: Optional[Sequence[str]] = None) -> CodeBlock:
    """Give *cfg* an explicit cost function; returns the block that was set.

    Exactly one of *loss* (source text / a function / a CodeBlock) and
    *preset* (a name from the registry or the shipped presets) must be given.
    *target* selects the run loss (``Loss``) or a fine_tuning round
    (``Loss_1`` / ``Loss_2`` / ``Loss_3``). The block wins over the ``.dat``'s
    own block and over the legacy ``LOSS_COEF_*`` / ``W_*`` keys, exactly as a
    block written into the file would.
    """
    if (loss is None) == (preset is None):
        raise ValueError("pass exactly one of a loss (source text, a function "
                         "or a CodeBlock) and preset=<name>")
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    if mode is None:
        mode = config_mode(cfg)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if preset is not None:
        dirs = list(search_dirs) if search_dirs is not None else config_search_dirs(cfg)
        reg = load_registry(registry_search(dirs))
        p = find_preset(reg, preset)
        if p is None or p["mode"] != mode:
            avail = ", ".join(q["name"] for q in reg["presets"] if q["mode"] == mode)
            what = (f"preset {preset!r} is for mode {p['mode']!r}"
                    if p is not None else f"unknown cost-function preset {preset!r}")
            raise ValueError(f"{what}; available for mode {mode!r}: {avail}")
        block = make_block(p["code"], target=target,
                           origin=origin or f"preset:{preset}")
    else:
        block = make_block(loss, target=target, origin=origin or "python")
    if validate:
        dry_run(block, mode, config_n_img(cfg), model=config_model(cfg))
    cfg.algorithm[target] = block
    if target in cfg.applied_defaults:          # no longer a default, it is ours
        cfg.applied_defaults.remove(target)
    cfg.provenance[target] = "<python>"
    if target == "Loss":
        cfg.loss_origin = block.origin
    return block


def get_config_loss(cfg, target: str = "Loss") -> Optional[str]:
    """The source of *cfg*'s cost function, or ``None`` when it runs the
    historical formula."""
    blk = cfg.algorithm.get(target)
    return blk.source if isinstance(blk, CodeBlock) else None


def clear_config_loss(cfg, target: str = "Loss") -> bool:
    """Drop the block again (back to the historical formula, native path).
    Returns whether there was one."""
    had = isinstance(cfg.algorithm.pop(target, None), CodeBlock)
    if target in cfg.applied_defaults:
        cfg.applied_defaults.remove(target)
    cfg.provenance.pop(target, None)
    if target == "Loss":
        from ..format import schema
        legacy = (schema.WEIGHT_KEYS if config_mode(cfg) == "extend"
                  else schema.LEGACY_LOSS_KEYS)
        explicit = [k for k in legacy
                    if k in cfg.algorithm and k not in cfg.applied_defaults]
        cfg.loss_origin = "legacy-keys" if explicit else "legacy"
    return had


def list_presets(search_dirs: Optional[Sequence[str]] = None,
                 mode: Optional[str] = None) -> list[dict]:
    """The presets a run would see: the workspace registry when there is one,
    otherwise the shipped built-ins. Each entry adds ``active``."""
    if search_dirs is None:
        cwd = os.getcwd()
        search_dirs = [os.path.join(cwd, "InputFiles"), cwd]
    reg = load_registry(registry_search(list(search_dirs)))
    act = reg.get("active") or {}
    return [{"name": p["name"], "mode": p["mode"], "code": p["code"],
             "builtin": p["builtin"], "active": act.get(p["mode"]) == p["name"],
             "description_en": p["description_en"],
             "description_zh": p["description_zh"]}
            for p in reg["presets"] if not mode or p["mode"] == mode]


def insert_block(text: str, loss, target: str = "Loss") -> str:
    """*text* (the contents of a ``.dat``) with *loss* written into it as a
    ``######`` block — replacing the existing block for *target* when there is
    one, appending it otherwise. This is what the WebUI's Save button does."""
    from ..format.parser import block_target, extract_fenced_blocks

    block = make_block(loss, target=target)
    new = fenced_text(block.source, target)
    lines = text.splitlines(keepends=True)
    _consumed, blocks = extract_fenced_blocks(text)
    for body, open_ln, close_ln in blocks:
        try:
            if block_target(body, open_ln + 1) != target:
                continue
        except Exception:                       # noqa: BLE001 — leave it alone
            continue
        return "".join(lines[:open_ln - 1]) + new + "".join(lines[close_ln:])
    if not text.strip():
        return new
    return text + ("" if text.endswith("\n") else "\n") + "\n" + new

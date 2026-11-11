"""Convenience entry points tying parse + merge + defaults + validate together."""
from __future__ import annotations

import os
from typing import Optional, Sequence

from . import schema
from .config import GladeConfig, apply_defaults, merge
from .diagnostics import ERROR, WARNING, Issue
from .parser import parse_file, parse_text
from .values import CodeBlock, ParsedFile


def workspace_dirs(paths: Sequence[str]) -> list[str]:
    """Where per-workspace side files are looked up (UnitSetting profiles, the
    cost-function preset registry): next to each selected .dat, one level up
    (a run subfolder's InputFiles root), and ./InputFiles."""
    dirs: list[str] = []
    for p in paths:
        d = os.path.dirname(os.path.abspath(p))
        for cand in (d, os.path.dirname(d)):
            if cand and cand not in dirs:
                dirs.append(cand)
    default = os.path.join(os.getcwd(), "InputFiles")
    if os.path.isdir(default) and default not in dirs:
        dirs.append(default)
    return dirs


def _resolve_units(parsed: Sequence[ParsedFile],
                   paths: Sequence[str]) -> tuple[Optional[dict], list[Issue]]:
    """Read the (pre-merge) ``UnitSetting`` key and load its profile."""
    from .units import resolve_profile

    name = None
    for pf in parsed:
        v = pf.scalar("UnitSetting")
        if isinstance(v, str) and v:
            name = v
            break
    if name is None:
        return None, []
    return resolve_profile(name, workspace_dirs(paths))


def _resolve_loss(cfg: GladeConfig, paths: Sequence[str],
                  issues: list[Issue]) -> None:
    """V0.8 cost-function precedence (see core/optimize/costfn.py):
    a ``Loss`` block in the files > explicit legacy keys (historical formula,
    deprecation warning) > the registry's active preset (injected as the
    ``Loss`` key and recorded in ``applied_defaults``) > the built-in legacy
    formula (native path, nothing injected)."""
    from .validate import is_extend_mode

    mode = "extend" if is_extend_mode(cfg) else "point"
    legacy_keys = schema.WEIGHT_KEYS if mode == "extend" else schema.LEGACY_LOSS_KEYS
    explicit = [k for k in legacy_keys
                if k in cfg.algorithm and k not in cfg.applied_defaults]
    blk = cfg.algorithm.get("Loss")
    if blk is not None:
        cfg.loss_origin = blk.origin if isinstance(blk, CodeBlock) else "file"
        if explicit:
            issues.append(Issue(
                WARNING, "loss_legacy_ignored",
                f"{', '.join(explicit)}: with a ###### Loss block these legacy "
                f"keys only act as variables inside the block (the block "
                f"defines the loss)", source_file=cfg.provenance.get(explicit[0])))
        return
    if explicit:
        cfg.loss_origin = "legacy-keys"
        issues.append(Issue(
            WARNING, "legacy_loss_keys",
            f"{', '.join(explicit)} are legacy keys since V0.8: the loss is "
            f"the historical formula with these coefficients. Define a "
            f"###### Loss block (WebUI: Settings > Cost Function) to make "
            f"the cost function explicit", source_file=cfg.provenance.get(explicit[0])))
        return
    from ..optimize import costfn
    try:
        block, name, _reg = costfn.resolve_active_loss(workspace_dirs(paths), mode)
    except ValueError as exc:
        issues.append(Issue(ERROR, "costfn_registry_bad", str(exc)))
        return
    if block is None:
        cfg.loss_origin = (f"legacy formula (active preset '{name}' of {_reg})"
                           if (name and _reg) else "legacy")
        return
    cfg.algorithm["Loss"] = block
    cfg.loss_origin = block.origin
    cfg.applied_defaults.append("Loss")


def _parse_any(path: str) -> tuple[ParsedFile, list[Issue]]:
    """:func:`parse_file`, with a native glafic input file translated first.

    A glafic ``.input`` (recognised by its content, not its name) is turned
    into ``.dat`` text in memory by :func:`core.translate.glafic_to_glade` --
    together with the observation / prior files it loads, read from its own
    directory -- so every entry point that takes ``.dat`` files takes glafic
    files too. What the translation could not carry over comes back as
    warnings.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return parse_file(path), []           # raises the usual error
    from ..translate import combined_text, glafic_to_glade, looks_like_glafic_input
    if not looks_like_glafic_input(text):
        return parse_file(path), []
    name = os.path.basename(path)
    try:
        docs = glafic_to_glade(text, base_dir=os.path.dirname(os.path.abspath(path)),
                               source=name)
    except ValueError as exc:
        from .diagnostics import GladeSyntaxError
        raise GladeSyntaxError(f"glafic input file: {exc}",
                               source_file=name) from None
    with_files = f" (with {', '.join(docs['files'])})" if docs["files"] else ""
    notes = [Issue(
        WARNING, "glafic_input",
        f"a glafic input file{with_files}, translated to glade on the fly: its "
        f"free parameters get search boxes (glafic `range` priors where given, "
        f"default windows otherwise) and the loss is glafic's chi2. `python -m "
        f"core.translate.cli to-glade {name}` writes the translation out for "
        f"editing", source_file=name)]
    notes += [Issue(WARNING, "glafic_input_note", note, source_file=name)
              for note in docs["notes"]]
    return parse_text(combined_text(docs), path=name), notes


def load_config(
    paths: Sequence[str],
    backend: Optional[str] = None,
    with_defaults: bool = True,
) -> tuple[GladeConfig, list[Issue]]:
    """Parse, merge, default and validate a selection of ``.dat`` files.

    Returns ``(config, issues)``. Syntax errors are converted to error issues so
    a UI can surface every problem at once rather than aborting on the first.

    A native glafic input file may stand in for a ``.dat``: it is translated
    in memory (see :func:`_parse_any`), with a ``glafic_input`` warning.

    A ``UnitSetting = '<profile>'`` key selects a unit profile
    (``<profile>.units.json`` next to the .dat / under InputFiles/); authored
    values are converted to the engine convention during the merge.
    """
    from .diagnostics import GladeSyntaxError
    from .validate import validate

    parsed: list[ParsedFile] = []
    issues: list[Issue] = []
    for path in paths:
        try:
            pf, notes = _parse_any(path)
            parsed.append(pf)
            issues.extend(notes)
        except GladeSyntaxError as exc:
            issues.append(exc.as_issue())
    units, unit_issues = _resolve_units(parsed, paths)
    issues.extend(unit_issues)
    cfg, merge_issues = merge(parsed, units=units)
    issues.extend(merge_issues)
    if with_defaults:
        apply_defaults(cfg)
    _resolve_loss(cfg, paths, issues)
    issues.extend(validate(cfg, backend=backend))
    return cfg, issues


def lint_text(
    text: str,
    path: str = "<text>",
    backend: Optional[str] = None,
    with_defaults: bool = False,
) -> tuple[Optional[GladeConfig], list[Issue]]:
    """Parse + validate a single in-memory document (for the editor)."""
    from .diagnostics import GladeSyntaxError
    from .validate import validate

    try:
        pf = parse_text(text, path=path)
    except GladeSyntaxError as exc:
        return None, [exc.as_issue()]
    real = [path] if path and os.path.isfile(path) else []
    units, issues = _resolve_units([pf], real)
    cfg, merge_issues = merge([pf], units=units)
    issues.extend(merge_issues)
    if with_defaults:
        apply_defaults(cfg)
    _resolve_loss(cfg, real, issues)
    issues.extend(validate(cfg, backend=backend))
    return cfg, issues


def has_errors(issues: Sequence[Issue]) -> bool:
    return any(i.is_error for i in issues)

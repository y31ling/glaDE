"""Turn a finished run's best-fit snapshot into a pinned calcimage .dat.

A GLADE run writes ``glafic_verify.input`` — the best-fit model with every
parameter FIXED — but no observation data (it is a findimg-only glafic file).
This tool pairs that fixed model with the observation / loss / grid block of
the run's ORIGINAL .dat and emits a complete, re-runnable GLADE calcimage
input.  Run it with ``auto_check`` on to re-score the SAME best-fit model
through the micro-image audit (true cluster Sigma|mu| and physical loss),
without re-optimizing.

    python tools/verify_to_calcimage.py --run runs/iptf-sie-pm-1234 \
        --orig InputFiles/SN_2Sersic_SIE/SIE-pm.dat \
        --auto-check on --out experiments/iptf_autocheck/inputs/sie-pm_on.dat

Main-galaxy dark haloes (nfw/anfw with mass > 1e11 h^-1 Msun) are marked with
the ``l`` role suffix so the audit never treats them as compact perturbers;
sers/sie galaxies are lens-role by schema default, and point/king/small-nfw
substructures keep the schema's substructure default so the audit checks them.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.format import schema  # noqa: E402

GALAXY_HALO_MASS = 1.0e11    # nfw/anfw above this = main lens, force 'l'

# observation / loss / grid keys copied verbatim from the original .dat
_COPY_KEYS = (
    "xmin", "ymin", "xmax", "ymax", "pix_ext", "pix_poi", "maxlev",
    "source_z", "lens_z",
    "obs_positions_mas_list", "obs_magnifications_list",
    "obs_mag_errors_list", "obs_pos_sigma_mas_list",
    "center_offset_x", "center_offset_y", "obs_x_flip", "mag_type",
    "LOSS_COEF_A", "LOSS_COEF_B", "LOSS_PENALTY_PL", "missing_img_penalty",
    "gpu_precision", "abs_mag",
    "center_image_ignore", "ignore_center_mag", "ignore_global_mag",
)


def parse_verify_input(path: str) -> dict:
    model = {"components": [], "point": None,
             "omega": 0.3, "lambda": 0.7, "weos": -1.0, "hubble": 0.7}
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            key = parts[0]
            if key in ("omega", "lambda", "weos", "hubble"):
                model[key] = float(parts[1])
            elif key == "lens":
                model["components"].append(
                    (parts[1], float(parts[2]),
                     [float(v) for v in parts[3:]]))
            elif key == "point":
                model["point"] = [float(v) for v in parts[1:4]]
    if model["point"] is None:
        raise ValueError(f"no point source in {path}")
    return model


def copy_block(orig_path: str) -> dict:
    """Grab the wanted scalar / list lines from the original .dat verbatim.
    V0.8: ``######`` fenced Loss blocks are carried under ``"__blocks__"``."""
    text = open(orig_path, encoding="utf-8").read()
    out: dict = {}
    try:
        from core.format.parser import extract_fenced_blocks
        _lines, blocks = extract_fenced_blocks(text)
        out["__blocks__"] = [b for b, _s, _e in blocks]
    except Exception:  # noqa: BLE001 — a malformed fence: copy nothing
        out["__blocks__"] = []
    # combined "xmin, ymin = a, b" style
    for m in re.finditer(r"^\s*([a-z]+),\s*([a-z]+)\s*=\s*([^\n#]+)$",
                         text, re.MULTILINE):
        a, b, rhs = m.group(1), m.group(2), m.group(3)
        vals = [v.strip() for v in rhs.split(",")]
        if a in _COPY_KEYS and b in _COPY_KEYS and len(vals) == 2:
            out[a], out[b] = vals[0], vals[1]
    for key in _COPY_KEYS:
        if key in out:
            continue
        m = re.search(rf"^\s*{re.escape(key)}\s*=\s*([^\n#]+?)\s*(?:#.*)?$",
                      text, re.MULTILINE)
        if m:
            out[key] = m.group(1).strip()
    return out


def original_roles(orig_path: str) -> list[str]:
    """Ordered per-component role letters ('l'/'s'/'') from the original .dat's
    model lines, so an explicit author classification (e.g. a galaxy halo
    marked ``3l``) is preserved rather than re-guessed."""
    text = open(orig_path, encoding="utf-8").read()
    roles = []
    for m in re.finditer(r"^\s*'[^']+'\s*:\s*\(\s*(\d+)([lsLS]?)\s*,",
                         text, re.MULTILINE):
        roles.append(m.group(2).lower())
    return roles


def role_suffix(idx: int, gtype: str, params: list,
                orig_role: str = "") -> str:
    if orig_role in ("l", "s"):
        return f"{idx}{orig_role}"           # honour the original .dat's choice
    spec = schema.model(gtype)
    cat = spec.category if spec else "substructure"
    if gtype in ("nfw", "anfw", "tnfw", "gnfw") and params and \
            params[0] > GALAXY_HALO_MASS:
        return f"{idx}l"                     # galaxy-scale halo -> lens role
    if cat == "lens":
        return str(idx)                      # sers/sie default lens
    return f"{idx}s"                         # point/king/... -> substructure


def build(run_dir: str, orig_path: str, auto_check: bool, out_path: str,
          prefix: str) -> str:
    model = parse_verify_input(os.path.join(run_dir, "glafic_verify.input"))
    blk = copy_block(orig_path)
    roles = original_roles(orig_path)
    zs, sx, sy = model["point"]
    lens_z = blk.get("lens_z", str(model["components"][0][1]))

    lines = [
        f"# Auto-generated pinned calcimage input for {os.path.basename(run_dir)}",
        f"# best-fit model from {run_dir}/glafic_verify.input (FIXED),",
        f"# observation/loss/grid from {orig_path}.  auto_check = {auto_check}.",
        "",
        f"omega = {model['omega']}",
        f"lambda_cosmo = {model['lambda']}",
        f"weos = {model['weos']}",
        f"hubble = {model['hubble']}",
        f"xmin, ymin = {blk.get('xmin','-0.5')}, {blk.get('ymin','-0.5')}",
        f"xmax, ymax = {blk.get('xmax','0.5')}, {blk.get('ymax','0.5')}",
        f"pix_ext = {blk.get('pix_ext','0.01')}",
        f"pix_poi = {blk.get('pix_poi','0.2')}",
        f"maxlev = {blk.get('maxlev','5')}",
        f"source_z = {blk.get('source_z', zs)}",
        f"lens_z = {lens_z}",
        f"source_x = {sx:.10e}",
        f"source_y = {sy:.10e}",
        "",
        "# --- observation data (verbatim from the original .dat) ---",
        f"obs_positions_mas_list = {blk['obs_positions_mas_list']}",
        f"obs_magnifications_list = {blk['obs_magnifications_list']}",
        f"obs_mag_errors_list = {blk['obs_mag_errors_list']}",
        f"obs_pos_sigma_mas_list = {blk['obs_pos_sigma_mas_list']}",
        f"center_offset_x = {blk.get('center_offset_x','0')}",
        f"center_offset_y = {blk.get('center_offset_y','0')}",
        f"obs_x_flip = {blk.get('obs_x_flip','False')}",
    ]
    if "mag_type" in blk:            # flux ratios stay flux ratios
        lines.append(f"mag_type = {blk['mag_type']}")
    lines += [
        "",
        "# --- best-fit model, every parameter pinned ---",
    ]
    for i, (gtype, z, params) in enumerate(model["components"], start=1):
        spec = schema.model(gtype)
        npar = len(spec.params) if spec else len(params)
        fixed = params[:npar]
        orig_role = roles[i - 1] if i - 1 < len(roles) else ""
        suffix = role_suffix(i, gtype, fixed, orig_role)
        nums = ", ".join(f"{v:.10e}" for v in fixed)
        lines.append(f"'comp{i}': ({suffix}, '{gtype}', lens_z, {nums})")
    lines.append("")

    for key in ("LOSS_COEF_A", "LOSS_COEF_B", "LOSS_PENALTY_PL",
                "missing_img_penalty", "gpu_precision", "abs_mag",
                "center_image_ignore", "ignore_center_mag",
                "ignore_global_mag"):
        if key in blk:
            lines.append(f"{key} = {blk[key]}")
    for body in blk.get("__blocks__", []):
        lines += ["######", body.rstrip("\n"), "######"]
    lines += [
        "Draw_Graph = 0",
        "COMPARE_GRAPH = 0",
        "glafic_verified = True",
        "MCMC_ENABLED = False",
        f"OUTPUT_PREFIX = '{prefix}'",
        "",
        f"auto_check = {auto_check}",
        "",
    ]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--orig", required=True, help="original .dat (obs source)")
    ap.add_argument("--auto-check", choices=("on", "off"), default="on")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default=None)
    args = ap.parse_args()
    auto = args.auto_check == "on"
    prefix = args.prefix or (
        os.path.basename(os.path.normpath(args.run)) + f"_ac{args.auto_check}")
    out = build(args.run, args.orig, auto, args.out, prefix)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

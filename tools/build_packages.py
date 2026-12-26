"""Build local Lite, native and WebUI wheels from the same checked-out tree.

Run with the interpreter for which glafic.so was compiled, after bootstrap.
The native wheel is for that host/ABI and its installed CFITSIO, FFTW and GSL.
No private research files, credentials, runs or user templates are packaged.
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def build(folder, out):
    subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-index",
                    "--no-build-isolation", "--wheel-dir", str(out), "."],
                   cwd=folder, check=True)


def copy_files(dest, base, patterns):
    for pattern in patterns:
        for p in base.glob(pattern):
            if p.is_file():
                target = dest / p.relative_to(base)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="dist", type=Path)
    parser.add_argument("--lite", action="store_true", help="only build the core wheel")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    build(ROOT, out)
    if args.lite:
        return
    version = next(ast.literal_eval(line.split("=", 1)[1].strip())
                   for line in (ROOT / "pyproject.toml").read_text().splitlines()
                   if line.startswith("version ="))
    with tempfile.TemporaryDirectory(prefix="glade_wheels_") as tmp:
        native = Path(tmp) / "native"
        web = Path(tmp) / "web"
        for dest in (native, web):
            dest.mkdir()
        lib = ROOT / "glafic2" / "python"
        copy_files(native, lib, ["glafic/__init__.py", "glafic/glafic.so"])
        shutil.copy2(ROOT / "glafic2" / "glafic", native / "glafic" / "glafic")
        shutil.copy2(ROOT / "glafic2" / "LICENSE", native / "LICENSE")
        subprocess.run([sys.executable, "-c", "import glafic; assert glafic.point_solve"],
                       cwd=native, check=True)
        (native / "setup.py").write_text(f"""
from setuptools import setup, Distribution
class HostBinary(Distribution):
    def has_ext_modules(self):
        return True
setup(name='glade-lensing-native', version={version!r}, packages=['glafic'],
      package_data={{'glafic':['glafic.so','glafic']}}, distclass=HostBinary)
""")
        build(native, out)
        copy_files(web, ROOT, ["webui/*.py", "webui/static/**/*", "clave/*.py",
                               "clave/templates/*.html", "LICENSE"])
        if not (web / "webui/static/index.html").is_file():
            parser.error("missing workbench static files")
        copy_files(web / "webui/static/icons", ROOT / "source/icon",
                   ["Explorer.png", "Template.png"])
        (web / "setup.py").write_text(f"""
from pathlib import Path
from setuptools import setup
assets = [str(p.relative_to("webui")) for p in Path("webui/static").rglob("*") if p.is_file()]
setup(name='glade-lensing-web', version={version!r}, packages=['webui', 'clave'],
      package_data={{'webui':assets, 'clave':['templates/*.html']}},
      install_requires=['flask','glade-lensing=={version}'],
      entry_points={{'console_scripts':['glade-web=webui.app:main','glade-run=webui.runjob:main']}})
""")
        build(web, out)


if __name__ == "__main__":
    main()

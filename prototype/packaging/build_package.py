"""Build the shareable TrueCost package.

    .venv/bin/python packaging/build_package.py

Output in dist/:
  truecost-<version>-py3-none-any.whl      pip-installable on Windows, macOS and Linux (Python 3.9-3.13)
  TrueCost-<version>/                       the wheel plus install/start scripts and INSTALL.md
  TrueCost-<version>.zip                    the same folder, zipped, to send to someone

Only an allowlist of artifacts is bundled. Never bundled: runs.sqlite (task text from real chats), the loop ledger,
local corrections (fitted on those runs), backups. The build fails if any of them shows up in the wheel.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

VERSION = "0.1.0"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ART = os.path.join(ROOT, "artifacts")
DIST = os.path.join(ROOT, "dist")
DATA = {  # campaign data, needed only for "Retrain now" in the Training loop tab
    "audited_visible_runs.csv": "../evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv",
    "tasks.json": "../evidence3/TrueCost_LargeScale_12000_Reviewed_v2/frozen/tasks.json",
    "requests.csv": "../analysis_prefix_v3/requests.csv",
}
ART_FILES = ["calibration.json", "model_card.json", "models.joblib", "family_clf.joblib", "family_clf.json", "library.json",
             "tokenizer.json", "teams.json", "schedule_pool.json", "schedule_results.json", "routing_results.json"]
FORBIDDEN = ("runs.sqlite", "loop_ledger", "local_correction", "backup", ".pyc")

PYPROJECT = f"""[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "truecost"
version = "{VERSION}"
description = "TrueCost: forecast an LLM agent run's tokens and a calibrated budget before the first request (DS 440 prototype)"
readme = "README.md"
requires-python = ">=3.9,<3.14"
# scikit-learn is pinned: the bundled models were trained and pickled with 1.6.1 (and NumPy 2).
dependencies = ["scikit-learn==1.6.1", "numpy>=2.0,<3", "pandas>=2.0", "joblib>=1.2", "flask>=2.2", "tokenizers>=0.15"]

[project.scripts]
truecost = "truecost.cli:main"

[tool.setuptools]
packages = ["truecost"]
include-package-data = true

[tool.setuptools.package-data]
truecost = ["static/index.html", "seed/artifacts/*", "seed/artifacts/versions/*/*", "seed/data/*"]
"""


def stage(tmp):
    pkg = os.path.join(tmp, "truecost"); os.makedirs(os.path.join(pkg, "static"))
    for f in glob.glob(os.path.join(ROOT, "truecost", "*.py")):
        shutil.copy2(f, pkg)
    shutil.copy2(os.path.join(ROOT, "truecost", "static", "index.html"), os.path.join(pkg, "static"))
    seed = os.path.join(pkg, "seed", "artifacts"); os.makedirs(seed)
    for f in ART_FILES:
        shutil.copy2(os.path.join(ART, f), seed)
    active = json.load(open(os.path.join(ART, "current.json")))["version"]
    if active != "base":
        shutil.copytree(os.path.join(ART, "versions", active), os.path.join(seed, "versions", active))
    json.dump(dict(version=active), open(os.path.join(seed, "current.json"), "w"))
    d = os.path.join(pkg, "seed", "data"); os.makedirs(d)
    for name, src in DATA.items():
        shutil.copy2(os.path.normpath(os.path.join(ROOT, src)), os.path.join(d, name))
    open(os.path.join(tmp, "pyproject.toml"), "w").write(PYPROJECT)
    shutil.copy2(os.path.join(HERE, "PACKAGE_README.md"), os.path.join(tmp, "README.md"))
    return active


def main():
    os.makedirs(DIST, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="truecost-build-") as tmp:
        active = stage(tmp)
        for old in glob.glob(os.path.join(DIST, "truecost-*.whl")):
            os.remove(old)
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-q", "-w", DIST, tmp], check=True)
    whl = glob.glob(os.path.join(DIST, f"truecost-{VERSION}-*.whl"))[0]
    names = zipfile.ZipFile(whl).namelist()
    bad = [n for n in names if any(x in n for x in FORBIDDEN)]
    if bad:
        os.remove(whl); raise SystemExit(f"Refusing to ship private or stale files: {bad}")
    out = os.path.join(DIST, f"TrueCost-{VERSION}")
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    shutil.copy2(whl, out)
    for f in ("INSTALL.md", "install.sh", "start.sh", "install_windows.bat", "start_windows.bat", "start_mac.command"):
        src = os.path.join(HERE, f)
        if f.endswith(".bat"):  # cmd.exe needs CRLF line endings
            open(os.path.join(out, f), "wb").write(open(src, "rb").read().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        else:
            shutil.copy2(src, out)
    for f in ("install.sh", "start.sh", "start_mac.command"):
        os.chmod(os.path.join(out, f), 0o755)
    z = out + ".zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(os.listdir(out)):
            info = zipfile.ZipInfo(f"TrueCost-{VERSION}/{f}", date_time=time.localtime()[:6])
            info.external_attr = (0o755 if f.endswith((".sh", ".command")) else 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, open(os.path.join(out, f), "rb").read())
    print(f"active model {active}; wheel {os.path.basename(whl)} ({os.path.getsize(whl) / 1e6:.1f} MB, {len(names)} files)")
    print(f"share folder {out}\nzip {z} ({os.path.getsize(z) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

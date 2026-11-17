"""`truecost` command for an installed copy (pip install truecost-*.whl).

First start copies the bundled model files (truecost/seed/artifacts) into a per-user data folder, then serves the app on
127.0.0.1. Later starts reuse that folder, so saved runs, retrained versions and settings survive. Runs are logged to
<data folder>/artifacts/runs.sqlite with their task text, so keep that file private.
"""
import argparse
import json
import os
import shutil
import sys
import threading
import urllib.request
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = os.path.join(HERE, "seed", "artifacts")


def default_data_dir():
    if os.name == "nt":
        return os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "TrueCost")
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/TrueCost")
    return os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "truecost")


def ensure_artifacts(data_dir, log=print):
    """Copy the bundled artifacts once. Never overwrites an existing folder (it holds the user's runs)."""
    art = os.path.join(data_dir, "artifacts")
    if os.path.exists(os.path.join(art, "library.json")):
        return art
    if not os.path.isdir(SEED):
        raise SystemExit("This copy of TrueCost has no bundled model files (truecost/seed/artifacts). "
                         "Install the packaged wheel, or pass --artifacts pointing at a trained artifacts folder.")
    os.makedirs(data_dir, exist_ok=True)
    shutil.copytree(SEED, art)
    log(f"First start: copied the model files to {art}")
    return art


def ollama_ok(url):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=3) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(prog="truecost", description="TrueCost: token budgets before the first request.")
    ap.add_argument("--data-dir", default=os.environ.get("TRUECOST_HOME") or default_data_dir(),
                    help="where models, saved runs and settings live (default: %(default)s)")
    ap.add_argument("--artifacts", help="use this artifacts folder directly instead of the data folder")
    ap.add_argument("--ollama", default=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8766)))
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    ap.add_argument("--where", action="store_true", help="print the data folder and exit")
    a = ap.parse_args(argv)
    if a.where:
        print(a.artifacts or os.path.join(a.data_dir, "artifacts")); return 0
    art = a.artifacts or ensure_artifacts(a.data_dir)
    models = ollama_ok(a.ollama)
    if models is None:
        print(f"WARNING: Ollama is not reachable at {a.ollama}. Live runs will fail; Replay mode still works.")
    else:
        want = [m for m in ("qwen2.5-coder:7b", "qwen2.5-coder:14b") if m not in models]
        print(f"Ollama reachable at {a.ollama}" + (f"; not pulled yet: {', '.join(want)} (ollama pull <name>)" if want else ""))
    from .app import create_app  # imported late so --help and --where stay fast
    app = create_app(art, a.ollama)
    url = f"http://127.0.0.1:{a.port}"
    print(f"TrueCost running at {url}  (data: {art})  Press Ctrl+C to stop.")
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=a.port, threaded=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

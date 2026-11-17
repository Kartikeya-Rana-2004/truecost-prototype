"""Retrain the forecaster from the campaign data and check it against the shipped model.

    python reproduce.py            (from the prototype folder, with the project's environment active)

It trains into a temporary folder with the same recipe as the shipped model (`truecost.train`) and compares the
held-out metrics in the new model card with `artifacts/versions/<active>/model_card.json`. It also reports whether the
saved model files are byte-identical, which they are with the pinned library versions on the machine that built
them; other platforms may differ in the last bits while giving the same metrics. Exit code 0 = reproduced.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = dict(
    runs=os.path.join(HERE, "..", "evidence", "TrueCost_12000_Continuation_220", "exports", "20261020T021459Z", "audited_visible_runs.csv"),
    tasks=os.path.join(HERE, "..", "evidence3", "TrueCost_LargeScale_12000_Reviewed_v2", "frozen", "tasks.json"),
    requests=os.path.join(HERE, "..", "analysis_prefix_v3", "requests.csv"),
)


def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def main():
    for k, p in DATA.items():
        if not os.path.exists(p):
            sys.exit(f"Missing campaign data file ({k}): {os.path.normpath(p)}")
    active = json.load(open(os.path.join(HERE, "artifacts", "current.json")))["version"]
    ref_path = os.path.join(HERE, "artifacts", "versions", active, "model_card.json") if active != "base" else \
        os.path.join(HERE, "artifacts", "model_card.json")
    ref = json.load(open(ref_path))
    with tempfile.TemporaryDirectory(prefix="truecost-reproduce-") as out:
        print(f"Training into {out} (about 1-3 minutes)...")
        with open(os.path.join(out, "train_log.json"), "w") as log:
            subprocess.run([sys.executable, "-m", "truecost.train", "--runs", DATA["runs"], "--tasks", DATA["tasks"],
                            "--requests", DATA["requests"], "--out", out], cwd=HERE, stdout=log, check=True)
        new = json.load(open(os.path.join(out, "model_card.json")))
    rp, np_ = ref["pre_heldout_calibration"], new["pre_heldout_calibration"]
    rb, nb = rp["budget_max_trainfactor"], np_["budget_max_trainfactor"]
    checks = [
        ("data files (SHA-256)", new["data_sha256"] == ref["data_sha256"],
         "same" if new["data_sha256"] == ref["data_sha256"] else "different", "data"),
        ("held-out MAE", close(np_["point"]["mae"], rp["point"]["mae"], 1.0), np_["point"]["mae"], rp["point"]["mae"]),
        ("run coverage", close(nb["run_cov"], rb["run_cov"], 0.005), nb["run_cov"], rb["run_cov"]),
        ("group coverage", close(nb["group_cov"], rb["group_cov"], 0.005), nb["group_cov"], rb["group_cov"]),
        ("mean budget", close(nb["mean_budget"], rb["mean_budget"], 15), nb["mean_budget"], rb["mean_budget"]),
        ("cap-risk AUC", close(new["precap_heldout_calibration"]["auc"], ref["precap_heldout_calibration"]["auc"], 0.005),
         new["precap_heldout_calibration"]["auc"], ref["precap_heldout_calibration"]["auc"]),
    ]
    ok = True
    print(f"\nShipped model: {active}")
    for name, passed, got, want in checks:
        ok &= passed
        print(f"  {'PASS' if passed else 'FAIL'}  {name}: {got} (shipped {want})")
    same = new.get("models_sha256") == ref.get("models_sha256")
    print(f"  info  model files byte-identical: {'yes' if same else 'no (expected across platforms)'}")
    print("\nREPRODUCED" if ok else "\nNOT REPRODUCED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

"""End-to-end smoke test on synthetic data: prepare -> train -> tune -> evaluate."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(args, cwd):
    result = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_full_pipeline_on_synthetic_data(tmp_path):
    shutil_copy_scripts(tmp_path)
    run(["make_synthetic.py", "--out", "data/raw", "--scenes", "4"], tmp_path)
    run(["prepare_data.py", "--raw", "data/raw", "--out", "data/tiles"], tmp_path)
    run(["train.py", "--tiles", "data/tiles", "--out", "runs/seed_1", "--epochs", "1",
         "--batch-size", "2", "--seed", "1", "--arch", "scratch", "--num-classes", "1", "--workers", "0"], tmp_path)
    run(["tune.py", "--run", "runs/seed_1", "--tiles", "data/tiles",
         "--out", "configs/thresholds.json", "--batch-size", "2"], tmp_path)
    run(["evaluate.py", "--run", "runs/seed_1", "--tiles", "data/tiles",
         "--thresholds", "configs/thresholds.json", "--out", "results/seed_1", "--batch-size", "2"], tmp_path)
    final = (tmp_path / "results" / "seed_1" / "final_results.csv").read_text()
    assert "U-Net@highest_iou" in final and "Constant@train_mean" in final
    thr = json.loads((tmp_path / "configs" / "thresholds.json").read_text())
    assert set(thr) >= {"U-Net", "ExG", "VARI"}


def shutil_copy_scripts(dest):
    import shutil
    for name in ("make_synthetic.py", "prepare_data.py", "train.py", "tune.py", "evaluate.py"):
        shutil.copy(ROOT / name, dest / name)
    shutil.copytree(ROOT / "greencover", dest / "greencover", dirs_exist_ok=True)

"""Dependency-light checks for CLoX path overrides and dry-run evaluation."""
import importlib.util
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def test_dataset_paths(monkeypatch):
    monkeypatch.setenv("CLOX_CANDID_ROOT", "/tmp/clox-data")
    monkeypatch.setenv("CLOX_SPLITS_DIR", "/tmp/clox-splits")
    monkeypatch.setenv("CLOX_CANDID_ANNOTATIONS", "/tmp/clox-labels")
    spec = importlib.util.spec_from_file_location("clox_data_config", ROOT / "Foundation_X/Foundation_X+/config/config_datasets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = mod.DATASETS_CONFIG
    assert cfg["cls_candidptx_root"] == "/tmp/clox-data/png"
    assert cfg["cls_candidptx_trainList"] == "/tmp/clox-splits/CANDIDPTX_cls_train.txt"
    assert cfg["loc_candidptx_testList"] == "/tmp/clox-labels/CANDID_PTX_test_1.json"
    assert cfg["seg_candidptx_testList"] == "/tmp/clox-labels/masks/test.txt"

def test_evaluation_dry_run(monkeypatch):
    env=os.environ.copy()
    env.update(CLOX_BASE=str(ROOT),CLOX_COCO_PATH="/test/vindr",CLOX_BACKBONE="/test/ark.pth",CLOX_EVAL_TASK="loc_joint")
    env.pop("RUN",None)
    cp=subprocess.run(["bash",str(ROOT / "scripts/evaluate_checkpoint_portable.sh")],env=env,capture_output=True,text=True)
    assert cp.returncode==0,cp.stderr
    assert "DRY RUN ONLY" in cp.stdout
    assert "--cyclictask candidptxLOC" in cp.stdout
    assert "ckpt_E30_TH10.pth" in cp.stdout

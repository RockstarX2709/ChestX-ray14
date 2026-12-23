"""Shared pytest fixtures for temporary end-to-end pipeline verification."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import validate_dataset  # noqa: E402
from src.data.preprocessing import COL_IMAGE, COL_LABELS, COL_PATIENT, LABELS, NO_FINDING  # noqa: E402
from src.data.splitting import create_and_save_splits  # noqa: E402
from src.training.trainer import Trainer  # noqa: E402
from src.utils.seed import load_config  # noqa: E402


@pytest.fixture(scope="session")
def mini_pipeline_env(tmp_path_factory):
    """Create a temporary patient-disjoint fixture directory for unit/integration tests."""
    root = tmp_path_factory.mktemp("chest_xray_test")
    raw_dir = root / "raw"
    img_dir = raw_dir / "images_001" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    rows = []
    for pid in range(1, 61):
        for fu in range(2):
            img_name = f"{pid:08d}_{fu:03d}.png"
            img = rng.integers(20, 220, size=(64, 64), dtype=np.uint8)
            cv2.imwrite(str(img_dir / img_name), img)
            finding = LABELS[pid % len(LABELS)] if pid % 3 != 0 else NO_FINDING
            rows.append({
                COL_IMAGE: img_name,
                COL_LABELS: finding,
                "Follow-up #": fu,
                COL_PATIENT: pid,
                "Patient Age": 45,
                "Patient Gender": "M" if pid % 2 == 0 else "F",
                "View Position": "PA",
            })

    meta_csv = raw_dir / "Data_Entry_2017_v2020.csv"
    pd.DataFrame(rows).to_csv(meta_csv, index=False)

    filtered_csv = root / "processed" / "filtered_metadata.csv"
    report_json = root / "processed" / "dataset_validation.json"
    validate_dataset(meta_csv, raw_dir, filtered_csv, report_json)

    splits_dir = root / "splits"
    create_and_save_splits(filtered_csv, splits_dir, seed=42)

    cfg = copy.deepcopy(load_config(ROOT / "configs" / "config.yaml"))
    cfg["project"]["device"] = "cpu"
    cfg["dataset"]["raw_dir"] = str(raw_dir)
    cfg["dataset"]["splits_dir"] = str(splits_dir)
    cfg["dataset"]["image_size"] = 64
    cfg["training"]["num_workers"] = 0
    cfg["training"]["batch_size"] = 8
    cfg["evaluation"]["checkpoints_dir"] = str(root / "artifacts" / "checkpoints")
    cfg["evaluation"]["plots_dir"] = str(root / "artifacts" / "plots")
    cfg["evaluation"]["metrics_dir"] = str(root / "artifacts" / "metrics")

    cfg_path = root / "test_config.yaml"
    import yaml
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    return {"root": root, "raw": raw_dir, "csv": meta_csv, "splits": splits_dir, "config": cfg, "config_path": cfg_path}


@pytest.fixture(scope="session")
def trained_run(mini_pipeline_env):
    """Train Custom CNN for 2 epochs in a temporary directory for pipeline & API tests."""
    trainer = Trainer(
        "custom_cnn",
        mini_pipeline_env["config"],
        overrides={"epochs": 2, "batch_size": 8, "image_size": 64, "num_workers": 0},
    )
    summary = trainer.fit()
    run_dir = Path(mini_pipeline_env["config"]["evaluation"]["checkpoints_dir"]) / "custom_cnn"
    return {"dir": run_dir, "summary": summary, "env": mini_pipeline_env}

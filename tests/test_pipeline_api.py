"""End-to-end integration test: train -> checkpoint -> evaluate -> FastAPI inference + Grad-CAM."""
from __future__ import annotations

import base64
import json

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src.data.preprocessing import LABELS
from src.evaluation.evaluate import evaluate_all_models


def test_training_outputs(trained_run) -> None:
    d = trained_run["dir"]
    for f in ("best.pt", "history.csv", "train_summary.json", "config_snapshot.json", "training_curves.png"):
        assert (d / f).exists(), f
    ckpt = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
    assert ckpt["arch"] == "custom_cnn"
    assert ckpt["labels"] == LABELS
    summary = json.loads((d / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["epochs_completed"] == 2
    assert summary["best_epoch"] >= 1


def test_evaluate_pipeline(trained_run) -> None:
    env = trained_run["env"]
    comp_df = evaluate_all_models(env["config_path"])
    assert "macro_roc_auc" in comp_df.columns
    metrics_dir = env["root"] / "artifacts" / "metrics"
    plots_dir = env["root"] / "artifacts" / "plots"
    for f in ("model_comparison.csv", "model_comparison.json", "model_comparison.md", "validation_thresholds.json"):
        assert (metrics_dir / f).exists(), f
    for f in ("roc_curves.png", "pr_curves.png", "model_comparison.png", "confusion_matrices_custom_cnn.png"):
        assert (plots_dir / f).exists(), f


@pytest.fixture()
def client(trained_run, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(trained_run["dir"] / "best.pt"))
    from api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def xray_png(mini_pipeline_env) -> bytes:
    path = next(mini_pipeline_env["raw"].rglob("*.png"))
    return path.read_bytes()


def test_health_and_info(client: TestClient) -> None:
    assert client.get("/health").json()["model_loaded"] is True
    info = client.get("/model").json()
    assert info["arch"] == "custom_cnn" and info["labels"] == LABELS


def test_predict(client: TestClient, xray_png: bytes) -> None:
    r = client.post("/predict", files={"file": ("x.png", xray_png, "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body["probabilities"]) == set(LABELS)
    assert all(0.0 <= v <= 1.0 for v in body["probabilities"].values())


def test_explain_json(client: TestClient, xray_png: bytes) -> None:
    r = client.post(
        "/explain",
        params={"labels": ["Effusion", "Mass"]},
        files={"file": ("x.png", xray_png, "image/png")},
    )
    assert r.status_code == 200, r.text
    exps = r.json()["explanations"]
    assert [e["label"] for e in exps] == ["Effusion", "Mass"]
    img = cv2.imdecode(np.frombuffer(base64.b64decode(exps[0]["heatmap_png_base64"]), np.uint8), cv2.IMREAD_COLOR)
    assert img is not None and img.shape[2] == 3


def test_explain_image(client: TestClient, xray_png: bytes) -> None:
    r = client.post("/explain/image", files={"file": ("x.png", xray_png, "image/png")})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert r.headers["x-explained-label"] in LABELS


def test_bad_inputs(client: TestClient) -> None:
    r = client.post("/predict", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 422
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415
    png = cv2.imencode(".png", np.zeros((32, 32), np.uint8))[1].tobytes()
    r = client.post("/explain", params={"labels": ["NotADisease"]}, files={"file": ("x.png", png, "image/png")})
    assert r.status_code == 422


def test_missing_model(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "nope.pt"))
    from api.main import app

    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.get("/model").status_code == 503

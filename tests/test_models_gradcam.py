"""Tests for model registry, backbone freezing, preprocessing transforms, and Grad-CAM overlay."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from models import ARCHITECTURES, build_model, get_gradcam_target_layer, set_backbone_trainable
from src.data.preprocessing import NUM_CLASSES, build_transforms, preprocess_xray
from src.explainability.gradcam import GradCAM, overlay_heatmap


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_forward_and_gradcam(arch: str) -> None:
    torch.manual_seed(0)
    model = build_model(arch, NUM_CLASSES, pretrained=False).eval()
    x = torch.randn(1, 3, 128, 128)
    assert model(x).shape == (1, NUM_CLASSES)
    with GradCAM(model, get_gradcam_target_layer(model, arch)) as cam_gen:
        cam, prob = cam_gen.generate(x, class_idx=0, output_size=(128, 128))
    assert cam.shape == (128, 128)
    assert 0.0 <= float(cam.min()) <= float(cam.max()) <= 1.0 + 1e-6
    assert 0.0 <= prob <= 1.0


def test_freeze_backbone() -> None:
    model = build_model("resnet50", NUM_CLASSES, pretrained=False)
    set_backbone_trainable(model, "resnet50", False)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("fc") for n in trainable)


def test_preprocess_and_transforms() -> None:
    img16 = (np.random.default_rng(0).random((300, 260)) * 65535).astype(np.uint16)
    out = preprocess_xray(img16, image_size=96, clahe=True)
    assert out.shape == (96, 96, 3) and out.dtype == np.uint8
    for train in (True, False):
        x = build_transforms(train=train, image_size=96)(out)
        assert x.shape == (3, 96, 96) and x.dtype == torch.float32


def test_overlay() -> None:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    cam = np.random.default_rng(0).random((32, 32)).astype(np.float32)
    assert overlay_heatmap(img, cam).shape == (64, 64, 3)

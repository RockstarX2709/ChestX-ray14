"""Predict + Grad-CAM for a single chest X-ray image from the command line.

    python scripts/predict.py --checkpoint artifacts/checkpoints/resnet50/best.pt \
        --image path/to/xray.png --out_dir artifacts/gradcam --top_k 3
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.inference import InferenceService  # noqa: E402


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--labels", nargs="*", default=None, help="Classes to explain (default: top-k)")
    p.add_argument("--top_k", type=int, default=3)
    p.add_argument("--alpha", type=float, default=0.4)
    p.add_argument("--out_dir", default="artifacts/gradcam")
    a = p.parse_args(argv)

    service = InferenceService(a.checkpoint)
    result = service.explain(Path(a.image).read_bytes(), labels=a.labels, top_k=a.top_k, alpha=a.alpha)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.image).stem
    for e in result.pop("explanations"):
        path = out / f"{stem}_gradcam_{e['label']}.png"
        path.write_bytes(base64.b64decode(e["heatmap_png_base64"]))
        print(f"Grad-CAM [{e['label']} p={e['probability']:.3f}] -> {path}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

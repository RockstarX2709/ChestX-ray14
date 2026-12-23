"""Validate real NIH ChestX-ray14 data and create patient-level train/val/test split CSVs.

    python scripts/prepare_data.py --metadata data/raw/Data_Entry_2017_v2020.csv \
        --image_root data/raw --out_dir data/splits
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import validate_dataset  # noqa: E402
from src.data.splitting import create_and_save_splits  # noqa: E402


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", default="data/raw/Data_Entry_2017_v2020.csv")
    p.add_argument("--image_root", default="data/raw")
    p.add_argument("--filtered_csv", default="data/processed/filtered_metadata.csv")
    p.add_argument("--report_json", default="data/processed/dataset_validation.json")
    p.add_argument("--train_ratio", type=float, default=0.70)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--test_ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weight_cap", type=float, default=15.0)
    p.add_argument("--out_dir", default="data/splits")
    a = p.parse_args(argv)

    report = validate_dataset(
        metadata_csv=a.metadata,
        image_root=a.image_root,
        out_filtered_csv=a.filtered_csv,
        out_report_json=a.report_json,
    )
    print(f"Validated {report['valid_images']} images across {report['unique_patients']} patients.")

    meta = create_and_save_splits(
        filtered_csv=a.filtered_csv,
        splits_dir=a.out_dir,
        train_ratio=a.train_ratio,
        val_ratio=a.val_ratio,
        test_ratio=a.test_ratio,
        seed=a.seed,
        class_weight_cap=a.weight_cap,
    )
    print(json.dumps(meta["splits"], indent=2))
    print(f"\nPatient-level split OK (zero patient overlap). Written to {a.out_dir}/")


if __name__ == "__main__":
    main()

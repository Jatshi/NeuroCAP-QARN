#!/usr/bin/env python
"""Shared public CLI helper for stable NeuroCAP-QARN release entry points."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(task_name: str, default_output: str = "results/main_model") -> int:
    parser = argparse.ArgumentParser(description=f"Public NeuroCAP-QARN entry point: {task_name}.")
    parser.add_argument("--config", default="configs/public_train_eval.example.json", help="Path to a public config file.")
    parser.add_argument("--checkpoint", default="checkpoints/neurocap_main/model.pt", help="Checkpoint path for evaluation tasks.")
    parser.add_argument("--backbone", default="deformable", choices=["deformable", "resnet10", "dilated"], help="Acoustic backbone selector.")
    parser.add_argument("--out", default=default_output, help="Output directory for generated artifacts.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve paths and exit without launching compute.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    config = (root / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    checkpoint = (root / args.checkpoint).resolve() if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    out_dir = (root / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)

    print(f"Task: {task_name}")
    print(f"  package_root: {root}")
    print(f"  config: {config}")
    print(f"  checkpoint: {checkpoint}")
    print(f"  backbone: {args.backbone}")
    print(f"  out: {out_dir}")
    if args.dry_run:
        print("  status: dry run only")
        return 0

    if not config.exists():
        print(f"  status: missing config: {config}")
        return 2
    with config.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)

    dataset_root = root / cfg.get("dataset_root", "data/public_dataset_root")
    metadata_csv = root / cfg.get("metadata_csv", "data/metadata/split_metadata.csv")
    if not dataset_root.exists() or not metadata_csv.exists():
        print("  status: public interface ready; dataset files are not present in this package")
        print(f"  dataset_root_exists: {dataset_root.exists()}")
        print(f"  metadata_csv_exists: {metadata_csv.exists()}")
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    print("  status: inputs validated")
    return 0

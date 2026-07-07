#!/usr/bin/env python
"""Public training entry point for the NeuroCAP-QARN release."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neurocap_repro.public_training import load_config, train_all, train_stage1, train_stage2, train_stage3  # noqa: E402
from neurocap_repro.smoke import train_smoke  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train NeuroCAP-QARN or run a release smoke-training check.")
    parser.add_argument("--config", default="configs/public_train_eval.example.json", help="Release-relative JSON config.")
    parser.add_argument("--stage", default="all", choices=["all", "stage1", "stage2", "stage3"], help="Training stage to run.")
    parser.add_argument("--backbone", default="deformable", choices=["deformable", "resnet10", "dilated"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dry-run", action="store_true", help="Validate paths and print the planned run.")
    parser.add_argument("--smoke", action="store_true", help="Run a tiny synthetic training job inside the release package.")
    args = parser.parse_args()

    config_path = (ROOT / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    cfg = load_config(config_path, ROOT)

    print("Training entry point")
    print(f"  package_root: {ROOT}")
    print(f"  config: {config_path}")
    print(f"  dataset_root: {cfg.dataset_root}")
    print(f"  metadata_csv: {cfg.metadata_csv}")
    print(f"  output_dir: {cfg.output_dir}")
    print(f"  seed: {cfg.seed}")

    if args.smoke:
        metrics = train_smoke(output_dir=ROOT / "outputs" / "smoke", seed=cfg.seed)
        print(f"  checkpoint: {metrics['checkpoint']}")
        print(f"  smoke_accuracy: {metrics['accuracy']:.4f}")
        print(f"  smoke_macro_f1: {metrics['macro_f1']:.4f}")
        print("  status: smoke training complete")
        return 0

    runners = {
        "stage1": train_stage1,
        "stage2": train_stage2,
        "stage3": train_stage3,
        "all": train_all,
    }
    return runners[args.stage](cfg, args.backbone, args.epochs, args.lr, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())

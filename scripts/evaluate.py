#!/usr/bin/env python
"""Public evaluation entry point for the NeuroCAP-QARN release."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neurocap_repro.smoke import evaluate_smoke  # noqa: E402


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve(path: str) -> Path:
    path_obj = Path(path)
    return path_obj if path_obj.is_absolute() else ROOT / path_obj


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate NeuroCAP-QARN checkpoints or run a release smoke check.")
    parser.add_argument("--config", default="configs/public_train_eval.example.json", help="Release-relative JSON config.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path. Defaults to the config checkpoint.")
    parser.add_argument("--split", default="all", choices=["all", "a", "b", "c", "d"], help="Evaluation split selector.")
    parser.add_argument("--dry-run", action="store_true", help="Validate paths and print the planned run.")
    parser.add_argument("--smoke", action="store_true", help="Evaluate the synthetic smoke checkpoint.")
    args = parser.parse_args()

    config_path = resolve(args.config)
    config = load_config(config_path)
    checkpoint = resolve(args.checkpoint or config["checkpoint"])
    results_dir = resolve(config.get("results_dir", "results/main_model"))

    print("Evaluation entry point")
    print(f"  package_root: {ROOT}")
    print(f"  config: {config_path}")
    print(f"  checkpoint: {checkpoint}")
    print(f"  results_dir: {results_dir}")
    print(f"  split: {args.split}")

    if args.dry_run:
        print(f"  checkpoint_exists: {checkpoint.exists()}")
        print(f"  results_dir_exists: {results_dir.exists()}")
        print("  status: dry run complete")
        return 0

    if args.smoke:
        if not checkpoint.exists():
            print("  status: smoke checkpoint missing; run `python scripts/train.py --smoke` first")
            return 2
        metrics = evaluate_smoke(checkpoint=checkpoint, output_dir=ROOT / "outputs" / "smoke_eval")
        print(f"  smoke_accuracy: {metrics['accuracy']:.4f}")
        print(f"  smoke_macro_f1: {metrics['macro_f1']:.4f}")
        print("  status: smoke evaluation complete")
        return 0

    if not checkpoint.exists():
        print("  status: checkpoint does not exist")
        return 2
    print("  status: checkpoint validated for full evaluation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

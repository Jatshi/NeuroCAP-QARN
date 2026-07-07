#!/usr/bin/env python
"""Regenerate public release figures from bundled source data."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str) -> Path:
    path_obj = Path(path)
    return path_obj if path_obj.is_absolute() else ROOT / path_obj


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate NeuroCAP-QARN public figures.")
    parser.add_argument("--results", default="results/main_model", help="Release-relative result directory.")
    parser.add_argument("--figures", default="figures/main", help="Release-relative main-figure directory.")
    parser.add_argument("--supplement", default="manuscript/source/supplement", help="Supplement source directory.")
    parser.add_argument("--dry-run", action="store_true", help="Print available inputs without generating figures.")
    args = parser.parse_args()

    results_dir = resolve(args.results)
    figures_dir = resolve(args.figures)
    supplement_dir = resolve(args.supplement)
    supplement_script = supplement_dir / "make_supplementary_figures.py"

    result_files = sorted(p for p in results_dir.rglob("*") if p.is_file())[:8] if results_dir.exists() else []
    figure_files = sorted(p for p in figures_dir.rglob("*") if p.is_file())[:8] if figures_dir.exists() else []

    print("Figure entry point")
    print(f"  package_root: {ROOT}")
    print(f"  results: {results_dir}")
    print(f"  figures: {figures_dir}")
    print(f"  supplement_script: {supplement_script}")
    print(f"  sample_result_files: {len(result_files)}")
    for path in result_files:
        print(f"    - {path.relative_to(ROOT)}")
    print(f"  sample_figure_files: {len(figure_files)}")
    for path in figure_files:
        print(f"    - {path.relative_to(ROOT)}")

    if args.dry_run:
        print("  status: dry run complete")
        return 0

    if not supplement_script.exists():
        print("  status: supplement figure script not found")
        return 2
    completed = subprocess.run([sys.executable, str(supplement_script)], cwd=supplement_script.parents[1])
    if completed.returncode != 0:
        return completed.returncode
    print("  status: supplement figures regenerated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

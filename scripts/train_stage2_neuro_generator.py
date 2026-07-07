#!/usr/bin/env python
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neurocap_repro.public_training import build_parser, load_config, train_stage2

if __name__ == "__main__":
    parser = build_parser("Train Stage 2 EEG VAE and conditional latent generator.")
    args = parser.parse_args()
    cfg = load_config((ROOT / args.config).resolve(), ROOT)
    raise SystemExit(train_stage2(cfg, args.backbone, args.epochs, args.lr, args.dry_run))

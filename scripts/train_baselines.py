#!/usr/bin/env python
from public_entrypoint import main

if __name__ == "__main__":
    raise SystemExit(main("train acoustic baselines", "checkpoints/baseline_light_models"))

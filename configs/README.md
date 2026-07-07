# Public Configs

This directory contains public configuration templates for the release wrappers.

Rules for configs in this package:

- Use relative paths or environment-controlled roots.
- Keep dataset locations outside the repository unless a public sample dataset is added.
- Do not encode private machine paths or cloud-sync locations.
- Keep experiment names descriptive and release-facing.

Start from `public_train_eval.example.json`, then set `dataset_root`, `metadata_csv`, and `output_dir` for your environment.

For the public three-stage training scripts, `metadata_csv` should provide:

- `spec_path`: path to a `.npy` or `.npz` log-Mel spectrogram tensor.
- `label` or `class_id`: integer class label in `[0, 4]`.
- `eeg_path`: path to a `.npy` or `.npz` EEG tensor, required for Stage 2.

Relative paths are resolved under `dataset_root`.

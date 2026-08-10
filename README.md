# cmr-dissertation
Code and experiments for MSc dissertation: token compression for CMR foundation models
# CMR Token Compression Dissertation

Code and experiments for the MSc dissertation *"Evaluating Visual Token Compression
Strategies for Cardiac MRI Vision-Language Models Under Data Scarcity"*
(Shubham Ovhal, School of Computing, Newcastle University, 2026).

## What this is

This repository contains the notebook, model definitions, and experiment code used to
compare four visual token compression mechanisms — gated attention pooling (baseline),
Perceiver Resampler, Q-Former, and Z-Former (introduced in this work) — applied to a
frozen cardiac MRI foundation model encoder, under label scarcity and cross-vendor
domain shift.

## Contents

- `Dissertation_Submission_Ready.ipynb` — the full notebook: data loading and
  preprocessing, model definitions for all four compression conditions, training loops
  (E1–E5), evaluation, statistical analysis, and figure generation.
- `requirements.txt` — pinned package versions for reproducing the reported results.

## Environment

- Python 3.x (Google Colab default at time of running)
- PyTorch 2.6.0, torchvision 0.21.0 (CUDA 12.4 build)
- MONAI (see `requirements.txt` for the pinned version)
- Single NVIDIA A100 GPU (Google Colab)

To reproduce the environment:

```bash
pip install -r requirements.txt
```

## Data

Experiments use the public ACDC dataset (Bernard et al., 2018) and the public M&Ms
dataset (Campello et al., 2021). Neither dataset is redistributed in this repository;
both are available from their original sources under their respective licenses.

## Reproducibility notes

- All random seeds (Python, NumPy, PyTorch CPU and CUDA) are fixed per fold as
  `seed = 42 + fold`.
- `torch.backends.cudnn.deterministic = True` and `cudnn.benchmark = False` are set to
  control GPU-level, not only seed-level, non-determinism.
- Training cells check for existing cached results/checkpoints before retraining
  (`FORCE_RETRAIN_*` flags); with cached checkpoints present, the notebook runs in
  well under two hours end-to-end rather than the ~15–20 hours a full retrain from
  scratch would require.

## Citation

If you use this code, please cite the accompanying dissertation (details to be added
upon submission).

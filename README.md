# CMR Token Compression Dissertation

Code and experiments for the MSc dissertation *"Evaluating Visual Token Compression
Strategies for Cardiac MRI Vision-Language Models Under Data Scarcity"*
(Shubham Ovhal, School of Computing, Newcastle University, 2026).

This repository is private. Access can be requested from the author; it is intended
to accompany examination of the dissertation, and is expected to be made public
following any subsequent publication of this work.

---

## What this project does

Cardiac MRI foundation models compress a scan into a sequence of visual tokens
before any downstream diagnostic head is applied. Whether that token sequence can
itself be compressed further — without losing diagnostic signal — has not
previously been tested for cardiac imaging, and is largely untested under the data
scarcity typical of clinical practice more broadly.

This project compares four mechanisms for reducing a frozen CMR encoder's 393
visual tokens per view down to a small set of latents:

- **Condition A — Gated Attention** (the baseline): a learned weighted sum over
  the raw 393 tokens directly, with no compressed latent set.
- **Condition B — Perceiver Resampler**: a single direct linear projection
  followed by cross-attention, reducing 393 tokens to 8 learned latents.
- **Condition C — Q-Former**: the same cross-attention step as B, but with an
  added self-attention stage among the latents before they attend to tokens.
- **Condition D — Z-Former** (introduced in this work): a factorised, low-rank
  bottleneck applied to every token before the same cross-attention step used
  in B, giving a cheaper, more aggressive compression path.

All four conditions share an identical frozen encoder and an identical linear
classification head; the compression mechanism is the only variable between them.

## Headline finding

Reducing the token budget from 393 to 8 (a 49-fold reduction) produced **no
statistically significant change in diagnostic AUROC** across five-fold
cross-validation, a held-out test set, and cross-vendor transfer (maximum
absolute AUROC difference of 0.015; 0 of 6 pairwise comparisons significant by
DeLong's test and McNemar's test after Holm correction). Because accuracy does
not distinguish the four mechanisms, the project's practical contribution lies in
the axes that do: computational cost, calibration, and performance under label
scarcity. Full results and interpretation are in the dissertation itself; this
repository provides the code and experiment logs behind them.

## Repository contents

- **`Token_Compression_Cardiac_MRI.ipynb`** — the full notebook, structured as:
  - Environment setup and dependency installation
  - ACDC dataset loading, preprocessing, and the 3-view temporal dataloader
  - Model definitions for all four compression conditions (Conditions A–D)
  - **E1**: five-fold cross-validation, the primary comparative experiment
  - **E2**: token-budget ablation (4/8/16/32 latents), standard and
    parameter-controlled variants, plus a FLOPs/computational-cost analysis
  - **E3/E4**: label-efficiency experiments at 5/10/20 examples per class,
    with a focus on the hardest classes (HCM, MINF)
  - Held-out ACDC test-set evaluation with bootstrap 95% confidence intervals
  - Cross-vendor evaluation on the M&Ms dataset (supervised transfer)
  - Calibration analysis (Monte-Carlo dropout, temperature scaling)
  - Linear-probe feature-preservation analysis
  - Exploratory cross-vendor semantic transfer (zero-shot retrieval)
  - Patient-level statistical analysis (DeLong's test, McNemar's test,
    Holm correction) and the fold-level power analysis
  - A results-consolidation cell that reads all saved results back into
    summary tables
- **`requirements.txt`** — pinned package versions, taken directly from the
  Colab session used to produce the reported results.
- **`README.md`** — this file.

## Environment

- Python (Google Colab default at time of running)
- PyTorch 2.6.0, torchvision 0.21.0 (CUDA 12.4 build)
- MONAI 1.6.0
- Single NVIDIA A100 GPU (Google Colab)

To reproduce the environment:

```bash
pip install -r requirements.txt
```

## Data

Experiments use the public ACDC dataset (Bernard et al., 2018, *IEEE TMI*) and
the public M&Ms dataset (Campello et al., 2021, *IEEE TMI*). Neither dataset is
redistributed in this repository; both are available from their original
sources under their respective licenses and data-use agreements. The frozen
encoder checkpoint used throughout is the publicly released model from Shad et
al. (2026, *Nature Biomedical Engineering*).

## Reproducibility notes

- All random seeds (Python, NumPy, PyTorch CPU and CUDA) are fixed per fold as
  `seed = 42 + fold`.
- `torch.backends.cudnn.deterministic = True` and `cudnn.benchmark = False` are
  set to control GPU-level, not only seed-level, non-determinism.
- Training cells check for existing cached results/checkpoints before
  retraining (`FORCE_RETRAIN_*` flags at the top of each experiment cell).
  With cached checkpoints present in Google Drive, the notebook runs
  end-to-end in well under two hours rather than the roughly 15–20 hours a
  full retrain from scratch across all conditions and folds would require.
- The bootstrap confidence interval for the macro-averaged test-set AUROC is
  computed by resampling patient indices once per bootstrap iteration and
  computing the macro statistic on that shared resample, rather than
  averaging independently-bootstrapped per-class interval endpoints — this
  correctly accounts for all five classes' AUROC values coming from the same
  50 held-out patients.
- Checkpoint selection for held-out test-set figures follows a two-stage
  procedure (best epoch within each fold, then best fold across the five),
  and the resulting test-set numbers are illustrative rather than unbiased
  estimates of generalisation — this is stated explicitly both here and in
  the dissertation.

## Known limitations

These are discussed in full in the dissertation (Conclusion, §6.1) and are
noted here for anyone working directly with the code:

- The four compression mechanisms differ in parameter count (approximately
  299k–1M) as well as compression ratio; this confound is structural to the
  architectures compared and could not be resolved without altering them.
- The five-fold cross-validation folds share overlapping training data,
  which limits the statistical power of fold-level significance testing;
  the primary statistical comparison is instead performed at the patient
  level on the held-out test set.
- The Perceiver Resampler and Q-Former are implemented here as single
  attention blocks, rather than the multi-block stacks used in their
  originating architectures (Flamingo, BLIP-2).

## Citation

If you use this code, please cite the accompanying dissertation. Full citation
details will be added upon submission and examination.

## Contact

Shubham Ovhal, School of Computing, Newcastle University.
Supervisor: Tong Xin, School of Computing, Newcastle University.

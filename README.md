# Robust Macroscopic Graphene Segmentation

[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A PyTorch U-Net (ResNet18 encoder) for automating macroscopic graphene dispersion density
measurement from optical microscopy images. The goal is a mathematically consistent, low-bias
area proxy for downstream battery performance analysis — not pixel-perfect segmentation, which
the optics do not support.

---

## Contributions and Collaboration

This is an interdisciplinary project. Contributions are split as follows:

| Contributor | Role |
|---|---|
| **Yue Liu** (University of Calgary) | Computer vision and ML pipeline: architecture selection and adaptation, custom loss formulation, bias calibration, evaluation protocol, and training/inference code. |
| **Yifan Cao** (PhD Candidate, Chemical Engineering) | Domain expertise: physical topological rules (viscosity clustering, fiber adherence) and ground-truth proxy definition. |

The U-Net + ResNet18-encoder backbone is a standard segmentation configuration; the work here is
in the labeling protocol, the loss design, the calibration procedure, and the evaluation.

---

## Problem

Optical microscopy of graphene dispersions has a hard physical constraint: particle boundaries are
not sharp edges but gradient transition zones governed by the Abbe diffraction limit. Any pipeline
that treats the boundary as a crisp binary decision inherits that ambiguity as label noise, and any
metric defined on absolute sub-pixel area inherits it as systematic bias.

The pipeline below was developed by diagnosing and correcting these effects in three iterations.

---

## Development: Three Iterations

### Iteration 1 — The "ground truth" problem

**Approach.** Standard manual brushing for labeling, treating the graphene edge as a strict
boolean boundary.

**Outcome.** Because the true boundary is a gradient zone rather than a line, annotators disagreed
substantially on edge placement. This produced high inter-observer variability and random noise in
the training labels, and standard loss functions failed to converge meaningfully.

**Takeaway.** The label definition, not the model, was the bottleneck.

### Iteration 2 — Naive U-Net and over-segmentation

**Approach.** A standard PyTorch U-Net trained on pixel intensity.

**Outcome.** The model captured graphene, but produced severe false positives: it learned to
segment highly reflective background fiber structures as well, causing systematic area
overestimation of more than +40%.

**Takeaway.** Intensity alone does not separate graphene from reflective background structures;
the objective needed to encode what the model should *reject*, not only what it should find.

### Iteration 3 (final) — Physics-aware objective

**Approach.** Redefine the learning target from *absolute sub-pixel area* to *topological
consistency*, and calibrate the remaining bias explicitly.

1. **Strict binary polygon masking.** Labels map the "inner core" of particle clusters based on
   fluid viscosity heuristics, removing annotator jitter at the ambiguous boundary.
2. **Masked BCE + Soft Dice loss.** A custom loss that ignores the unlabelled optical halo
   gradient zones, while heavily penalizing predictions falling on smooth baseline fiber
   structures.
3. **Threshold calibration.** An O(N) post-processing sweep (`threshold_sweep.py`) over
   out-of-fold validation maps, selecting a decision threshold that neutralizes residual systemic
   area bias without retraining.

---

## Results

Evaluated with 5-fold cross-validation. Threshold calibrated on out-of-fold predictions only
(selected value: probability > 0.75).

| Metric | Value | Interpretation |
|---|---|---|
| Boundary-tolerant Dice | **0.880 ± 0.028** | Topological consistency comparable to expert labeling |
| Fiber artifact rate | **< 0.9%** | Background fiber structures reliably rejected |
| Systemic area bias (signed relative error) | **−0.8%** | Down from >+40% before calibration |
| R² vs. proxy ground truth | **0.921** | Tracks the downstream quantity of interest |

The headline number here is the area bias, not the Dice score: the pipeline exists to produce an
unbiased density proxy, so a small signed error on area matters more than boundary agreement.

<!-- TODO: add qualitative figure — input / label / prediction overlay, and threshold sweep curve -->

---

## Repository Structure

```
.
├── data/
│   └── sample_masks/     # Example ground-truth masks
├── src/                  # Training, calibration, and inference code
├── requirements.txt
└── README.md
```

---

## Setup and Usage

### 1. Environment

```bash
git clone https://github.com/pbacca/Robust-Graphene-Segmentation.git
cd Robust-Graphene-Segmentation
pip install -r requirements.txt
```

Tested with Python 3.10 and PyTorch 2.x. A CUDA-capable GPU is recommended for training;
inference runs acceptably on CPU.

### 2. Data layout

Place paired images and masks as follows:

```
data/
├── images/     # Raw optical microscopy images (.png / .tif)
└── masks/      # Corresponding binary polygon masks
```

Sample masks illustrating the labeling convention are provided in `data/sample_masks/`.
The full microscopy dataset is not redistributed here; contact the authors regarding access.

### 3. Train

```bash
python src/pytorch_unet_cv.py \
    --data-dir data/ \
    --folds 5 \
    --epochs 50 \
    --output-dir outputs/
```

Runs 5-fold cross-validation and writes checkpoints plus out-of-fold probability maps to
`outputs/`.

### 4. Calibrate the decision threshold

```bash
python src/threshold_sweep.py \
    --pred-dir outputs/oof_predictions/ \
    --mask-dir data/masks/
```

Sweeps candidate thresholds against out-of-fold predictions and reports the value minimizing
signed area bias. Reproduces the 0.75 threshold used above.

### 5. Inference

```bash
python diagnose_area.py \
    --Generates out-of-fold predictions to evaluate systemic prediction bias vs.  \
    --ground truth. Outputs coverage statistics, false-positive analysis on  \
    --background fibers, and generates Bland-Altman and correlation plots \
```

---

## Limitations

- Labels are a **proxy** for graphene extent, not absolute ground truth. The diffraction limit
  makes true sub-pixel boundaries unrecoverable from these images; results should be read as
  consistency against that proxy.
- The calibrated threshold (0.75) is specific to this imaging setup. Changes to magnification,
  illumination, or sample preparation would require re-running the sweep.
- The viscosity-clustering labeling heuristic encodes assumptions about dispersion behaviour that
  may not transfer to other material systems.
- Evaluated on a single dataset; cross-dataset generalization is untested.

---

## License

MIT — see [LICENSE](LICENSE).

## Contact

Yue Liu — University of Calgary — [GitHub](https://github.com/pbacca)

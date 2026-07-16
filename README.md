# Robust Macroscopic Graphene Segmentation 🔬

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer_Vision-Model_Calibration-blue?style=for-the-badge)

## 📌 Abstract
This repository implements a robust PyTorch-based U-Net architecture (ResNet18 encoder) to automate high-throughput macroscopic graphene dispersion density calculations from optical microscopy images. Developed in collaboration with Chemical Engineering domain experts, this pipeline mitigates inherent optical diffraction limits to provide a mathematically consistent, unbiased proxy for downstream battery performance analysis.

## 🤝 Project Collaboration & Authorship
This project is an interdisciplinary effort:
* **Computer Vision & ML Pipeline:** [Your Name] (CS After-Degree, University of Calgary) - *Architecture design, custom loss formulation, bias calibration, and optimization.*
* **Domain Expertise & Data Standard:** [Colleague's Name] (PhD Candidate, Chemical Engineering) - *Formulation of physical topological rules (viscosity clustering, fiber adherence) and ground-truth proxy generation.*

---

## 📖 The Iterative Journey: Overcoming Epistemic Uncertainty

The development of this model was not a straightforward application of a CNN, but a multi-stage process of diagnosing and correcting systemic biases arising from physical optical limits.

### Iteration 1: The "Ground Truth" Fallacy & Inter-observer Variability
* **The Attempt:** Initial attempts utilized standard manual brushing for image labeling, treating the graphene edge as a strict Boolean boundary.
* **The Failure:** Optical microscopy dictates that particle boundaries are not sharp lines, but gradient transition zones governed by the Abbe diffraction limit. This resulted in severe inter-observer variability and random noise in the training data, causing standard loss functions to fail to converge meaningfully.

### Iteration 2: Naive U-Net and Over-Segmentation
* **The Attempt:** Switched to a standard PyTorch U-Net relying purely on pixel intensity.
* **The Failure:** While it captured the graphene, the model suffered from severe false positives. It learned to segment highly reflective background fiber structures, leading to a massive systematic area overestimation (> +40%).

### Iteration 3 (Final): Physics-Aware Machine Learning
* **The Solution:** We redefined the ML objective from *absolute sub-pixel area* to **topological consistency**. 
* **Implementation:** 1. **Strict Binary Polygon Masking:** Eliminated human jitter by strictly mapping the "inner core" of particle clusters based on fluid viscosity heuristics.
    2. **Masked BCE + Soft Dice Loss:** Engineered a custom loss function that actively ignores the unlabelled optical halo gradient zones, while heavily penalizing predictions that fall on smooth baseline fiber structures.
    3. **Threshold Calibration:** Implemented an O(N) post-processing sweep (`threshold_sweep.py`) on out-of-fold validation maps to neutralize systemic area bias without the overhead of model retraining.

---

## 📊 Final Results & Calibration
By applying an optimized decision threshold (probability > 0.75) derived from strict 5-fold cross-validation, the systemic area estimation bias was effectively neutralized.

* **Boundary-Tolerant Dice:** `0.880 ± 0.028` (Expert-level topological consistency)
* **Fiber Artifact Rate:** `< 0.9%` (Robust rejection of background fibers)
* **Systemic Area Bias (Signed Relative Error):** `-0.8%` 
* **R² Correlation with Proxy GT:** `0.921`

*(Include your Bland-Altman and Correlation plots here)*
<div align="center">
  <img src="results/area_correlation.png" alt="Area Correlation" width="45%">
  <img src="results/bland_altman.png" alt="Bland Altman" width="45%">
</div>

## ⚙️ Setup and Usage

**1. Environment Installation**
```bash
pip install -r requirements.txt
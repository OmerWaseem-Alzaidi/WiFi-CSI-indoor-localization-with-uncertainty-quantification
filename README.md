# Confidence-Aware Indoor Localization Using Predictive Uncertainty

**WiFi CSI Fingerprinting with Calibrated Uncertainty Quantification**

A deep learning framework for indoor localization using WiFi Channel State Information (CSI), extended with predictive uncertainty estimation. Rather than producing a single location estimate, every model in this framework answers two questions simultaneously: *where are you?* and *how confident am I?*

---

## Overview

Standard CSI-based localization models output a point estimate — a single (x, y) coordinate — with no indication of reliability. This is a critical limitation in real deployments where environmental conditions change over time (people moving, furniture rearranged, different times of day) and the model may be quietly wrong without any way to flag it.

This work trains five progressively more sophisticated models on two real-world WiFi CSI datasets, evaluating not only localization accuracy but also uncertainty calibration. The key result is that our Combined model achieves an Expected Calibration Error (ECE) of **0.024** on the Nexus 5 dataset — meaning its confidence intervals are almost perfectly reliable — while also demonstrating that uncertainty rises appropriately when the model is tested on data from an unseen day, a scenario we call temporal domain shift.

---

## Dataset

**Source:** IEEE DataPort — *WiFi CSI Data for Indoor Localization using NIC5300 and Nexus 5*
**DOI:** 10.21227/x4mg-v364
**Reference paper:** Hoang et al., "A CNN-LSTM Quantifier for Single Access Point CSI Indoor Localization", arXiv:2005.06394, 2020.

The repository works with two sub-datasets collected in the same indoor environment:

### Nexus 5 (Smartphone)

| Property | Value |
|---|---|
| Total samples | 8,820 |
| CSI feature dimension | 208 (47 non-zero subcarriers) |
| Unique reference locations | 59 |
| Grid resolution | ~0.5 m |
| Coverage area | X: −1 to 3 m, Y: 0 to 11 m |
| Samples per location | 120 – 150 |

### Intel NIC5300 (Laptop)

| Property | Value |
|---|---|
| Sessions | 5 (Day1-Busy, Day1-Regular, Day2-Quiet, Day3, Saturday) |
| Total reference locations | 696 |
| CSI feature dimension | 90 (3 antennas × 30 subcarrier groups) |
| Input format | 900 × 90 amplitude image per location |
| Environment | Three-corridor indoor building |

The NIC5300 multi-session structure is the key feature for temporal domain shift experiments. Models are trained on Day1–Day3 sessions and evaluated on the Saturday session, simulating a real deployment scenario where environmental conditions differ from training time.

---

## Models

Five models are implemented, all sharing a common CNN + LSTM backbone architecture and differing only in how uncertainty is produced at inference time.

### Model 1 — Baseline CNN-LSTM

A deterministic regression model that reproduces the architecture of Hoang et al. (2020). Outputs a single (x, y) point estimate with no uncertainty. Used as the performance baseline for all comparisons.

**Loss:** Mean Squared Error

### Model 2 — MC-Dropout CNN-LSTM

Dropout layers are kept active at inference time. Running T = 50 stochastic forward passes and computing the variance across predictions estimates **epistemic uncertainty** — uncertainty that arises from insufficient training data or out-of-distribution inputs.

**Loss:** Mean Squared Error
**Reference:** Gal & Ghahramani, ICML 2016

### Model 3 — Heteroscedastic CNN-LSTM

A second output head predicts log(σ²) per coordinate alongside the location mean. Trained with a Gaussian Negative Log-Likelihood loss that explicitly rewards accurate calibration. Captures **aleatoric uncertainty** — irreducible measurement noise from multipath propagation and environmental interference.

**Loss:** Gaussian NLL — `L = 0.5 * exp(-log_var) * (y - mu)^2 + 0.5 * log_var`
**Reference:** Kendall & Gal, NeurIPS 2017

### Model 4 — Deep Ensemble

Five independent Baseline CNN-LSTM models trained from different random seeds. Disagreement between ensemble members at inference time serves as a reliable uncertainty proxy. Captures both epistemic and aleatoric components without requiring architectural changes.

**Loss:** Mean Squared Error (per member)
**Reference:** Lakshminarayanan et al., NeurIPS 2017

### Model 5 — Combined Uncertainty CNN-LSTM *(primary contribution)*

Combines MC-Dropout with the heteroscedastic dual-head output in a single model. Produces a full decomposition of uncertainty at inference time:

- **Epistemic variance** — from MC-Dropout variance across T passes
- **Aleatoric variance** — from the learned log(σ²) head
- **Total variance** — epistemic + aleatoric

**Loss:** Gaussian NLL
**Inference:** T = 50 stochastic forward passes

---

## Architecture

```
Input: (Batch, K, F)   K = sequence length, F = CSI feature dimension
         |
    CNN Encoder
    Conv1D(1→32, k=7) → BN → GELU → MaxPool → Dropout
    Conv1D(32→64, k=5) → BN → GELU → MaxPool → Dropout
    Conv1D(64→128, k=3) → BN → GELU → AdaptiveAvgPool(8) → Flatten
    Output: (Batch*K, 1024)
         |
    LSTM (2 layers, hidden=256, MC-Dropout in stochastic models)
    Take last hidden state → (Batch, 256)
         |
    ┌────────────────┬─────────────────────┐
    │  Location Head │  Uncertainty Head   │
    │  Linear→GELU   │  Linear→GELU        │
    │  Linear→2      │  Linear→2 (log_var) │
    └────────────────┴─────────────────────┘
         |                    |
      (x̂, ŷ)            (σ²_x, σ²_y)
```

---

## Results

### Nexus 5

| Model | MAE (m) | RMSE (m) | P80 (m) | Spearman r | AUSE | ECE | MAE@80% cov. |
|---|---|---|---|---|---|---|---|
| Baseline CNN-LSTM | 0.472 | 0.734 | 0.624 | — | — | — | — |
| MC-Dropout | 0.497 | 0.730 | 0.688 | 0.220 | 0.159 | 0.172 | 0.426 |
| Heteroscedastic | 0.606 | 0.904 | 0.912 | 0.515 | 0.130 | 0.060 | 0.462 |
| Deep Ensemble | **0.418** | **0.687** | **0.550** | 0.523 | **0.079** | 0.290 | **0.282** |
| Combined (ours) | 0.729 | 1.021 | 1.087 | **0.547** | 0.136 | **0.024** | 0.564 |

### NIC5300 (Temporal Domain Shift — trained Day1–Day3, tested Saturday)

| Model | MAE (m) | RMSE (m) | P90 (m) | Spearman r | AUSE | ECE |
|---|---|---|---|---|---|---|
| Baseline CNN-LSTM | 6.015 | 6.682 | 10.577 | — | — | — |
| MC-Dropout | 5.809 | 6.622 | 10.456 | 0.150 | 1.799 | 0.490 |
| Heteroscedastic | 5.764 | 6.429 | 10.145 | 0.145 | 1.648 | 0.241 |
| Deep Ensemble | 5.880 | 6.482 | 9.947 | 0.182 | 1.447 | 0.499 |
| Combined (ours) | 5.909 | 6.557 | **9.749** | **0.248** | **1.290** | **0.237** |

**Key findings:**

- The Combined model achieves ECE = **0.024** on Nexus 5, meaning confidence intervals are near-perfectly calibrated in controlled conditions.
- Under temporal domain shift (NIC5300), the Combined model's ECE rises to 0.237 — the model correctly becomes less certain when tested on an unseen day, rather than remaining overconfident.
- The Deep Ensemble achieves the best raw localization accuracy on Nexus 5 (MAE = 0.418 m) and reduces error to **0.282 m** when accepting only the 80% most confident predictions — a 32% improvement over using all predictions.
- The Combined model has the highest Spearman rank correlation on both datasets, confirming its uncertainty estimates best predict when errors will occur.

---

## Evaluation Metrics

Beyond standard localization metrics, this framework evaluates uncertainty quality directly:

**Spearman r** — Rank correlation between predicted uncertainty and actual localization error. A high value confirms the model knows when it is wrong.

**AUSE (Area Under Sparsification Error)** — Computed by progressively removing the most uncertain predictions and measuring how quickly the mean error drops. Lower is better. Compares against the oracle ordering (sorted by actual error).

**ECE (Expected Calibration Error)** — Measures whether a predicted 90% confidence interval actually contains the true location 90% of the time. A perfectly calibrated model has ECE = 0.

**MAE@80% coverage** — Mean error when accepting only the 80% most confident predictions. Shows the practical benefit of selective inference.

---

## Project Structure

```
.
├── WiFi_CSI_indoor_localization_with_uncertainty_quantification.ipynb
│       Main notebook — all sections from environment setup to results
│
├── figures/
│       training_curves_nexus_5.png
│       training_curves_nic5300.png
│       cdf_nexus_5.png
│       cdf_nic5300.png
│       coverage_efficiency_nexus_5.png
│       coverage_efficiency_nic5300.png
│       uncertainty_vs_error_nexus_5.png
│       uncertainty_vs_error_nic5300.png
│       calibration_nexus_5.png
│       calibration_nic5300.png
│       spatial_heatmap_nexus_5.png
│       spatial_heatmap_nic5300.png
│       decomposition_nexus_5.png
│       decomposition_nic5300.png
│
├── results_summary.csv
│       Full metrics table for all models and datasets
│
└── README.md
```

---

## Notebook Structure

The notebook is organized into ten self-contained sections:

| Section | Description |
|---|---|
| 0 | Environment setup, imports, global configuration |
| 1 | Dataset loading from local paths |
| 2 | Exploratory data analysis — spatial maps, CSI amplitude structure, temporal drift |
| 3 | Preprocessing, standardization, PyTorch Dataset and DataLoader classes |
| 4 | All five model architecture definitions |
| 5 | Training infrastructure — loss functions, early stopping, learning rate scheduling |
| 6 | Training loop for all models on both datasets |
| 7 | Evaluation — localization metrics, Spearman r, AUSE, ECE, coverage-efficiency |
| 8 | Visualizations — seven figure types per dataset |
| 9 | Results summary table with styled display |
| 10 | Live inference on new uploaded CSI data |

---

## Setup and Usage

### Requirements

```
Python >= 3.9
PyTorch >= 2.0 (with CUDA for GPU training)
numpy
pandas
scipy
scikit-learn
matplotlib
seaborn
tqdm
```

Install dependencies:

```bash
pip install torch numpy pandas scipy scikit-learn matplotlib seaborn tqdm
```

### Running the notebook

**Step 1** — Download the dataset from IEEE DataPort (DOI: 10.21227/x4mg-v364) and place both files in the same directory as the notebook:

```
Nexus5_CSI_Dtbase.csv
CSI_NIC5300-database.zip
```

**Step 2** — Update the file paths in Section 1 if needed:

```python
NEXUS5_PATH  = /Users/omeralzaidi/Desktop/Confidence-Aware Localization/WiFi-CSI-indoor-localization-with-uncertainty-quantification/Dataset/Nexus5_CSI_Dtbase.csv
NIC5300_PATH = /Users/omeralzaidi/Desktop/Confidence-Aware Localization/WiFi-CSI-indoor-localization-with-uncertainty-quantification/Dataset/CSI_NIC5300-database.zip
```

**Step 3** — Run all sections in order from top to bottom. Each section depends on the ones above it.

**Step 4** — Figures are automatically saved to the `figures/` directory and results to `results_summary.csv`.

### Controlling which models and datasets to train

In Section 6, set any flag to `False` to skip that model or dataset:

```python
EXPERIMENT_CONFIG = {
    "nexus5":          True,
    "nic5300":         True,
    "baseline":        True,
    "mcdropout":       True,
    "heteroscedastic": True,
    "ensemble":        True,
    "combined":        True,
}
```

### Hardware

Recommended: NVIDIA GPU with at least 8GB VRAM. All five models on both datasets train in approximately 30–60 minutes on a 20GB VRAM GPU. CPU training is supported but will be significantly slower.

---

## Hardware Used

Training was performed on an NVIDIA GPU server (20GB VRAM, 100GB RAM) provided by Utenos kolegija. Initial experiments were run on Google Colab before migrating to the local GPU server for stable full runs.

---

## Paper

This repository accompanies the research paper:

**"Confidence-Aware Indoor Localization Using Predictive Uncertainty"**
*Manuscript in preparation.*

---

## References

- Hoang, M. T. et al., "A CNN-LSTM Quantifier for Single Access Point CSI Indoor Localization", arXiv:2005.06394, 2020.
- Gal, Y. & Ghahramani, Z., "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning", ICML 2016.
- Kendall, A. & Gal, Y., "What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?", NeurIPS 2017.
- Lakshminarayanan, B. et al., "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles", NeurIPS 2017.

---

For questions about this research:
- 📧 Email: omaralzaidi2002@gmail.com
- 🔗 LinkedIn: [Connect with Omer](https://www.linkedin.com/in/omerwaseemal-zaidi)
- 📄 Full Paper: [IEEE Xplore](https://doi.org/10.1109/ICICCS65191.2025.10985540)

**⭐ If you find this research useful, please star this repository! ⭐**

## Author

**Omer Waseem AL-Zaidi**

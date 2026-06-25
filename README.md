# Encrypted Traffic Classification with Concept Drift Detection

> An end-to-end machine learning pipeline for classifying encrypted network traffic and detecting model degradation under simulated concept drift.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.x-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Models](#models)
- [Evaluation Strategy](#evaluation-strategy)
- [Results](#results)
- [Drift Detection](#drift-detection)
- [Visualizations](#visualizations)
- [Project Structure](#project-structure)
- [Setup & Usage](#setup--usage)
- [Limitations](#limitations)
- [Future Work](#future-work)

---

## Overview

Network traffic classification models degrade in production environments when traffic patterns shift over time — a phenomenon known as **concept drift**. This project simulates that degradation and evaluates the robustness of classical ML classifiers under controlled distribution shift.

The pipeline covers:

- Flow-level feature extraction from PCAP-derived data
- Supervised multi-class classification (Random Forest + XGBoost)
- Synthetic time-based drift simulation across four temporal buckets
- Performance evaluation under progressively shifting distributions
- Online drift detection using **ADWIN** (Adaptive Windowing)
- Visualization via accuracy curves, Macro-F1, confusion matrices, and drift plots

---

## Problem Statement

Encrypted traffic classification is a critical capability in network security monitoring. However, real-world deployment introduces a fundamental challenge: **models trained on historical traffic distributions degrade as application behaviour, encryption standards, and usage patterns evolve**.

This project addresses that challenge by:

1. Simulating temporal distribution shift in a controlled, measurable way
2. Quantifying model robustness across two classifier families
3. Detecting degradation automatically using an online statistical method (ADWIN)

---

## Dataset

**Source:** ISCXVPN2016 — CIC/UNB encrypted network traffic dataset (non-VPN subset)  
**Input:** `data/processed/flows_features.csv` (preprocessed flow-level records extracted from raw PCAPs)

**Classes used:**

| Class | Description |
|---|---|
| `gmail` | Google Mail traffic |
| `hangouts` | Google Hangouts (dominant class) |
| `icq` | ICQ messaging traffic |
| `netflix` | Netflix streaming traffic |

> **Note:** The `ftps` class was excluded due to insufficient sample count (35 flows), which is too small for reliable per-class evaluation.

**Features extracted per flow:**

- Packet count, total bytes, average packet size
- Flow duration
- Inter-arrival time statistics (mean, std, min, max)
- Bytes per second, packets per second

**Class imbalance:** The dataset is significantly imbalanced, with `hangouts` comprising approximately 54% of flows. This is handled via `class_weight="balanced"` in the classifier and Macro-F1 reporting.

---

## Methodology

### Time-Based Drift Simulation

The dataset is shuffled and split into four equal temporal buckets to simulate time progression:

| Bucket | Condition | Description |
|---|---|---|
| T0 | Clean (training) | Baseline distribution — model trained here |
| T1 | Stable | Same distribution as T0 — no drift injected |
| T2 | Moderate drift | Gaussian noise at 0.3× feature std injected |
| T3 | Strong drift | Gaussian noise at 0.6× feature std injected |

### Synthetic Drift Injection

Distribution shift is simulated by adding **zero-mean Gaussian noise** scaled proportionally to each feature's training standard deviation:

```
T2: feature += N(0, 0.3 × σ_feature)
T3: feature += N(0, 0.6 × σ_feature)
```

This approach:
- Preserves the underlying class structure (no label corruption)
- Produces gradual, realistic-looking degradation
- Avoids catastrophic distribution collapse
- Allows controlled ablation of drift severity

> **Transparency note:** Drift is synthetically generated, not derived from real temporal captures. This is a standard methodology for benchmarking drift detectors on static datasets and is explicitly disclosed.

### Training Protocol

- Model is **trained on T0 only** (80% of T0 bucket; 20% held out for T0 evaluation)
- No retraining occurs across T1–T3 — this simulates a **frozen, deployed model going stale**
- Label encoding is fit on the full dataset before splitting to ensure class alignment (this is not target leakage — class names are prior knowledge from the folder structure)

---

## Models

### Random Forest

```
n_estimators = 200
max_depth    = 12
class_weight = "balanced"
```

Serves as the robust, variance-stable baseline.

### XGBoost

```
Gradient boosted decision trees
class_weight = "balanced"
```

Serves as the higher-capacity comparison model, known to be more sensitive to training distribution shifts.

---

## Evaluation Strategy

Each time bucket is evaluated independently using:

| Metric | Reason |
|---|---|
| **Accuracy** | Overall correctness; reported alongside baseline for context |
| **Macro-F1** | Equal weighting across classes — critical given class imbalance |
| **Weighted-F1** | Overall F1 weighted by class frequency |
| **Per-class Precision / Recall / F1** | Shows which classes degrade and which remain stable |
| **Confusion matrix** | Visual comparison of T0 (clean) vs T3 (drifted) behaviour |
| **Majority-class baseline** | Trivial benchmark (predict `hangouts` always ≈ 54% accuracy) |

---

## Results

### Random Forest

| Bucket | Accuracy | Macro-F1 | Notes |
|---|---|---|---|
| T0 | 0.6701 | 0.6854 | Held-out test set (n=97) |
| T1 | 0.6833 | 0.6739 | Stable — no drift |
| T2 | 0.4771 | 0.3757 | Moderate drift injected |
| T3 | 0.4271 | 0.3498 | Strong drift — below majority baseline |

**ADWIN drift detected at sample index:** `767`

### XGBoost

| Bucket | Accuracy | Macro-F1 | Notes |
|---|---|---|---|
| T0 | 0.7113 | 0.7117 | Held-out test set (n=97) |
| T1 | 0.7083 | 0.6781 | Stable — no drift |
| T2 | 0.4146 | 0.2949 | Moderate drift — steeper drop than RF |
| T3 | 0.3937 | 0.3308 | Strong drift |

**ADWIN drift detected at sample index:** `671`

### Key Findings

- XGBoost achieves higher accuracy on clean data (T0, T1) but **degrades faster and more sharply** under distribution shift
- Random Forest is more robust under drift, suggesting bagging provides better generalisation under covariate shift
- Macro-F1 drops faster than accuracy in T2/T3 for both models — indicating **minority class collapse** while the majority class (`hangouts`) partially holds up
- T2/T3 accuracy falls **below the majority-class baseline** (~0.54), confirming that a frozen model becomes worse than the trivial predictor under sufficient drift
- ADWIN fires earlier for XGBoost (index 671) than Random Forest (index 767), consistent with XGBoost's faster error rate accumulation — demonstrating that **model choice affects drift detector sensitivity**
- Confusion matrices confirm that under T3, both models retreat toward predicting `hangouts` for ambiguous samples

---

## Drift Detection

**Algorithm:** ADWIN (Adaptive Windowing) via the [`river`](https://riverml.xyz/) library

**Input:** Binary error stream (0 = correct prediction, 1 = incorrect), fed in time order across T0–T3

**Output:** Index in the error stream where a statistically significant shift in error rate is detected

ADWIN at index 671 (XGBoost) corresponds to approximately 94 samples into the T2 window — where 0.3σ noise injection begins. The detector requires a sufficient window to build statistical confidence before alerting, which explains the lag from the T1/T2 boundary.

Neither model's ADWIN detector fired at the T2→T3 transition. This is expected: the incremental degradation from T2 to T3 was smaller in absolute terms (the model had already substantially degraded), falling below ADWIN's statistical threshold. This is noted as a **sensitivity limitation** of single-threshold detectors under gradual drift.

---

## Visualizations

The pipeline produces three output figures saved to `evaluation/`:

| File | Contents |
|---|---|
| `accuracy_drift_plot.png` | Accuracy + Macro-F1 vs time bucket, with majority-class baseline and ADWIN trigger markers |
| `confusion_T0_vs_T3.png` | Side-by-side confusion matrices: T0 (clean) vs T3 (drifted) |
| `drift_error_stream.png` | Cumulative error rate over time with ADWIN detection point marked |

---

## Project Structure

```
encrypted-traffic-drift/
├── data/
│   ├── raw_pcaps/                  # Original PCAP files (not versioned)
│   │   ├── gmail/
│   │   ├── hangouts/
│   │   ├── icq/
│   │   └── netflix/
│   └── processed/
│       ├── packet_records.csv      # Intermediate packet-level records
│       └── flows_features.csv      # Final flow-level feature matrix
├── preprocessing/
│   └── pcap_to_flows.py            # PCAP parsing → packet records (pyshark)
├── features/
│   └── feature_engineering.py     # Packet records → flow feature vectors
├── models/
│   └── train_classifier.py         # RF + XGBoost training and evaluation helpers
├── drift/
│   └── drift_detection.py          # ADWIN wrapper (river)
├── evaluation/
│   └── evaluate_and_plot.py        # Full pipeline: time buckets, metrics, plots
├── main.py                         # End-to-end orchestrator
└── requirements.txt
```

---

## Setup & Usage

### Prerequisites

- Python 3.10+
- [Wireshark / tshark](https://www.wireshark.org/download.html) installed and on system PATH (required for PCAP parsing only)

### Installation

```bash
git clone https://github.com/chetanagaitonde/encrypted-traffic-drift.git
cd encrypted-traffic-drift
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### Running the Pipeline

**Option A — Full pipeline from raw PCAPs:**
```bash
python main.py
```

**Option B — Evaluation only (requires `flows_features.csv`):**
```bash
python evaluation/evaluate_and_plot.py
```

Output plots are saved to `evaluation/`.

### Requirements

```
pyshark==0.6
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.5.1
xgboost==2.1.1
river==0.21.2
matplotlib==3.9.0
tqdm==4.66.4
```

---

## Limitations

- **Synthetic drift:** Distribution shift is simulated via Gaussian perturbation, not derived from real temporal captures. Results reflect the pipeline's behaviour under controlled noise, not a real production drift scenario.
- **Small T0 evaluation set:** Due to the internal 80/20 train-test split within T0, the held-out evaluation set contains approximately 97 samples, giving T0 accuracy higher variance than T1–T3 buckets (n=480 each).
- **Single random seed:** All results use `random_state=42`. Running across multiple seeds (e.g. 0, 42, 123) would provide more stable estimates with confidence intervals.
- **Static dataset:** ISCXVPN2016 was captured in 2016. Traffic patterns, encryption protocols, and application behaviour have changed substantially since then.
- **ADWIN sensitivity:** ADWIN did not fire at the T2→T3 boundary, likely because incremental degradation was below the detector's statistical threshold. Multi-detector approaches (e.g. DDM + ADWIN) could improve coverage.

---

## Future Work

- [ ] Run evaluation across multiple random seeds and report mean ± std
- [ ] Compare additional drift detectors (DDM, Page-Hinkley) against ADWIN
- [ ] Add abrupt and recurring drift simulation scenarios
- [ ] Evaluate deep learning baselines (LSTM, 1D-CNN on packet sequences)
- [ ] Implement cost-aware retraining policy (Phase 2)
- [ ] Replace synthetic drift with naturally-occurring drift using CESNET-TLS-Year22 dataset
- [ ] Deploy as a real-time monitoring dashboard with streaming inference

---

## Tech Stack

| Component | Library |
|---|---|
| Data processing | `pandas`, `numpy` |
| PCAP parsing | `pyshark` (tshark backend) |
| ML classifiers | `scikit-learn`, `xgboost` |
| Drift detection | `river` (ADWIN) |
| Visualization | `matplotlib` |

---

## License

MIT License — see [LICENSE](LICENSE) for details.
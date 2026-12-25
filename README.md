# Hierarchical Darknet Traffic Classification (CIC-Darknet2020)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-189FDD)
![WEKA & Orange](https://img.shields.io/badge/Tools-Python%20%7C%20WEKA%20%7C%20Orange-4CAF50)

End-to-end supervised data mining pipeline for **hierarchical classification of encrypted darknet network traffic** using only statistical flow-level features (without deep packet inspection) on the [CIC-Darknet2020](https://www.unb.ca/cic/datasets/darknet2020.html) dataset.

---

## Overview

Encryption protocols such as **Tor** and **VPN** obscure packet payloads, making payload-based inspection ineffective. This project characterizes encrypted traffic at two hierarchical levels:

1. **Level 1 (`Label_1` — Traffic Anonymity, 4 classes):** `Non-Tor`, `Non-VPN`, `Tor`, `VPN`
2. **Level 2 (`Label_2` — Application Behavior, 8 classes):** `Audio-Streaming`, `Browsing`, `Chat`, `Email`, `File-Transfer`, `P2P`, `Video-Streaming`, `VOIP`

### Pipeline Highlights

- **Deterministic Cleaning & Label Harmonization:** Drops capture-leaking identifiers (`Flow ID`, `Src IP`, `Dst IP`, `Timestamp`), removes division-by-zero `NaN`/`Infinity` records, prunes 15 constant zero-variance columns, deduplicates exact & conflicting-label rows (`158,616` $\rightarrow$ `119,483` unique flows across `64` features), and harmonizes mixed-case `Label_2` strings.
- **Diagnostic Outlier Profiling:** Evaluates `IQR`, `Z-score`, and `IsolationForest` strictly on development folds (`fold_id > 0`). Because `51.75%` of minority `Tor` flows (`0.98%` prevalence) are flagged as multivariate anomalies, valid heavy-tailed flows are preserved rather than deleted.
- **Leak-Free Feature Selection (`64` $\rightarrow$ `18` Consensus Features, `-71.9%`):** Performs collinearity pruning (`|r| > 0.95`, 10 features dropped) and aggregates normalized Borda ranks across **Information Gain**, **Gain Ratio**, **Mutual Information**, **Hall's CFS**, and **RF-RFE** exclusively on `fold_id > 0`.
- **Fold-Isolated Balancing & 10-Fold Stratified CV:** Applies `StandardScaler`, `OneHotEncoder(Protocol)`, and controlled `SMOTE` strictly inside each training fold across 8 models (`ZeroR`, `Logistic Regression`, `C4.5 / Entropy Tree`, `Random Forest`, `XGBoost`, `k-NN`, `Linear SVM`, `RBF SVM`).
- **Statistical Rigor & Explainability:** Includes Nadeau–Bengio paired corrected resampled t-tests (matching WEKA `PairedCorrectedTTester`, $\alpha = 0.05$), Wilcoxon signed-rank tests, 95% bootstrap CIs, hierarchical slice analysis, port ablation, C4.5 decision rules, and SHAP explanations.

---

## Key Experimental Results (10-Fold Stratified CV)

### Level 1 — Traffic Anonymity (4 Classes)

| Model | Acc (All 64) | Acc (Selected 18) | Macro-F1 (All 64) | Macro-F1 (Selected 18) | Training Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ZeroR / Majority Baseline | 0.5992 | 0.5992 | 0.1874 | 0.1874 | 0.95× |
| Logistic Regression | 0.8820 | 0.7128 | 0.7720 | 0.5486 | 5.08× |
| C4.5 / Entropy Tree | 0.9798 | 0.9792 | 0.9559 | 0.9479 | 2.91× |
| **Random Forest** | 0.9837 | **0.9828** | 0.9606 | **0.9534** | **1.80×** |
| **XGBoost** | **0.9847** | 0.9820 | **0.9650** | 0.9507 | **1.51×** |
| k-NN (Euclidean) | 0.9631 | 0.9668 | 0.9087 | 0.9075 | 1.29× |
| SVM (RBF Kernel) | 0.9353 | 0.9239 | 0.8428 | 0.8294 | 2.26× |

### Level 2 — Application Behavior (8 Classes)

| Model | Acc (All 64) | Acc (Selected 18) | Macro-F1 (All 64) | Macro-F1 (Selected 18) | Training Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ZeroR / Majority Baseline | 0.2738 | 0.2738 | 0.0537 | 0.0537 | 0.95× |
| Logistic Regression | 0.6353 | 0.5468 | 0.4601 | 0.3929 | 2.89× |
| C4.5 / Entropy Tree | 0.8840 | 0.8662 | 0.8109 | 0.7994 | 3.61× |
| **Random Forest** | 0.8875 | **0.8727** | 0.8175 | **0.8094** | **1.76×** |
| **XGBoost** | **0.8897** | 0.8693 | **0.8186** | 0.8029 | **1.45×** |
| k-NN (Euclidean) | 0.8497 | 0.8165 | 0.7888 | 0.7380 | 1.17× |
| SVM (RBF Kernel) | 0.7616 | 0.7334 | 0.6365 | 0.6059 | 1.61× |

> **Compact 18-Feature Consensus Subset:**
> `Idle Max`, `Idle Min`, `Flow IAT Min`, `Dst Port`, `Fwd Header Length`, `Total Length of Fwd Packet`, `Fwd Packet Length Max`, `Flow Bytes/s`, `Fwd Seg Size Min`, `Fwd Packets/s`, `Bwd Packet Length Min`, `Fwd Packet Length Min`, `Packet Length Max`, `Packet Length Min`, `FWD Init Win Bytes`, `Flow IAT Max`, `Bwd Packets/s`, `Packet Length Mean`.

---

## Repository Structure

```text
.
├── src/
│   ├── cleaning.py             # Deterministic cleaning, label harmonization & outlier diagnostics
│   ├── run_cleaning.py         # CLI entrypoint for Phase 1
│   ├── feature_selection.py    # Collinearity pruning (|r| > 0.95) & 18-feature Borda consensus
│   ├── export_arff.py          # Validated WEKA .arff & Orange .csv dataset exporter
│   ├── pipelines.py            # Fold-isolated scaling, Protocol OHE & controlled SMOTE
│   ├── metrics.py              # Classification metrics, bootstrap CIs & Nadeau-Bengio t-test
│   ├── run_experiments.py      # Ablations, inner tuning & outer 10-fold Stratified CV
│   ├── run_evaluation.py       # Comparison tables, slice analysis, cascade, SHAP & figures
│   └── generate_notebooks.py   # Reproducible notebook generator
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb
│   ├── 02_feature_selection.ipynb
│   ├── 03_modeling_trees_boosting.ipynb
│   ├── 04_modeling_svm_knn.ipynb
│   └── 05_evaluation_and_shap.ipynb
├── weka_orange/
│   ├── WEKA_ORANGE_RUNBOOK.md  # Step-by-step WEKA 3.8+ & Orange 3 reproduction guide
│   └── orange_pipeline_demo.ows
├── requirements.txt
└── .gitignore
```

---

## Quickstart

### 1. Environment Setup

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

> **macOS note:** XGBoost requires OpenMP (`brew install libomp`).

### 2. Download the Dataset

Download `Darknet.CSV` from the [UNB CIC-Darknet2020 portal](https://www.unb.ca/cic/datasets/darknet2020.html) (or a verified Kaggle mirror) and place it at:

```text
data/raw/Darknet.CSV
```

### 3. Run the Full Pipeline

```bash
# 1. Clean data, harmonize labels & run outlier diagnostics
.venv/bin/python -m src.run_cleaning

# 2. Collinearity pruning, 18-feature consensus selection & ARFF/CSV export
.venv/bin/python -m src.feature_selection
.venv/bin/python -m src.export_arff

# 3. Ablations, hyperparameter tuning & 10-fold Stratified CV
.venv/bin/python -u -m src.run_experiments

# 4. Statistical tests, slice analysis, SHAP explanations & figures
.venv/bin/python -u -m src.run_evaluation
```

All generated intermediate files (`data/`), evaluation tables (`reports/tables/`), and figures (`reports/figures/`) are written locally and excluded from version control via `.gitignore`.

### 4. WEKA & Orange 3 Reproduction

After running `src.export_arff`, follow [weka_orange/WEKA_ORANGE_RUNBOOK.md](weka_orange/WEKA_ORANGE_RUNBOOK.md) to run `FilteredClassifier` (`Standardize` + `SMOTE`) and `PairedCorrectedTTester` in WEKA 3.8+, or open `weka_orange/orange_pipeline_demo.ows` in Orange 3.

---

## References

1. A. Habibi Lashkari, G. Kaur, and A. Rahali, *"DIDarknet: A contemporary approach to detect and characterize the darknet traffic using deep image learning,"* Proc. ICCNS, 2020.
2. N. Rust-Nguyen, S. Sharma, and M. Stamp, *"Darknet traffic classification and adversarial attacks using machine learning,"* Computers & Security, vol. 127, 2023.
3. M. C. Marim et al., *"Darknet traffic detection and characterization with models based on decision trees and neural networks,"* Intelligent Systems with Applications, vol. 18, 2023.
4. Canadian Institute for Cybersecurity, *CIC-Darknet2020 Dataset*, University of New Brunswick, 2020.

"""Generate the 5 storytelling Jupyter notebooks adhering to ML & Notebook guidance."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def _md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def _code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def _save_nb(cells: list, path: Path) -> None:
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        nbf.write(nb, fh)


def build_nb01() -> list:
    return [
        _md(
            """# 01 — Exploratory Data Analysis, Deterministic Cleaning & Outlier Diagnostics
**Objective:** Audit the raw CIC-Darknet2020 (`Darknet.CSV`) schema (`158,616 × 85`), execute deterministic cleaning and hierarchical label harmonization (`Label-1` and `Label-2`), and characterize heavy-tailed network burst outliers using IQR, Z-score, and Isolation Forest without discarding valid darknet traffic."""
        ),
        _code(
            """%matplotlib inline
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid", context="notebook")
ROOT = Path("..").resolve()
with open(ROOT / "data/interim/cleaning_report.json") as fh:
    report = json.load(fh)

funnel_df = pd.read_csv(ROOT / "reports/tables/cleaning_funnel.csv")
crosstab_df = pd.read_csv(ROOT / "reports/tables/hierarchical_class_crosstab.csv")
outlier_df = pd.read_csv(ROOT / "reports/tables/outlier_diagnostics_by_class.csv")
df = pd.read_parquet(ROOT / "data/interim/darknet_cleaned.parquet")

print(f"Raw shape: {report['raw_shape']} | Cleaned shape: {report['cleaned_shape']} ({report['n_cleaned_features']} features)")
print("SHA-256:", report["sha256"])
display(funnel_df)"""
        ),
        _md(
            """### Cleaning Funnel Analysis
- Starting from **158,616 flows × 85 columns**, dropping the 4 lab-identifying columns (`Flow ID`, `Src IP`, `Dst IP`, `Timestamp`) prevents memorization of capture dates (ISCXTor2016 vs. ISCXVPN2016) and laboratory IP endpoints.
- **50 rows (`0.0315%`)** contained `NaN` or `Infinity` values (`52` Inf cells, `48` NaN cells; `48 Non-Tor`, `2 Non-VPN`, `0 Tor`) caused by zero-duration flows in `Flow Bytes/s` and `Flow Packets/s` and were safely dropped.
- **15 constant zero-variance columns** (e.g., `Bwd PSH Flags`, `Fwd/Bwd URG Flags`, `URG/CWE/ECE Flag Count`, `Active Mean/Std/Max/Min`) were pruned, leaving **64 informative attributes**.
- Removing **39,039 exact duplicate rows** and **44 conflicting-label duplicates** produced **119,483 clean unique flows** (`1,173` Tor flows = `0.98%`)."""
        ),
        _code(
            """print("Raw Label-1 values:", report["raw_label1_values"])
print("Raw Label-2 values:", report["raw_label2_values"])
display(crosstab_df)

fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
l1_order = ["Non-Tor", "Non-VPN", "Tor", "VPN"]
l2_order = ["Audio-Streaming", "Browsing", "Chat", "Email", "File-Transfer", "P2P", "Video-Streaming", "VOIP"]

l1_counts = df["Label_1"].value_counts().reindex(l1_order)
axes[0].bar(l1_counts.index, l1_counts.values, color=sns.color_palette("colorblind", 4))
axes[0].set_yscale("log")
axes[0].set_title("Label-1 Distribution (Log Scale)", fontweight="bold")
axes[0].set_ylabel("Flow Count (log)")
for i, v in enumerate(l1_counts.values):
    axes[0].text(i, v * 1.15, f"{v:,}\\n({100*v/len(df):.2f}%)", ha="center", va="bottom", fontsize=9)
axes[0].set_ylim(top=l1_counts.max() * 3.2)

l2_counts = df["Label_2"].value_counts().sort_values(ascending=True)
axes[1].barh(l2_counts.index, l2_counts.values, color=sns.color_palette("tab10", 8))
axes[1].set_title("Label-2 Application Distribution", fontweight="bold")
axes[1].set_xlabel("Flow Count")
for i, v in enumerate(l2_counts.values):
    axes[1].text(v + 400, i, f"{v:,}", va="center", fontsize=9)
axes[1].set_xlim(right=l2_counts.max() * 1.18)

ct = pd.crosstab(df["Label_1"], df["Label_2"]).reindex(index=l1_order, columns=l2_order, fill_value=0)
sns.heatmap(ct, annot=True, fmt="d", cmap="YlGnBu", ax=axes[2], cbar_kws={"label": "Flows"})
axes[2].set_title("Hierarchical Label-1 x Label-2 Matrix", fontweight="bold")
axes[2].tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.show()"""
        ),
        _md(
            """### Label Harmonization & Imbalance Structure
- Inconsistent `Label-2` capitalization (`AUDIO-STREAMING`, `File-transfer`, `Video-streaming`) and `NonVPN` in `Label-1` were canonically collapsed into **4 `Label-1` classes** and **8 `Label-2` classes**.
- **Severe Class Imbalance:** `Non-Tor` accounts for `71,599` flows (`59.92%`), whereas `Tor` has only `1,173` flows (`0.98%`, a 61:1 imbalance ratio).
- **Sub-regime Sparsity:** Only `Tor` spans all 8 application categories (with `Email` at `13` flows and `Chat` at `63`), while `Non-VPN` and `VPN` contain 6 categories (`0` Browsing, `0` P2P) and `Non-Tor` contains `0` VOIP flows."""
        ),
        _code(
            """display(outlier_df)

fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))
plot_df = df[["Label_1", "Flow Duration", "Average Packet Size"]].copy()
plot_df["log1p_duration"] = np.log1p(np.clip(plot_df["Flow Duration"], 0, None))
plot_df["log1p_pkt_size"] = np.log1p(np.clip(plot_df["Average Packet Size"], 0, None))

sns.boxplot(data=plot_df, x="Label_1", y="log1p_duration", hue="Label_1", palette="colorblind", legend=False, ax=axes[0])
axes[0].set_title("log1p(Flow Duration) by Anonymity Class", fontweight="bold")
axes[0].set_ylabel("log1p(Microseconds)")

sns.boxplot(data=plot_df, x="Label_1", y="log1p_pkt_size", hue="Label_1", palette="colorblind", legend=False, ax=axes[1])
axes[1].set_title("log1p(Average Packet Size) by Anonymity Class", fontweight="bold")
axes[1].set_ylabel("log1p(Bytes)")

with open(ROOT / "data/interim/feature_sets.json") as fh:
    sel18 = json.load(fh)["consensus_18_features"]
sample_df = pd.concat(
    [df.loc[df["Label_1"] == c].sample(min(int((df["Label_1"] == c).sum()), 1000), random_state=42) for c in l1_order],
    ignore_index=True,
)
coords = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(sample_df[sel18]))
pca_df = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "Label_1": sample_df["Label_1"].values})
sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="Label_1", style="Label_1", alpha=0.55, s=22, palette="colorblind", ax=axes[2])
axes[2].set_title("2D PCA Projection (Stratified Sample)", fontweight="bold")
axes[2].set_xlim(np.percentile(coords[:, 0], 1), np.percentile(coords[:, 0], 99))
axes[2].set_ylim(np.percentile(coords[:, 1], 1), np.percentile(coords[:, 1], 99))
plt.tight_layout()
plt.show()"""
        ),
        _md(
            """### Outlier Diagnostics Interpretation
- Network flow statistics follow heavy-tailed Pareto ("mice vs. elephant flow") distributions: `1.5 * IQR` flags `86.36%–98.72%` of flows across classes if applied blindly across all 64 dimensions.
- Crucially, `IsolationForest(contamination=0.01)` (fit strictly on `fold_id > 0`) flags **51.75% of all `Tor` flows** (`41.94%` flagged by `|Z| > 3` on 5+ features), versus only `0.42%` of `Non-Tor` and `0.41%` of `VPN`.
- Therefore, outlier detection must remain **diagnostic rather than destructive**: removing flagged statistical outliers would erase over half of the already scarce `Tor` minority class."""
        ),
        _md(
            """### Q&A
- **How clean is `Darknet.CSV` and what preprocessing was required?** Raw `Darknet.CSV` (`158,616 × 85`) required stripping label inconsistencies (`NonVPN`, uppercase/mixed-case `Label-2`), dropping 4 capture-leaking identifiers, dropping 50 `NaN`/`Infinity` rows (`0.0315%`), removing 15 constant columns, and deduplicating `39,039` exact and `44` conflicting-label rows to yield `119,483 × 67` (`64` features + 2 labels + `fold_id`).
- **Should statistical outliers be removed?** No. Because `51.75%` of `Tor` flows are flagged as multivariate anomalies by Isolation Forest relative to `Non-Tor`, retaining heavy-tailed burst flows is essential.

### Data Analysis Key Findings
- Unique cleaned dataset holds **119,483 flows** across **64 features** with zero `NaN` or `Inf` values.
- `Label-1` imbalance spans **71,599 `Non-Tor` (59.92%)** down to **1,173 `Tor` (0.98%)**.
- `Label-2` spans **32,711 `Browsing`** down to **3,564 `VOIP`**, with `Tor` being the only layer covering all 8 applications.

### Insights or Next Steps
- Keep all valid heavy-tailed flows intact and address class imbalance exclusively inside training folds using controlled SMOTE.
- Proceed to collinearity pruning (`|r| > 0.95`) and multi-method consensus feature selection on `fold_id > 0` in Notebook 02."""
        ),
    ]


def build_nb02() -> list:
    return [
        _md(
            """# 02 — Leak-Free Collinearity Pruning & Consensus Feature Selection
**Objective:** Remove redundant collinear features (`|r| > 0.95`) strictly on development folds (`fold_id > 0`), rank the remaining features via Information Gain, Gain Ratio, Mutual Information, Symmetrical Uncertainty CFS, and RF-RFE for both `Label-1` and `Label-2`, and construct a unified **18-feature consensus subset**."""
        ),
        _code(
            """%matplotlib inline
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
ROOT = Path("..").resolve()
pruned_df = pd.read_csv(ROOT / "reports/tables/collinearity_pruned_pairs.csv")
ranks_df = pd.read_csv(ROOT / "reports/tables/feature_selection_rankings.csv")
corr_full = pd.read_parquet(ROOT / "data/interim/pearson_corr_train.parquet")
with open(ROOT / "data/interim/feature_sets.json") as fh:
    fsets = json.load(fh)

print(f"All cleaned features: {len(fsets['all_cleaned_features'])}")
print(f"Collinear pairs dropped (|r| > 0.95): {len(pruned_df)}")
print(f"Non-collinear candidate pool: {len(fsets['non_collinear_features'])}")
display(pruned_df)"""
        ),
        _md(
            """### Collinearity Pruning (`|r| > 0.95` on `fold_id > 0`)
- **10 redundant features** exceeded `|r| = 0.95` and were pruned in favor of the twin carrying higher mean Information Gain across `Label-1` and `Label-2`.
- Examples include exact mathematical identities (`Bwd Segment Size Avg` vs. `Bwd Packet Length Mean`, `r = 1.0`; `Fwd Segment Size Avg` vs. `Fwd Packet Length Mean`, `r = 1.0`), packet/byte mirrors (`Average Packet Size` vs. `Packet Length Mean`, `r = 0.9934`), and header/count mirrors (`Total Fwd Packet` vs. `Fwd Header Length`, `r = 0.9806`)."""
        ),
        _code(
            """sel18 = fsets["consensus_18_features"]
print("Consensus 18 features:", sel18)
display(ranks_df.head(20)[["consensus_rank", "feature", "borda_label1", "borda_label2", "consensus_score", "in_cfs_label1", "in_cfs_label2"]])

fig, axes = plt.subplots(1, 2, figsize=(19, 7.2))
sns.heatmap(corr_full.loc[sel18, sel18], cmap="coolwarm", vmin=0, vmax=1, square=True, ax=axes[0], cbar_kws={"label": "|Pearson r|"})
axes[0].set_title("Post-Pruning |r| Heatmap (18 Consensus Features)", fontweight="bold")
axes[0].tick_params(axis="x", rotation=45)

top20 = ranks_df.head(20).iloc[::-1]
y_pos = np.arange(len(top20))
axes[1].barh(y_pos - 0.18, top20["borda_label1"], height=0.35, label="Label-1 Borda Score", color="#1b9e77")
axes[1].barh(y_pos + 0.18, top20["borda_label2"], height=0.35, label="Label-2 Borda Score", color="#d95f02")
axes[1].set_yticks(y_pos)
axes[1].set_yticklabels(top20["feature"], fontsize=9)
axes[1].axhline(1.5, color="black", linestyle="--", linewidth=1, label="Top-18 Cutoff")
axes[1].set_title("Top-20 Consensus Feature Selection Rankings", fontweight="bold")
axes[1].set_xlabel("Normalized Borda Score (IG, GR, CFS, MI, RFE)")
axes[1].legend(loc="lower right")
plt.tight_layout()
plt.show()"""
        ),
        _md(
            """### Consensus Subset Interpretation & Physical Flow Semantics
- Aggregating normalized Borda ranks across all 5 selectors (`IG`, `Gain Ratio`, `CFS`, `MI`, `RF-RFE`) and both hierarchy levels produces a compact **18-feature consensus subset** (`71.9%` dimensionality reduction from `64` features).
- **Top Consensus Features & Protocol Mechanics:**
  - `Idle Max` (`0.9377`), `Idle Min` (`0.8943`), `Flow IAT Max` (`0.7358`), and `Flow IAT Min` (`0.8434`): capture inter-burst silence, Tor circuit keep-alives, and streaming cadence.
  - `Dst Port` (`0.8226` overall, `#1`/`#2` for `Label-2`): isolates service ports (`443`, `80`, `53`, `9001`), while `FWD Init Win Bytes` (`0.7434`, `0.9245` on `Label-1`) distinguishes OS/VPN/Tor TCP stack buffer negotiations.
  - `Fwd Header Length`, `Fwd Seg Size Min`, `Total Length of Fwd Packet`, `Packet Length Max/Min/Mean`, and directional rates (`Flow Bytes/s`, `Fwd/Bwd Packets/s`): reflect Tor's fixed 512-byte cell padding and VPN encapsulation header overhead."""
        ),
        _md(
            """### Q&A
- **How many features remain after collinearity pruning and consensus ranking?** Starting from `64` cleaned features, `10` collinear attributes (`|r| > 0.95`) were removed (`54` remaining), and the top **18 consensus features** were selected strictly on `fold_id > 0` (`fold_id == 0` remained 100% unseen).
- **Do `Label-1` and `Label-2` prioritize different features?** Yes: `FWD Init Win Bytes` (`0.9245` vs. `0.5623`) and `Fwd Seg Size Min` (`0.8755` vs. `0.6566`) dominate `Label-1` anonymity detection, whereas `Dst Port` (`0.9849` vs. `0.6604`) dominates `Label-2` application profiling.

### Data Analysis Key Findings
- Collinearity pruning dropped `10` redundant mirrors (e.g., `Bwd Segment Size Avg`, `Average Packet Size`, `Total Fwd Packet`).
- `Idle Max` (`0.9377`), `Idle Min` (`0.8943`), `Flow IAT Min` (`0.8434`), and `Dst Port` (`0.8226`) achieved the highest overall hierarchical consensus scores.

### Insights or Next Steps
- Export synchronized `.arff` and `.csv` datasets for both `All 64` and `Selected 18` feature sets for Python, WEKA, and Orange.
- Benchmark tree ensembles and distance/kernel classifiers on both feature sets in Notebooks 03 and 04."""
        ),
    ]


def build_nb03() -> list:
    return [
        _md(
            """# 03 — Tree & Boosting Models (Baselines, C4.5, Random Forest, XGBoost)
**Objective:** Evaluate leak-free scaling + controlled SMOTE ablations and compare Baselines (`ZeroR`, `Logistic Regression`), `C4.5 / Entropy Decision Tree`, `Random Forest`, and `XGBoost` across 10-fold Stratified Cross-Validation for `Label-1` and `Label-2`."""
        ),
        _code(
            """%matplotlib inline
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
ROOT = Path("..").resolve()
ablation_df = pd.read_csv(ROOT / "reports/tables/scaler_smote_ablation.csv")
summary_df = pd.read_csv(ROOT / "reports/tables/cv_summary_metrics.csv")
fold_df = pd.read_csv(ROOT / "reports/tables/cv_fold_metrics.csv")

print("=== SMOTE & Scaler Ablation Results ===")
display(ablation_df)"""
        ),
        _md(
            """### SMOTE Ratio & Scaling Ablation Insights
- On `Label_2`, **Controlled SMOTE** (`RF_controlled`: `0.7926` Macro-F1 in `0.878s`) outperformed both no oversampling (`RF_none`: `0.7892` Macro-F1) and full 100% equalization (`RF_full`: `0.7842` Macro-F1 in `2.015s`, >2× slower).
- On `SVM_RBF`, `StandardScaler` (`0.7155` Acc / `0.5827` Macro-F1) outperformed `MinMaxScaler` (`0.6535` Acc / `0.4859` Macro-F1) because extreme heavy-tailed traffic squeezes normal flows near zero under min–max normalization."""
        ),
        _code(
            """tree_keys = ["Dummy_Majority", "Logistic_Regression", "DecisionTree_C45", "RandomForest", "XGBoost"]
t_sum = summary_df[summary_df["model_key"].isin(tree_keys)].copy()
display(t_sum[["target", "feature_set", "model_name", "acc_mean", "acc_std", "macro_f1_mean", "macro_f1_std", "train_time_total_s", "infer_ms_per_1k_mean"]])

fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
plot_keys = ["Logistic_Regression", "DecisionTree_C45", "RandomForest", "XGBoost"]
for ax, tgt in zip(axes, ("Label_1", "Label_2")):
    sub = t_sum[(t_sum["target"] == tgt) & (t_sum["model_key"].isin(plot_keys))]
    sns.barplot(data=sub, x="model_key", y="macro_f1_mean", hue="feature_set", order=plot_keys, palette="Set2", ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title(f"{tgt}: Tree & Baseline 10-Fold Macro-F1", fontweight="bold")
    ax.set_ylabel("Macro-F1")
    ax.set_xlabel("Model")
    ax.tick_params(axis="x", rotation=15)
plt.tight_layout()
plt.show()"""
        ),
        _md(
            """### Tree & Boosting Model Comparison
- **Label-1 (Anonymity):** On all 64 features, `XGBoost` leads at **98.47% Accuracy / 0.9650 Macro-F1** (`43.72s` total 10-fold train), followed closely by `Random Forest` (**98.37% / 0.9606**) and `C4.5 / Entropy Tree` (**97.98% / 0.9559**). With only 18 consensus features, `Random Forest` achieves **98.28% Accuracy / 0.9534 Macro-F1** (`1.80×` faster) and `C4.5` achieves **97.92% / 0.9479** (`2.91×` faster, `0.113 ms/1k` inference latency).
- **Label-2 (Application):** On all 64 features, `XGBoost` reaches **88.97% Accuracy / 0.8186 Macro-F1** and `Random Forest` reaches **88.75% / 0.8175**. On 18 features, `Random Forest` edges out `XGBoost` (**87.27% / 0.8094** vs. **86.93% / 0.8029**) and trains `1.76×` faster, while `C4.5` trains `3.61×` faster (`6.33s` total vs. `22.82s`).
- Both tree ensembles smash the `ZeroR` (`59.92%` / `27.38%` Acc) and `Logistic Regression` (`88.20%` / `63.53%` Acc) baselines."""
        ),
        _code(
            """rules_text = (ROOT / "reports/tables/c45_top_decision_rules.txt").read_text(encoding="utf-8")
print(rules_text[:2800])"""
        ),
        _md(
            """### C4.5 / Entropy Decision Rule Inspection (Critical Domain Finding)
- Inspecting the unscaled physical thresholds of the top C4.5 rules exposes an important CICFlowMeter dataset artifact: splits around `Idle Max <= 1.435e15` ($\approx 1.435 \times 10^{15}\,\mu\text{s}$, corresponding to July 2015 UNIX epoch microseconds) occur when idle-time accumulators record raw epoch timestamps on single-burst sessions.
- Below that threshold, physically meaningful features (`Packet Length Max`, `FWD Init Win Bytes`, `Fwd Seg Size Min`, `Bwd Packet Length Min`, `Bwd Packets/s`, and `Dst Port`) cleanly separate `VPN`, `Non-VPN`, `Non-Tor`, and applications."""
        ),
        _md(
            """### Q&A
- **Which tree-based algorithm performed best across the hierarchy?** `XGBoost` achieved the top accuracy and Macro-F1 on 64 features (`98.47%` / `0.9650` on `Label-1`; `88.97%` / `0.8186` on `Label-2`), whereas `Random Forest` led on the compact 18-feature subset (`98.28%` / `0.9534` on `Label-1`; `87.27%` / `0.8094` on `Label-2`).
- **How effective is the 18-feature reduction for tree models?** Accuracy drops by less than `0.1–1.5 percentage points` (`< 0.015` Macro-F1) while delivering **1.45×–3.61× training speedups**.

### Data Analysis Key Findings
- Controlled fold-isolated SMOTE improved `Label-2` Macro-F1 over unresampled and over-sampled full SMOTE while halving training time.
- Top C4.5 decision rules revealed both genuine protocol signatures (`FWD Init Win Bytes`, `Fwd Seg Size Min`, `Dst Port`) and a CICFlowMeter UNIX-epoch `Idle Max` artifact.

### Insights or Next Steps
- Compare these non-linear tree ensembles against distance (`k-NN`) and kernel (`SVM`) classifiers in Notebook 04 to measure how feature reduction impacts runtime-bound models."""
        ),
    ]


def build_nb04() -> list:
    return [
        _md(
            """# 04 — Distance & Kernel Classifiers (k-NN, Linear & RBF SVM)
**Objective:** Analyze `k-NN (Euclidean)` and `SVM` (`Linear SGD Reference` and `RBF Kernel`) under leak-free standardization and controlled SMOTE across 10-fold Stratified CV, focusing on scaling sensitivity and dimensionality-driven runtime savings."""
        ),
        _code(
            """%matplotlib inline
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
ROOT = Path("..").resolve()
summary_df = pd.read_csv(ROOT / "reports/tables/cv_summary_metrics.csv")
ablation_df = pd.read_csv(ROOT / "reports/tables/scaler_smote_ablation.csv")

dk_keys = ["Logistic_Regression", "kNN", "SVM_Linear", "SVM_RBF"]
dk_sum = summary_df[summary_df["model_key"].isin(dk_keys)].copy()
display(dk_sum[["target", "feature_set", "model_name", "acc_mean", "macro_f1_mean", "train_time_total_s", "infer_ms_per_1k_mean"]])
display(ablation_df[ablation_df["ablation_group"] != "smote_ratio"])"""
        ),
        _md(
            """### Distance & Kernel Behavior Under High-Dimensional Skewed Traffic
- Linear separators (`Logistic Regression` and `Linear SVM`) struggle with non-linear encrypted traffic boundaries (`54.7%–63.5%` Acc on `Label-2` and `71.3%–88.2%` on `Label-1`), confirming that darknet protocol behaviors require non-linear decision surfaces.
- `k-NN (Euclidean)` achieves **96.31% Acc / 0.9087 Macro-F1** on `Label-1 (All 64)` and **improves in accuracy to 96.68% (`+0.37 pp`)** on `Selected 18`, demonstrating classic mitigation of the curse of dimensionality.
- `SVM (RBF Kernel)` outperforms linear SVM by **+6.3 pp to +17.7 pp** on `Label-1` (`93.53%` All / `92.39%` Selected) and **+14.8 pp to +21.0 pp** on `Label-2` (`76.16%` All / `73.34%` Selected)."""
        ),
        _code(
            """fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
dk_plot = dk_sum[dk_sum["model_key"].isin(["kNN", "SVM_Linear", "SVM_RBF"])]
sns.barplot(data=dk_plot, x="model_key", y="macro_f1_mean", hue="target", palette="Set1", ax=axes[0])
axes[0].set_ylim(0, 1.05)
axes[0].set_title("Distance & Kernel Macro-F1 by Target", fontweight="bold")
axes[0].set_ylabel("Mean 10-Fold Macro-F1")

inf_sub = dk_sum[dk_sum["model_key"].isin(["kNN", "SVM_RBF"])].copy()
inf_sub["label"] = inf_sub["model_key"] + " (" + inf_sub["target"] + ")"
sns.barplot(data=inf_sub, x="label", y="infer_ms_per_1k_mean", hue="feature_set", palette="muted", ax=axes[1])
axes[1].set_title("Inference Latency Drop (64 -> 18 Features)", fontweight="bold")
axes[1].set_ylabel("Inference Latency (ms / 1,000 flows)")
axes[1].tick_params(axis="x", rotation=15)
plt.tight_layout()
plt.show()"""
        ),
        _md(
            """### Inference Latency & Operational Viability Trade-off
- Reducing features from `64` to `18` cuts `k-NN` inference latency from **128.16 ms** to **77.73 ms per 1,000 flows** (`1.65×` faster) on `Label-1` and from **123.49 ms** to **77.23 ms** on `Label-2`.
- Even more dramatically, `SVM (RBF)` inference latency drops from **565.25 ms** to **196.23 ms per 1,000 flows** (`2.88×` faster) on `Label-1` and from **1,226.11 ms** to **574.57 ms** (`2.13×` faster) on `Label-2`—yet both remain orders of magnitude slower at inference than `XGBoost` (`2.30–4.63 ms/1k`) and `C4.5` (`0.11–0.13 ms/1k`)."""
        ),
        _md(
            """### Q&A
- **How do `k-NN` and `SVM (RBF)` compare against tree ensembles?** `k-NN` (`96.68%` Acc on `Label-1`, `81.65%` on `Label-2` with 18 features) is competitive on anonymity detection but trails `Random Forest` and `XGBoost` by `5.6–6.0 pp` in `Label-2` accuracy and `7–10×` in inference speed. `SVM (RBF)` trails trees further (`92.39%` / `73.34%`) due to multi-class class-overlap and bounded training-cap constraints.
- **Did feature selection help distance/kernel methods?** Yes: `k-NN` gained accuracy (`+0.37 pp` on `Label-1`) while cutting inference latency by ~`39%`, and `SVM (RBF)` cut training time up to `2.26×` and inference latency up to `2.88×`.

### Data Analysis Key Findings
- `StandardScaler` is strictly superior to `MinMaxScaler` for heavy-tailed network flows on RBF SVM (`+0.097` Macro-F1 in ablation).
- `k-NN (Euclidean)` on 18 features achieved **96.68% Accuracy** (`p = 0.0008` `v` improvement over 64 features on `Label-1`).

### Insights or Next Steps
- Combine all 8 classifiers in Notebook 05 for the mandatory All-vs-Selected table, WEKA paired corrected t-tests, hierarchical `Tor`/`VPN` slice analysis, and SHAP explainability."""
        ),
    ]


def build_nb05() -> list:
    return [
        _md(
            """# 05 — Comparative Evaluation, Significance Testing, Hierarchical Slices & SHAP
**Objective:** Synthesize the mandatory All-Features vs. Selected-18 comparison table, WEKA Nadeau-Bengio paired corrected t-tests and Wilcoxon tests, row-normalized confusion matrices, `Label-2` performance sliced by `Label-1` anonymity layer, two-stage cascade check, port ablation, and SHAP explanations."""
        ),
        _code(
            """%matplotlib inline
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

sns.set_theme(style="whitegrid", context="notebook")
ROOT = Path("..").resolve()
comp_df = pd.read_csv(ROOT / "reports/tables/mandatory_all_vs_selected_comparison.csv")
pair_df = pd.read_csv(ROOT / "reports/tables/pairwise_model_significance.csv")
slice_df = pd.read_csv(ROOT / "reports/tables/hierarchical_slice_analysis.csv")
casc_df = pd.read_csv(ROOT / "reports/tables/hierarchical_cascade_comparison.csv")
port_df = pd.read_csv(ROOT / "reports/tables/port_ablation_check.csv")
shap_df = pd.read_csv(ROOT / "reports/tables/shap_top_features.csv")
pc1 = pd.read_csv(ROOT / "reports/tables/per_class_metrics_label_1.csv")
pc2 = pd.read_csv(ROOT / "reports/tables/per_class_metrics_label_2.csv")

print("=== Mandatory All-Features vs. Selected-18 Comparison Table ===")
display(comp_df)"""
        ),
        _md(
            """### Mandatory Comparison & WEKA Statistical Significance
- **Compactness vs. Accuracy:** Across 18 features (`71.9%` fewer inputs), `Random Forest` loses only `0.09 pp` Accuracy on `Label-1` (`98.37% -> 98.28%`) and `1.48 pp` on `Label-2` (`88.75% -> 87.27%`), while speeding up training `1.80×` and `1.76×`. `C4.5` speeds up `2.91×` (`Label-1`) and `3.61×` (`Label-2`).
- **Statistical Significance (`WEKA PairedCorrectedTTester`, $\\alpha = 0.05$):** Because 10-fold CV variance across `119k` flows is tiny (`std ~ 0.001–0.003`), small `0.1–1.5 pp` deltas register as statistically significant (`*`), except `k-NN` on `Label-1` which shows a statistically significant **accuracy gain (`v`, `p = 0.0008`)** and `SVM-RBF` on `Label-1` which shows a statistical tie (`-`, `p = 0.2993`)."""
        ),
        _code(
            """print("=== Per-Class Metrics: Label-1 (Selected 18) ===")
display(pc1[pc1["Feature_Set"] == "Selected_18"])
print("=== Two-Stage Hierarchical Cascade Check ===")
display(casc_df)
print("=== Port Ablation Sensitivity Check (Hold-out Fold 0) ===")
display(port_df)

oof1 = pd.read_parquet(ROOT / "data/interim/oof_predictions_label_1.parquet")
oof2 = pd.read_parquet(ROOT / "data/interim/oof_predictions_label_2.parquet")
l1_classes = ["Non-Tor", "Non-VPN", "Tor", "VPN"]
l2_classes = ["Audio-Streaming", "Browsing", "Chat", "Email", "File-Transfer", "P2P", "Video-Streaming", "VOIP"]

fig, axes = plt.subplots(1, 2, figsize=(17, 6.2))
cm1 = confusion_matrix(oof1["y_true"], oof1["pred__RandomForest__Selected_18"], normalize="true") * 100.0
sns.heatmap(cm1, annot=True, fmt=".1f", cmap="Blues", xticklabels=l1_classes, yticklabels=l1_classes, ax=axes[0], cbar_kws={"label": "Row %"})
axes[0].set_title("Label-1 Confusion Matrix (%) — Random Forest (Selected 18)", fontweight="bold")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("True")

cm2 = confusion_matrix(oof2["y_true"], oof2["pred__RandomForest__Selected_18"], normalize="true") * 100.0
sns.heatmap(cm2, annot=True, fmt=".1f", cmap="Blues", xticklabels=l2_classes, yticklabels=l2_classes, ax=axes[1], cbar_kws={"label": "Row %"})
axes[1].set_title("Label-2 Confusion Matrix (%) — Random Forest (Selected 18)", fontweight="bold")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("True")
axes[1].tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.show()"""
        ),
        _md(
            """### Per-Class, Cascade & Port Sensitivity Findings
- **Minority `Tor` Detection:** Even at `0.98%` prevalence (`1,173` flows), `XGBoost (All 64)` achieves `0.9336 F1` (`95.23% Recall`), and `Random Forest (Selected 18)` achieves `0.8938 F1` (`92.58% Recall`). Primary `Label-1` confusion occurs between `VPN` and `Non-VPN` (`~3–5%` mutual overlap), while `Non-Tor` reaches `99.89%–99.94% F1`.
- **Two-Stage Cascade:** Adding out-of-fold `Label-1` probabilities to the 18 features yielded no statistically significant gain (`80.94% -> 80.94%` Macro-F1 on RF, `p = 0.9982`; `80.29% -> 80.34%` on XGBoost, `p = 0.6399`), showing that the 18 flow statistics already encode the anonymity context implicitly.
- **Port Ablation:** Removing `Dst Port` (`18 -> 17` features) reduces Fold-0 accuracy by only `0.24–0.31 pp` on `Label-1` (`98.18% -> 97.94%` XGBoost) and `1.19–1.20 pp` on `Label-2` (`87.27% -> 86.07%` XGBoost), proving models rely primarily on behavioral timing/length distributions rather than port numbers."""
        ),
        _code(
            """s_sel = slice_df[slice_df["Feature_Set"] == "Selected_18"]
display(s_sel)

fig, axes = plt.subplots(1, 2, figsize=(18, 5.8))
sns.barplot(data=s_sel, x="Label_1_Slice", y="Label2_Accuracy", hue="Model_Key", order=l1_classes, palette="colorblind", ax=axes[0])
axes[0].set_ylim(0, 1.08)
axes[0].set_title("Label-2 Accuracy Sliced by Anonymity Layer (Selected 18)", fontweight="bold")
axes[0].set_ylabel("Label-2 Accuracy")
axes[0].legend(title="Model", loc="lower right")

sh_l1 = shap_df[shap_df["Target"] == "Label_1"].head(12).iloc[::-1]
axes[1].barh(sh_l1["feature"] if "feature" in sh_l1 else sh_l1["Feature"], sh_l1["Mean_Abs_SHAP"], color=sns.color_palette("viridis", len(sh_l1)))
axes[1].set_title("Top-12 XGBoost Mean |SHAP| Features (Label-1)", fontweight="bold")
axes[1].set_xlabel("Mean |SHAP Value|")
plt.tight_layout()
plt.show()"""
        ),
        _md(
            """### Slice-Based Error Analysis & SHAP Interpretability
- **Counter-Intuitive Slice Behavior:** On `Selected 18`, `Random Forest` achieves **96.38% `Label-2` accuracy on `VPN`**, **91.77% on `Non-Tor`**, **85.51% on `Tor`** (the hardest multi-hop 8-class mix), and **65.05% on `Non-VPN`**. Why is `Non-VPN` lowest? Because `Non-VPN` lacks easily separable `Browsing`/`P2P` flows and consists heavily of overlapping `Chat` (`6,516`), `Email` (`5,055`), `Video-Streaming` (`5,020`), and `VOIP` (`2,099`) sessions.
- **SHAP Feature Dominance:** `Idle Max` (`1.4187` on `Label-1`, `1.1820` on `Label-2`), `FWD Init Win Bytes` (`0.9260` on `Label-1`), `Dst Port` (`0.6175` on `Label-2`), `Bwd Packet Length Min`, and `Flow IAT Min` drive predictions—highlighting both genuine TCP/packet-burst physics and the CICFlowMeter `Idle Max` capture-epoch artifact."""
        ),
        _md(
            """### Q&A
- **Which model is recommended for production deployment and why?** **Random Forest (`Selected 18`)** offers the best overall balance on compact features (**98.28% Acc / 0.9534 Macro-F1** on `Label-1`; **87.27% Acc / 0.8094 Macro-F1** on `Label-2`, `1.76×–1.80×` faster training, `6.8–7.8 ms/1k` inference latency), while **XGBoost (`All 64`)** achieves peak raw accuracy (`98.47%` / `88.97%`) and **C4.5 (`Selected 18`)** delivers the fastest real-time inference (`0.11–0.13 ms/1k`).
- **Does a two-stage cascade (`Label-1` -> `Label-2`) help?** No (`p = 0.9982` on RF, `p = 0.6399` on XGBoost); direct multi-class models on the 18 consensus features capture the same information cleanly.

### Data Analysis Key Findings
- Dimensionality reduction (`64 -> 18` features, `-71.9%`) preserves `>= 98.2%` `Label-1` accuracy and `86.6%–87.3%` `Label-2` accuracy on tree models while accelerating training `1.45×–3.61×` and cutting RBF SVM inference latency up to `2.88×`.
- Pairwise WEKA corrected t-tests confirm `XGBoost` and `Random Forest` significantly outperform `C4.5`, `k-NN`, `SVM-RBF`, `SVM-Linear`, and `Logistic Regression` (`p < 0.05` across virtually all pairs).
- Port ablation confirms strong non-port generalization (`97.94%` `Label-1` and `86.07%` `Label-2` accuracy on Fold 0 without `Dst Port`).

### Insights or Next Steps
- Deploy `Random Forest` or `XGBoost` on the 18 consensus features for lightweight network monitoring, and evaluate cross-dataset generalization (where CICFlowMeter epoch-timestamp `Idle Max` artifacts are masked) in future work.
- Use `weka_orange/demo_sample_stratified_label1.arff` and `orange_pipeline_demo.ows` for the <60-second live class demo."""
        ),
    ]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    nb_dir = root / "notebooks"
    _save_nb(build_nb01(), nb_dir / "01_eda_and_cleaning.ipynb")
    _save_nb(build_nb02(), nb_dir / "02_feature_selection.ipynb")
    _save_nb(build_nb03(), nb_dir / "03_modeling_trees_boosting.ipynb")
    _save_nb(build_nb04(), nb_dir / "04_modeling_svm_knn.ipynb")
    _save_nb(build_nb05(), nb_dir / "05_evaluation_and_shap.ipynb")
    print("Generated 5 notebooks in notebooks/.")


if __name__ == "__main__":
    main()

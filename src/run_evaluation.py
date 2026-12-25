"""Phase 5 evaluation: mandatory comparison table, WEKA corrected paired t-tests, slices, cascade check, SHAP & figures."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.cleaning import VALID_L1, VALID_L2
from src.metrics import compute_fold_metrics, nadeau_bengio_paired_ttest, wilcoxon_paired_test
from src.pipelines import prepare_training_fold

SEED = 42
sns.set_theme(style="whitegrid", context="notebook")


def build_mandatory_comparison_table(
    fold_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    tables_dir: Path,
) -> pd.DataFrame:
    """Create the All-Features vs. Selected-18 comparison table with WEKA Nadeau-Bengio t-test."""
    core_order = [
        "Dummy_Majority",
        "Logistic_Regression",
        "DecisionTree_C45",
        "RandomForest",
        "XGBoost",
        "kNN",
        "SVM_Linear",
        "SVM_RBF",
    ]
    rows: list[dict[str, Any]] = []

    for target in ("Label_1", "Label_2"):
        for model_key in core_order:
            s_all = summary_df[
                (summary_df["target"] == target)
                & (summary_df["feature_set"] == "All_Features")
                & (summary_df["model_key"] == model_key)
            ]
            s_sel = summary_df[
                (summary_df["target"] == target)
                & (summary_df["feature_set"] == "Selected_18")
                & (summary_df["model_key"] == model_key)
            ]
            if s_all.empty or s_sel.empty:
                continue
            r_all = s_all.iloc[0]
            r_sel = s_sel.iloc[0]

            f_all = fold_df[
                (fold_df["target"] == target)
                & (fold_df["feature_set"] == "All_Features")
                & (fold_df["model_key"] == model_key)
            ].sort_values("fold_id")
            f_sel = fold_df[
                (fold_df["target"] == target)
                & (fold_df["feature_set"] == "Selected_18")
                & (fold_df["model_key"] == model_key)
            ].sort_values("fold_id")

            t_acc = nadeau_bengio_paired_ttest(
                f_sel["accuracy"].to_numpy(), f_all["accuracy"].to_numpy(), n_folds=10, alpha=0.05
            )
            t_f1 = nadeau_bengio_paired_ttest(
                f_sel["macro_f1"].to_numpy(), f_all["macro_f1"].to_numpy(), n_folds=10, alpha=0.05
            )
            w_p_f1 = wilcoxon_paired_test(
                f_sel["macro_f1"].to_numpy(), f_all["macro_f1"].to_numpy()
            )

            train_all = float(r_all["train_time_total_s"])
            train_sel = float(r_sel["train_time_total_s"])
            speedup = train_all / max(train_sel, 1e-6)

            rows.append(
                {
                    "Target": target,
                    "Algorithm": r_all["model_name"],
                    "Model_Key": model_key,
                    "Acc_All": round(float(r_all["acc_mean"]), 4),
                    "Acc_Sel18": round(float(r_sel["acc_mean"]), 4),
                    "Delta_Acc": round(float(r_sel["acc_mean"] - r_all["acc_mean"]), 4),
                    "MacroF1_All": round(float(r_all["macro_f1_mean"]), 4),
                    "MacroF1_Sel18": round(float(r_sel["macro_f1_mean"]), 4),
                    "Delta_MacroF1": round(float(r_sel["macro_f1_mean"] - r_all["macro_f1_mean"]), 4),
                    "Train_All_s": round(train_all, 2),
                    "Train_Sel18_s": round(train_sel, 2),
                    "Speedup_x": round(speedup, 2),
                    "Infer_Sel18_ms_1k": round(float(r_sel["infer_ms_per_1k_mean"]), 3),
                    "WEKA_tTest_p_Acc": round(t_acc["p_value_corrected"], 4),
                    "WEKA_Sig_Acc": t_acc["weka_sig_symbol"],
                    "WEKA_tTest_p_F1": round(t_f1["p_value_corrected"], 4),
                    "WEKA_Sig_F1": t_f1["weka_sig_symbol"],
                    "Wilcoxon_p_F1": round(w_p_f1, 4),
                }
            )

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(tables_dir / "mandatory_all_vs_selected_comparison.csv", index=False)
    _write_markdown_table(comp_df, tables_dir / "mandatory_all_vs_selected_comparison.md")
    return comp_df


def _write_markdown_table(df: pd.DataFrame, path: Path) -> None:
    """Write a GitHub-Flavored Markdown table without requiring optional tabulate."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_pairwise_model_significance(
    fold_df: pd.DataFrame,
    tables_dir: Path,
) -> pd.DataFrame:
    """Compare top ensemble (XGBoost & RandomForest) vs peers via WEKA corrected paired t-test."""
    rows: list[dict[str, Any]] = []
    peers = ["DecisionTree_C45", "kNN", "SVM_RBF", "SVM_Linear", "Logistic_Regression"]
    for target in ("Label_1", "Label_2"):
        for feat_set in ("All_Features", "Selected_18"):
            for ref_model in ("XGBoost", "RandomForest"):
                ref_f = fold_df[
                    (fold_df["target"] == target)
                    & (fold_df["feature_set"] == feat_set)
                    & (fold_df["model_key"] == ref_model)
                ].sort_values("fold_id")
                for peer in peers + (["RandomForest"] if ref_model == "XGBoost" else []):
                    peer_f = fold_df[
                        (fold_df["target"] == target)
                        & (fold_df["feature_set"] == feat_set)
                        & (fold_df["model_key"] == peer)
                    ].sort_values("fold_id")
                    t_acc = nadeau_bengio_paired_ttest(
                        ref_f["accuracy"].to_numpy(), peer_f["accuracy"].to_numpy()
                    )
                    t_f1 = nadeau_bengio_paired_ttest(
                        ref_f["macro_f1"].to_numpy(), peer_f["macro_f1"].to_numpy()
                    )
                    rows.append(
                        {
                            "Target": target,
                            "Feature_Set": feat_set,
                            "Reference_Model": ref_model,
                            "Compared_Model": peer,
                            "Diff_Acc": round(t_acc["mean_diff"], 4),
                            "p_Acc_WEKA": round(t_acc["p_value_corrected"], 4),
                            "Sig_Acc": t_acc["weka_sig_symbol"],
                            "Diff_MacroF1": round(t_f1["mean_diff"], 4),
                            "p_MacroF1_WEKA": round(t_f1["p_value_corrected"], 4),
                            "Sig_MacroF1": t_f1["weka_sig_symbol"],
                        }
                    )
    pair_df = pd.DataFrame(rows)
    pair_df.to_csv(tables_dir / "pairwise_model_significance.csv", index=False)
    return pair_df


def build_per_class_and_slice_tables(
    interim_dir: Path,
    tables_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute per-class Precision/Recall/F1 and Label_2 accuracy sliced by true Label_1."""
    core_models = ["DecisionTree_C45", "RandomForest", "XGBoost", "kNN", "SVM_RBF"]
    per_class_dfs: dict[str, pd.DataFrame] = {}

    for target, classes in (("Label_1", list(VALID_L1)), ("Label_2", list(VALID_L2))):
        oof = pd.read_parquet(interim_dir / f"oof_predictions_{target.lower()}.parquet")
        y_true = oof["y_true"].to_numpy()
        pc_rows: list[dict[str, Any]] = []
        for feat_set in ("All_Features", "Selected_18"):
            for m_key in core_models:
                col = f"pred__{m_key}__{feat_set}"
                y_pred = oof[col].to_numpy()
                rep = classification_report(
                    y_true, y_pred, labels=list(range(len(classes))),
                    target_names=classes, output_dict=True, zero_division=0,
                )
                for c_name in classes:
                    pc_rows.append(
                        {
                            "Model_Key": m_key,
                            "Feature_Set": feat_set,
                            "Class": c_name,
                            "Precision": round(rep[c_name]["precision"], 4),
                            "Recall": round(rep[c_name]["recall"], 4),
                            "F1": round(rep[c_name]["f1-score"], 4),
                            "Support": int(rep[c_name]["support"]),
                        }
                    )
        pc_df = pd.DataFrame(pc_rows)
        pc_df.to_csv(tables_dir / f"per_class_metrics_{target.lower()}.csv", index=False)
        per_class_dfs[target] = pc_df

    # Slice Label_2 predictions by true Label_1 class
    oof2 = pd.read_parquet(interim_dir / "oof_predictions_label_2.parquet")
    slice_rows: list[dict[str, Any]] = []
    for m_key in core_models:
        for feat_set in ("All_Features", "Selected_18"):
            col = f"pred__{m_key}__{feat_set}"
            for l1_cls in VALID_L1:
                mask = (oof2["Label_1"] == l1_cls).to_numpy()
                yt = oof2.loc[mask, "y_true"].to_numpy()
                yp = oof2.loc[mask, col].to_numpy()
                present_labels = sorted(np.unique(yt).tolist())
                from sklearn.metrics import accuracy_score, f1_score
                acc = float(accuracy_score(yt, yp))
                f1_m = float(f1_score(yt, yp, labels=present_labels, average="macro", zero_division=0))
                slice_rows.append(
                    {
                        "Model_Key": m_key,
                        "Feature_Set": feat_set,
                        "Label_1_Slice": l1_cls,
                        "Slice_Rows": int(mask.sum()),
                        "Distinct_Apps_In_Slice": len(present_labels),
                        "Label2_Accuracy": round(acc, 4),
                        "Label2_MacroF1_Present": round(f1_m, 4),
                    }
                )
    slice_df = pd.DataFrame(slice_rows)
    slice_df.to_csv(tables_dir / "hierarchical_slice_analysis.csv", index=False)
    return per_class_dfs["Label_1"], per_class_dfs["Label_2"], slice_df


def run_two_stage_cascade_check(
    df: pd.DataFrame,
    sel18_feats: list[str],
    best_params: dict[str, Any],
    interim_dir: Path,
    tables_dir: Path,
) -> pd.DataFrame:
    """Test whether leak-free Stage-1 OOF Label_1 probabilities boost Stage-2 Label_2 classification."""
    oof1 = pd.read_parquet(interim_dir / "oof_predictions_label_1.parquet")
    y2_map = {c: i for i, c in enumerate(VALID_L2)}
    y_all = df["Label_2"].map(y2_map).to_numpy(dtype=np.int32)

    cascade_rows: list[dict[str, Any]] = []
    for model_key in ("RandomForest", "XGBoost"):
        prob_cols = [f"prob__{model_key}__Selected_18__{c}" for c in VALID_L1]
        df_aug = df[sel18_feats + ["fold_id"]].copy()
        for pcol in prob_cols:
            df_aug[pcol] = oof1[pcol].to_numpy(dtype=np.float32)
        aug_feats = sel18_feats + prob_cols

        fold_acc_base, fold_f1_base = [], []
        fold_acc_casc, fold_f1_casc = [], []
        oof2 = pd.read_parquet(interim_dir / "oof_predictions_label_2.parquet")

        for fold_id in range(10):
            tr_mask = (df_aug["fold_id"] != fold_id).to_numpy()
            va_mask = (df_aug["fold_id"] == fold_id).to_numpy()
            X_tr, y_tr, X_va = prepare_training_fold(
                df_aug.loc[tr_mask], y_all[tr_mask], df_aug.loc[va_mask], aug_feats,
                scaler_type="standard", smote_mode="controlled", target_col="Label_2", seed=SEED + fold_id,
            )
            if model_key == "RandomForest":
                clf = RandomForestClassifier(
                    max_features="sqrt", random_state=SEED, n_jobs=-1,
                    **best_params["Label_2"]["RandomForest"]["params"],
                )
            else:
                clf = XGBClassifier(
                    tree_method="hist", subsample=0.8, colsample_bytree=0.8,
                    eval_metric="mlogloss", random_state=SEED, n_jobs=-1,
                    **best_params["Label_2"]["XGBoost"]["params"],
                )
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_va)
            m_casc = compute_fold_metrics(y_all[va_mask], y_pred, list(VALID_L2), None)
            fold_acc_casc.append(m_casc["accuracy"])
            fold_f1_casc.append(m_casc["macro_f1"])

            base_pred = oof2.loc[va_mask, f"pred__{model_key}__Selected_18"].to_numpy()
            m_base = compute_fold_metrics(y_all[va_mask], base_pred, list(VALID_L2), None)
            fold_acc_base.append(m_base["accuracy"])
            fold_f1_base.append(m_base["macro_f1"])

        t_res = nadeau_bengio_paired_ttest(np.array(fold_f1_casc), np.array(fold_f1_base))
        cascade_rows.append(
            {
                "Model": model_key,
                "Direct_Sel18_Acc": round(float(np.mean(fold_acc_base)), 4),
                "Cascade_Sel18_Plus_L1Proba_Acc": round(float(np.mean(fold_acc_casc)), 4),
                "Direct_Sel18_MacroF1": round(float(np.mean(fold_f1_base)), 4),
                "Cascade_Sel18_Plus_L1Proba_MacroF1": round(float(np.mean(fold_f1_casc)), 4),
                "Delta_MacroF1": round(t_res["mean_diff"], 4),
                "WEKA_tTest_p_F1": round(t_res["p_value_corrected"], 4),
                "WEKA_Sig": t_res["weka_sig_symbol"],
            }
        )

    casc_df = pd.DataFrame(cascade_rows)
    casc_df.to_csv(tables_dir / "hierarchical_cascade_comparison.csv", index=False)
    return casc_df


def run_port_ablation_and_explainability(
    df: pd.DataFrame,
    sel18_feats: list[str],
    best_params: dict[str, Any],
    tables_dir: Path,
    figures_dir: Path,
) -> None:
    """Compute SHAP explanations on fold_id == 0, export C4.5 decision rules, and test port ablation."""
    tr_df = df.loc[df["fold_id"] > 0].reset_index(drop=True)
    va_df = df.loc[df["fold_id"] == 0].reset_index(drop=True)

    # Port ablation check
    no_port_feats = [c for c in sel18_feats if c not in ("Src Port", "Dst Port")]
    port_rows: list[dict[str, Any]] = []
    for target, classes in (("Label_1", list(VALID_L1)), ("Label_2", list(VALID_L2))):
        y_tr_raw = tr_df[target].map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=np.int32)
        y_va = va_df[target].map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=np.int32)
        for subset_name, cols in (("Selected_18_With_Ports", sel18_feats), ("Selected_No_Ports", no_port_feats)):
            X_tr, y_tr, X_va = prepare_training_fold(
                tr_df, y_tr_raw, va_df, cols,
                scaler_type="standard", smote_mode="controlled", target_col=target, seed=SEED,
            )
            for m_key in ("RandomForest", "XGBoost"):
                if m_key == "RandomForest":
                    clf = RandomForestClassifier(
                        max_features="sqrt", random_state=SEED, n_jobs=-1,
                        **best_params[target]["RandomForest"]["params"],
                    )
                else:
                    clf = XGBClassifier(
                        tree_method="hist", subsample=0.8, colsample_bytree=0.8,
                        eval_metric="mlogloss", random_state=SEED, n_jobs=-1,
                        **best_params[target]["XGBoost"]["params"],
                    )
                clf.fit(X_tr, y_tr)
                yp = clf.predict(X_va)
                m = compute_fold_metrics(y_va, yp, classes, None)
                port_rows.append(
                    {
                        "Target": target,
                        "Model": m_key,
                        "Feature_Subset": subset_name,
                        "Num_Features": len(cols),
                        "Fold0_Accuracy": round(m["accuracy"], 4),
                        "Fold0_MacroF1": round(m["macro_f1"], 4),
                    }
                )
    pd.DataFrame(port_rows).to_csv(tables_dir / "port_ablation_check.csv", index=False)

    # Entropy decision tree rules (unscaled features)
    rules_txt: list[str] = []
    for target, classes in (("Label_1", list(VALID_L1)), ("Label_2", list(VALID_L2))):
        y_tr_raw = tr_df[target].map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=np.int32)
        dt = DecisionTreeClassifier(criterion="entropy", max_depth=4, min_samples_leaf=50, random_state=SEED)
        dt.fit(tr_df[sel18_feats], y_tr_raw)
        rules_txt.append(f"=== {target} (Entropy Decision Tree, max_depth=4, unscaled physical units) ===")
        rules_txt.append(export_text(dt, feature_names=sel18_feats, class_names=classes))
    (tables_dir / "c45_top_decision_rules.txt").write_text("\n".join(rules_txt), encoding="utf-8")

    # SHAP feature importance on held-out fold 0
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    shap_records: list[dict[str, Any]] = []

    for ax, (target, classes) in zip(axes, (("Label_1", list(VALID_L1)), ("Label_2", list(VALID_L2)))):
        y_tr_raw = tr_df[target].map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=np.int32)
        X_tr, y_tr, X_va = prepare_training_fold(
            tr_df, y_tr_raw, va_df, sel18_feats,
            scaler_type="standard", smote_mode="controlled", target_col=target, seed=SEED,
        )
        num_cols = [c for c in sel18_feats if c != "Protocol"]
        cat_cols = [c for c in sel18_feats if c == "Protocol"]
        trans_names = list(num_cols)
        if cat_cols:
            proto_vals = sorted(tr_df["Protocol"].unique().tolist())
            trans_names.extend([f"Protocol_{v}" for v in proto_vals])

        clf = XGBClassifier(
            tree_method="hist", subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", random_state=SEED, n_jobs=-1,
            **best_params[target]["XGBoost"]["params"],
        )
        clf.fit(X_tr, y_tr)

        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, train_size=min(2000, len(va_df)), random_state=SEED)
        s_idx, _ = next(sss.split(va_df, va_df[target]))
        X_explain = X_va[s_idx]

        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_explain)
        if isinstance(sv, list):
            mean_abs = np.mean([np.abs(arr).mean(axis=0) for arr in sv], axis=0)
        elif sv.ndim == 3:
            mean_abs = np.abs(sv).mean(axis=(0, 2))
        else:
            mean_abs = np.abs(sv).mean(axis=0)

        imp_df = pd.DataFrame({"feature": trans_names, "mean_abs_shap": mean_abs}).sort_values(
            "mean_abs_shap", ascending=False
        )
        for rank_i, (_, row) in enumerate(imp_df.iterrows(), start=1):
            shap_records.append(
                {
                    "Target": target,
                    "Rank": rank_i,
                    "Feature": row["feature"],
                    "Mean_Abs_SHAP": round(float(row["mean_abs_shap"]), 5),
                }
            )

        top15 = imp_df.head(15).iloc[::-1]
        colors = sns.color_palette("viridis", len(top15))
        ax.barh(top15["feature"], top15["mean_abs_shap"], color=colors)
        ax.set_title(f"XGBoost Mean |SHAP| Importance ({target})", fontsize=13, fontweight="bold")
        ax.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds)")

    pd.DataFrame(shap_records).to_csv(tables_dir / "shap_top_features.csv", index=False)
    plt.tight_layout()
    fig.savefig(figures_dir / "07_shap_feature_importance_label1_label2.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(
    df: pd.DataFrame,
    interim_dir: Path,
    tables_dir: Path,
    figures_dir: Path,
    fsets: dict[str, Any],
) -> None:
    """Generate publication-grade EDA, FS, comparison, confusion matrix, and slice figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(20, 5.8))
    l1_counts = df["Label_1"].value_counts().reindex(VALID_L1)
    l1_colors = sns.color_palette("colorblind", len(VALID_L1))
    axes[0].bar(l1_counts.index, l1_counts.values, color=l1_colors)
    axes[0].set_yscale("log")
    axes[0].set_title("Label-1 Distribution (Log Scale)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Flow Count (log)")
    for i, v in enumerate(l1_counts.values):
        axes[0].text(i, v * 1.15, f"{v:,}\n({100*v/len(df):.1f}%)", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(top=l1_counts.max() * 3.0)

    l2_counts = df["Label_2"].value_counts().sort_values(ascending=True)
    l2_colors = sns.color_palette("tab10", len(l2_counts))
    axes[1].barh(l2_counts.index, l2_counts.values, color=l2_colors)
    axes[1].set_title("Label-2 Application Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Flow Count")
    for i, v in enumerate(l2_counts.values):
        axes[1].text(v + 400, i, f"{v:,}", va="center", fontsize=9)
    axes[1].set_xlim(right=l2_counts.max() * 1.18)

    ct = pd.crosstab(df["Label_1"], df["Label_2"]).reindex(index=VALID_L1, columns=VALID_L2, fill_value=0)
    sns.heatmap(ct, annot=True, fmt="d", cmap="YlGnBu", ax=axes[2], cbar_kws={"label": "Flow Count"})
    axes[2].set_title("Hierarchical Label-1 x Label-2 Matrix", fontsize=12, fontweight="bold")
    axes[2].tick_params(axis="x", rotation=35)
    plt.tight_layout()
    fig.savefig(figures_dir / "01_class_distributions_and_hierarchy_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    plot_df = df[["Label_1", "Flow Duration", "Average Packet Size"]].copy()
    plot_df["log1p_duration"] = np.log1p(np.clip(plot_df["Flow Duration"], 0, None))
    plot_df["log1p_pkt_size"] = np.log1p(np.clip(plot_df["Average Packet Size"], 0, None))

    sns.boxplot(data=plot_df, x="Label_1", y="log1p_duration", hue="Label_1", palette="colorblind", legend=False, ax=axes[0])
    axes[0].set_title("log1p(Flow Duration) by Traffic Type", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("log1p(Microseconds)")

    sns.boxplot(data=plot_df, x="Label_1", y="log1p_pkt_size", hue="Label_1", palette="colorblind", legend=False, ax=axes[1])
    axes[1].set_title("log1p(Average Packet Size) by Traffic Type", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("log1p(Bytes)")

    sel18 = fsets["consensus_18_features"]
    sample_df = pd.concat(
        [
            df.loc[df["Label_1"] == c].sample(
                min(int((df["Label_1"] == c).sum()), 1000), random_state=SEED
            )
            for c in VALID_L1
        ],
        ignore_index=True,
    )
    X_pca_in = StandardScaler().fit_transform(sample_df[sel18])
    coords = PCA(n_components=2, random_state=SEED).fit_transform(X_pca_in)
    pca_plot = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "Label_1": sample_df["Label_1"].values})
    sns.scatterplot(data=pca_plot, x="PC1", y="PC2", hue="Label_1", style="Label_1", alpha=0.55, s=22, palette="colorblind", ax=axes[2])
    axes[2].set_title("2D PCA Projection (18 Consensus Features)", fontsize=12, fontweight="bold")
    axes[2].set_xlim(np.percentile(coords[:, 0], 1), np.percentile(coords[:, 0], 99))
    axes[2].set_ylim(np.percentile(coords[:, 1], 1), np.percentile(coords[:, 1], 99))
    plt.tight_layout()
    fig.savefig(figures_dir / "02_outlier_diagnostics_log_distributions_pca.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    corr_full = pd.read_parquet(interim_dir / "pearson_corr_train.parquet")
    corr_sel = corr_full.loc[sel18, sel18]
    ranks_df = pd.read_csv(tables_dir / "feature_selection_rankings.csv")

    fig, axes = plt.subplots(1, 2, figsize=(19, 7.5))
    sns.heatmap(corr_sel, cmap="coolwarm", vmin=0, vmax=1, ax=axes[0], square=True, cbar_kws={"label": "|Pearson r|"})
    axes[0].set_title("Post-Pruning |r| Heatmap (18 Consensus Features)", fontsize=12, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=45)

    top20 = ranks_df.head(20).iloc[::-1]
    y_pos = np.arange(len(top20))
    axes[1].barh(y_pos - 0.18, top20["borda_label1"], height=0.35, label="Label-1 Borda Score", color="#1b9e77")
    axes[1].barh(y_pos + 0.18, top20["borda_label2"], height=0.35, label="Label-2 Borda Score", color="#d95f02")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(top20["feature"], fontsize=9)
    axes[1].axhline(1.5, color="black", linestyle="--", linewidth=1, label="Top-18 Cutoff")
    axes[1].set_title("Top-20 Consensus Feature Selection Borda Scores", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Normalized Borda Score (Mean across IG, GR, CFS, MI, RFE)")
    axes[1].legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(figures_dir / "03_correlation_heatmap_and_consensus_rankings.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    comp_df = pd.read_csv(tables_dir / "mandatory_all_vs_selected_comparison.csv")
    core_keys = ["DecisionTree_C45", "RandomForest", "XGBoost", "kNN", "SVM_RBF"]
    c_sub = comp_df[comp_df["Model_Key"].isin(core_keys)].copy()

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    for ax, tgt in zip(axes[:2], ("Label_1", "Label_2")):
        sub = c_sub[c_sub["Target"] == tgt].set_index("Model_Key").loc[core_keys]
        x = np.arange(len(core_keys))
        ax.bar(x - 0.18, sub["MacroF1_All"], width=0.35, label="All 64 Features", color="#4c72b0")
        ax.bar(x + 0.18, sub["MacroF1_Sel18"], width=0.35, label="Selected 18 Features", color="#dd8452")
        ax.set_xticks(x)
        ax.set_xticklabels(["C4.5", "RF", "XGB", "k-NN", "SVM-RBF"], fontsize=10)
        ax.set_ylim(0, 1.08)
        ax.set_title(f"{tgt}: Macro-F1 (All vs 18 Selected)", fontsize=12, fontweight="bold")
        ax.set_ylabel("10-Fold CV Macro-F1")
        for idx_x, (v1, v2) in enumerate(zip(sub["MacroF1_All"], sub["MacroF1_Sel18"])):
            ax.text(idx_x - 0.18, v1 + 0.015, f"{v1:.3f}", ha="center", fontsize=8)
            ax.text(idx_x + 0.18, v2 + 0.015, f"{v2:.3f}", ha="center", fontsize=8)
        ax.legend(loc="lower right")

    sp_l2 = c_sub[c_sub["Target"] == "Label_2"].set_index("Model_Key").loc[core_keys]
    x = np.arange(len(core_keys))
    axes[2].bar(x, sp_l2["Speedup_x"], color=sns.color_palette("mako", len(core_keys)))
    axes[2].axhline(1.0, color="red", linestyle="--", linewidth=1)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["C4.5", "RF", "XGB", "k-NN", "SVM-RBF"], fontsize=10)
    axes[2].set_title("Label-2 Training Speedup (64 -> 18 Features)", fontsize=12, fontweight="bold")
    axes[2].set_ylabel("Speedup Multiplier (x)")
    for idx_x, val in enumerate(sp_l2["Speedup_x"]):
        axes[2].text(idx_x, val + 0.05, f"{val:.2f}x", ha="center", fontsize=9)
    plt.tight_layout()
    fig.savefig(figures_dir / "04_all_vs_selected_accuracy_f1_speedup.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    oof1 = pd.read_parquet(interim_dir / "oof_predictions_label_1.parquet")
    oof2 = pd.read_parquet(interim_dir / "oof_predictions_label_2.parquet")
    summary_df = pd.read_csv(tables_dir / "cv_summary_metrics.csv")

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
    for ax, (tgt, oof, classes) in zip(axes, (("Label_1", oof1, VALID_L1), ("Label_2", oof2, VALID_L2))):
        best_row = summary_df[
            (summary_df["target"] == tgt) & (summary_df["feature_set"] == "Selected_18")
        ].sort_values("macro_f1_mean", ascending=False).iloc[0]
        m_key = best_row["model_key"]
        cm = confusion_matrix(oof["y_true"], oof[f"pred__{m_key}__Selected_18"], normalize="true")
        sns.heatmap(
            cm * 100.0, annot=True, fmt=".1f", cmap="Blues",
            xticklabels=classes, yticklabels=classes, ax=ax, cbar_kws={"label": "Row %"},
        )
        ax.set_title(f"{tgt} Confusion Matrix (%) — {best_row['model_name']} (18 Feats)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    fig.savefig(figures_dir / "05_confusion_matrices_label1_label2.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    slice_df = pd.read_csv(tables_dir / "hierarchical_slice_analysis.csv")
    s_sel = slice_df[slice_df["Feature_Set"] == "Selected_18"]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(
        data=s_sel, x="Label_1_Slice", y="Label2_Accuracy", hue="Model_Key",
        order=VALID_L1, palette="colorblind", ax=ax,
    )
    ax.set_ylim(0, 1.08)
    ax.set_title("Application (Label-2) Accuracy Sliced by Anonymity Regime (Selected 18)", fontsize=12, fontweight="bold")
    ax.set_xlabel("True Label-1 Anonymity Layer")
    ax.set_ylabel("Label-2 Accuracy on Slice")
    ax.legend(title="Classifier", loc="lower right")
    plt.tight_layout()
    fig.savefig(figures_dir / "06_hierarchical_slice_performance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    interim_dir = root / "data" / "interim"
    tables_dir = root / "reports" / "tables"
    figures_dir = root / "reports" / "figures"

    df = pd.read_parquet(interim_dir / "darknet_cleaned.parquet")
    fold_df = pd.read_csv(tables_dir / "cv_fold_metrics.csv")
    summary_df = pd.read_csv(tables_dir / "cv_summary_metrics.csv")
    with (interim_dir / "feature_sets.json").open("r", encoding="utf-8") as fh:
        fsets = json.load(fh)
    with (interim_dir / "best_hyperparams.json").open("r", encoding="utf-8") as fh:
        best_params = json.load(fh)

    comp_df = build_mandatory_comparison_table(fold_df, summary_df, tables_dir)
    build_pairwise_model_significance(fold_df, tables_dir)
    build_per_class_and_slice_tables(interim_dir, tables_dir)
    casc_df = run_two_stage_cascade_check(
        df, fsets["consensus_18_features"], best_params, interim_dir, tables_dir
    )
    run_port_ablation_and_explainability(
        df, fsets["consensus_18_features"], best_params, tables_dir, figures_dir
    )
    generate_all_figures(df, interim_dir, tables_dir, figures_dir, fsets)

    print("Evaluation & figure generation complete.")
    print("\nMandatory Comparison Summary:")
    print(comp_df[["Target", "Algorithm", "Acc_All", "Acc_Sel18", "MacroF1_All", "MacroF1_Sel18", "Speedup_x", "WEKA_Sig_F1"]].to_string(index=False))
    print("\nTwo-Stage Cascade Check:")
    print(casc_df.to_string(index=False))


if __name__ == "__main__":
    main()

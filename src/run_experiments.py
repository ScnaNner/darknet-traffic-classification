"""Hyperparameter tuning, ablations, and outer 10-fold Stratified CV experiments."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import ParameterGrid, StratifiedKFold, StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.cleaning import VALID_L1, VALID_L2
from src.metrics import bootstrap_metric_ci, compute_fold_metrics
from src.pipelines import prepare_training_fold

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42


def _encode_target(series: pd.Series, classes: list[str]) -> np.ndarray:
    """Map canonical string classes to contiguous 0..C-1 integers."""
    mapping = {name: i for i, name in enumerate(classes)}
    return series.map(mapping).to_numpy(dtype=np.int32)


def _predict_with_scores(
    clf: Any,
    X_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Predict classes and probability-like scores while timing inference latency."""
    t0 = time.perf_counter()
    y_pred = clf.predict(X_val)
    y_proba: np.ndarray | None = None
    if hasattr(clf, "predict_proba"):
        y_proba = clf.predict_proba(X_val)
    elif hasattr(clf, "decision_function"):
        dec = clf.decision_function(X_val)
        if dec.ndim == 1:
            dec = np.column_stack([-dec, dec])
        y_proba = softmax(dec, axis=1)
    infer_s = time.perf_counter() - t0
    return np.asarray(y_pred, dtype=np.int32), y_proba, infer_s


def run_ablations(
    df: pd.DataFrame,
    sel18_feats: list[str],
    tables_dir: Path,
) -> pd.DataFrame:
    """Benchmark SMOTE ratios, StandardScaler vs MinMaxScaler, and k-NN distance metrics on fold 1->2."""
    tr_df = df.loc[df["fold_id"].isin([1, 2, 3, 4])].reset_index(drop=True)
    va_df = df.loc[df["fold_id"] == 5].reset_index(drop=True)

    rows: list[dict[str, Any]] = []

    # SMOTE strategy ablation on Random Forest
    for target_col, classes in (("Label_1", list(VALID_L1)), ("Label_2", list(VALID_L2))):
        y_tr_raw = _encode_target(tr_df[target_col], classes)
        y_va = _encode_target(va_df[target_col], classes)
        for smote_mode in ("none", "controlled", "full"):
            t0 = time.perf_counter()
            X_tr, y_tr, X_va = prepare_training_fold(
                tr_df, y_tr_raw, va_df, sel18_feats,
                scaler_type="standard", smote_mode=smote_mode, target_col=target_col, seed=SEED,
            )
            clf = RandomForestClassifier(n_estimators=150, max_depth=25, random_state=SEED, n_jobs=-1)
            clf.fit(X_tr, y_tr)
            train_s = time.perf_counter() - t0
            y_pred, y_proba, _ = _predict_with_scores(clf, X_va)
            m = compute_fold_metrics(y_va, y_pred, classes, y_proba)
            rows.append(
                {
                    "ablation_group": "smote_ratio",
                    "variant": f"RF_{smote_mode}",
                    "target": target_col,
                    "resampled_train_rows": int(len(X_tr)),
                    "accuracy": round(m["accuracy"], 5),
                    "macro_f1": round(m["macro_f1"], 5),
                    "train_time_s": round(train_s, 3),
                }
            )

    # Scaler and k-NN metric ablation
    sss_tr = StratifiedShuffleSplit(n_splits=1, train_size=20000, random_state=SEED)
    sub_idx, _ = next(sss_tr.split(tr_df, tr_df["Label_2"]))
    sub_tr = tr_df.iloc[sub_idx].reset_index(drop=True)
    y_tr_l2 = _encode_target(sub_tr["Label_2"], list(VALID_L2))
    y_va_l2 = _encode_target(va_df["Label_2"], list(VALID_L2))

    for scaler_type in ("standard", "minmax"):
        for metric in ("euclidean", "manhattan"):
            t0 = time.perf_counter()
            X_tr, y_tr, X_va = prepare_training_fold(
                sub_tr, y_tr_l2, va_df, sel18_feats,
                scaler_type=scaler_type, smote_mode="controlled", target_col="Label_2", seed=SEED,
            )
            clf = KNeighborsClassifier(n_neighbors=5, weights="distance", metric=metric, n_jobs=-1)
            clf.fit(X_tr, y_tr)
            y_pred, _, _ = _predict_with_scores(clf, X_va)
            train_s = time.perf_counter() - t0
            m = compute_fold_metrics(y_va_l2, y_pred, list(VALID_L2), None)
            rows.append(
                {
                    "ablation_group": "scaler_and_knn_metric",
                    "variant": f"kNN_{scaler_type}_{metric}",
                    "target": "Label_2",
                    "resampled_train_rows": int(len(X_tr)),
                    "accuracy": round(m["accuracy"], 5),
                    "macro_f1": round(m["macro_f1"], 5),
                    "train_time_s": round(train_s, 3),
                }
            )

    for scaler_type in ("standard", "minmax"):
        t0 = time.perf_counter()
        X_tr, y_tr, X_va = prepare_training_fold(
            sub_tr, y_tr_l2, va_df, sel18_feats,
            scaler_type=scaler_type, smote_mode="controlled", target_col="Label_2",
            max_train_samples=15000, seed=SEED,
        )
        clf = SVC(kernel="rbf", C=10.0, gamma="scale", cache_size=1000, random_state=SEED)
        clf.fit(X_tr, y_tr)
        y_pred, _, _ = _predict_with_scores(clf, X_va)
        train_s = time.perf_counter() - t0
        m = compute_fold_metrics(y_va_l2, y_pred, list(VALID_L2), None)
        rows.append(
            {
                "ablation_group": "scaler_svm",
                "variant": f"SVM_RBF_{scaler_type}",
                "target": "Label_2",
                "resampled_train_rows": int(len(X_tr)),
                "accuracy": round(m["accuracy"], 5),
                "macro_f1": round(m["macro_f1"], 5),
                "train_time_s": round(train_s, 3),
            }
        )

    ablation_df = pd.DataFrame(rows)
    ablation_df.to_csv(tables_dir / "scaler_smote_ablation.csv", index=False)
    return ablation_df


def tune_hyperparameters(
    df_dev: pd.DataFrame,
    sel18_feats: list[str],
    interim_dir: Path,
) -> dict[str, Any]:
    """Tune core classifiers via 3-fold inner CV on a stratified 20% subsample of fold_id > 0."""
    best_params: dict[str, Any] = {}

    for target_col, classes in (("Label_1", list(VALID_L1)), ("Label_2", list(VALID_L2))):
        best_params[target_col] = {}
        sss = StratifiedShuffleSplit(n_splits=1, train_size=0.20, random_state=SEED)
        idx, _ = next(sss.split(df_dev, df_dev[target_col]))
        tune_df = df_dev.iloc[idx].reset_index(drop=True)
        y_tune = _encode_target(tune_df[target_col], classes)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

        grids: dict[str, tuple[Any, list[dict[str, Any]], int | None]] = {
            "RandomForest": (
                RandomForestClassifier,
                list(ParameterGrid({"n_estimators": [150, 250], "max_depth": [20, None], "min_samples_leaf": [1, 2]})),
                None,
            ),
            "XGBoost": (
                XGBClassifier,
                list(ParameterGrid({"n_estimators": [150, 250], "max_depth": [6, 10], "learning_rate": [0.05, 0.1]})),
                None,
            ),
            "DecisionTree_C45": (
                DecisionTreeClassifier,
                list(ParameterGrid({"max_depth": [15, 25, None], "min_samples_leaf": [1, 5], "ccp_alpha": [0.0, 1e-5, 5e-5]})),
                None,
            ),
            "kNN": (
                KNeighborsClassifier,
                list(ParameterGrid({"n_neighbors": [3, 5, 7], "weights": ["uniform", "distance"]})),
                None,
            ),
            "SVM_RBF": (
                SVC,
                list(ParameterGrid({"C": [1.0, 10.0, 50.0], "gamma": ["scale", 0.1]})),
                15000,
            ),
        }

        for model_name, (cls, grid, cap) in grids.items():
            best_score = -1.0
            best_cfg: dict[str, Any] = grid[0]
            for cfg in grid:
                fold_f1s: list[float] = []
                for f_idx, (tr_i, va_i) in enumerate(skf.split(tune_df, y_tune)):
                    tr_sub = tune_df.iloc[tr_i]
                    va_sub = tune_df.iloc[va_i]
                    X_tr, y_tr, X_va = prepare_training_fold(
                        tr_sub, y_tune[tr_i], va_sub, sel18_feats,
                        scaler_type="standard", smote_mode="controlled",
                        target_col=target_col, max_train_samples=cap, seed=SEED + f_idx,
                    )
                    kwargs = dict(cfg)
                    if model_name == "RandomForest":
                        kwargs.update({"max_features": "sqrt", "random_state": SEED, "n_jobs": -1})
                    elif model_name == "XGBoost":
                        kwargs.update({
                            "tree_method": "hist", "subsample": 0.8, "colsample_bytree": 0.8,
                            "eval_metric": "mlogloss", "random_state": SEED, "n_jobs": -1,
                        })
                    elif model_name == "DecisionTree_C45":
                        kwargs.update({"criterion": "entropy", "random_state": SEED})
                    elif model_name == "kNN":
                        kwargs.update({"metric": "euclidean", "n_jobs": -1})
                    elif model_name == "SVM_RBF":
                        kwargs.update({"kernel": "rbf", "cache_size": 1000, "random_state": SEED})

                    clf = cls(**kwargs)
                    clf.fit(X_tr, y_tr)
                    y_pred, _, _ = _predict_with_scores(clf, X_va)
                    m = compute_fold_metrics(y_tune[va_i], y_pred, classes, None)
                    fold_f1s.append(m["macro_f1"])

                mean_f1 = float(np.mean(fold_f1s))
                if mean_f1 > best_score:
                    best_score = mean_f1
                    best_cfg = cfg

            best_params[target_col][model_name] = {
                "params": best_cfg,
                "inner_cv_macro_f1": round(best_score, 5),
            }
            print(f"  Tuned {target_col} | {model_name}: {best_cfg} (macro_f1={best_score:.4f})")

    with (interim_dir / "best_hyperparams.json").open("w", encoding="utf-8") as fh:
        json.dump(best_params, fh, indent=2)
    return best_params


def _build_models(best_cfg: dict[str, Any]) -> list[tuple[str, str, Any, int | None]]:
    """Construct list of (model_key, display_name, estimator, max_train_cap)."""
    rf_p = best_cfg["RandomForest"]["params"]
    xgb_p = best_cfg["XGBoost"]["params"]
    dt_p = best_cfg["DecisionTree_C45"]["params"]
    knn_p = best_cfg["kNN"]["params"]
    svm_p = best_cfg["SVM_RBF"]["params"]

    return [
        ("Dummy_Majority", "ZeroR / Majority Baseline", DummyClassifier(strategy="most_frequent"), None),
        ("Logistic_Regression", "Logistic Regression Baseline", LogisticRegression(max_iter=200, tol=1e-3, random_state=SEED), None),
        (
            "DecisionTree_C45",
            "C4.5 / Entropy Decision Tree",
            DecisionTreeClassifier(criterion="entropy", random_state=SEED, **dt_p),
            None,
        ),
        (
            "RandomForest",
            "Random Forest",
            RandomForestClassifier(max_features="sqrt", random_state=SEED, n_jobs=-1, **rf_p),
            None,
        ),
        (
            "XGBoost",
            "XGBoost",
            XGBClassifier(
                tree_method="hist",
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="mlogloss",
                random_state=SEED,
                n_jobs=-1,
                **xgb_p,
            ),
            None,
        ),
        (
            "kNN",
            "k-NN (Euclidean)",
            KNeighborsClassifier(metric="euclidean", n_jobs=-1, **knn_p),
            None,
        ),
        (
            "SVM_Linear",
            "SVM (Linear Reference)",
            SGDClassifier(loss="hinge", alpha=1e-4, max_iter=300, tol=1e-3, n_jobs=-1, random_state=SEED),
            None,
        ),
        (
            "SVM_RBF",
            "SVM (RBF Kernel)",
            SVC(kernel="rbf", cache_size=1000, max_iter=2500, random_state=SEED, **svm_p),
            15000,
        ),
    ]


def run_outer_10fold_cv(
    df: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    best_params: dict[str, Any],
    interim_dir: Path,
    tables_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run unified outer 10-fold Stratified CV across targets, feature sets, and models."""
    fold_records: list[dict[str, Any]] = []
    summary_records: list[dict[str, Any]] = []

    for target_col, classes in (("Label_1", list(VALID_L1)), ("Label_2", list(VALID_L2))):
        y_all = _encode_target(df[target_col], classes)
        oof_df = pd.DataFrame(
            {
                "row_idx": np.arange(len(df)),
                "fold_id": df["fold_id"].to_numpy(),
                "Label_1": df["Label_1"].astype(str),
                "Label_2": df["Label_2"].astype(str),
                "y_true": y_all,
            }
        )

        model_specs = _build_models(best_params[target_col])

        for feat_label, feat_cols in (
            ("All_Features", feature_sets["all_cleaned_features"]),
            ("Selected_18", feature_sets["consensus_18_features"]),
        ):
            print(f"Preparing fold cache for [{target_col} | {feat_label}] ({len(feat_cols)} features)...", flush=True)
            fold_cache: dict[tuple[int, int | None], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            for fold_id in range(10):
                tr_mask = (df["fold_id"] != fold_id).to_numpy()
                va_mask = (df["fold_id"] == fold_id).to_numpy()
                tr_df = df.loc[tr_mask]
                va_df = df.loc[va_mask]
                y_tr_raw = y_all[tr_mask]
                y_va = y_all[va_mask]

                X_tr_full, y_tr_full, X_va = prepare_training_fold(
                    tr_df, y_tr_raw, va_df, feat_cols,
                    scaler_type="standard", smote_mode="controlled",
                    target_col=target_col, max_train_samples=None, seed=SEED + fold_id,
                )
                fold_cache[(fold_id, None)] = (X_tr_full, y_tr_full, X_va, y_va, np.where(va_mask)[0])

                # Cap RBF SVM training fold at 15k stratified samples
                sss_cap = StratifiedShuffleSplit(n_splits=1, train_size=15000, random_state=SEED + fold_id)
                sub_idx, _ = next(sss_cap.split(X_tr_full, y_tr_full))
                fold_cache[(fold_id, 15000)] = (
                    X_tr_full[sub_idx], y_tr_full[sub_idx], X_va, y_va, np.where(va_mask)[0]
                )

            for model_key, display_name, base_est, cap in model_specs:
                oof_pred = np.empty(len(df), dtype=np.int32)
                oof_proba_store = np.zeros((len(df), len(classes)), dtype=np.float32)
                has_proba = True

                m_folds: list[dict[str, Any]] = []
                for fold_id in range(10):
                    X_tr, y_tr, X_va, y_va, va_idx = fold_cache[(fold_id, cap)]
                    from sklearn.base import clone
                    clf = clone(base_est)

                    t0 = time.perf_counter()
                    clf.fit(X_tr, y_tr)
                    train_s = time.perf_counter() - t0

                    y_pred, y_proba, infer_s = _predict_with_scores(clf, X_va)
                    oof_pred[va_idx] = y_pred
                    if y_proba is not None:
                        oof_proba_store[va_idx] = y_proba
                    else:
                        has_proba = False

                    metrics = compute_fold_metrics(y_va, y_pred, classes, y_proba)
                    infer_ms_1k = (infer_s / max(len(X_va), 1)) * 1000.0 * 1000.0

                    rec = {
                        "target": target_col,
                        "feature_set": feat_label,
                        "n_features": len(feat_cols),
                        "model_key": model_key,
                        "model_name": display_name,
                        "fold_id": fold_id,
                        "train_rows_fit": int(len(X_tr)),
                        "val_rows": int(len(X_va)),
                        "train_time_s": train_s,
                        "infer_ms_per_1k": infer_ms_1k,
                        **metrics,
                    }
                    fold_records.append(rec)
                    m_folds.append(rec)

                col_key = f"{model_key}__{feat_label}"
                oof_df[f"pred__{col_key}"] = oof_pred
                if has_proba and model_key in ("RandomForest", "XGBoost"):
                    for c_idx, c_name in enumerate(classes):
                        oof_df[f"prob__{col_key}__{c_name}"] = oof_proba_store[:, c_idx]

                cis = bootstrap_metric_ci(y_all, oof_pred, n_boot=500, seed=SEED)
                f_df = pd.DataFrame(m_folds)
                summary_records.append(
                    {
                        "target": target_col,
                        "feature_set": feat_label,
                        "n_features": len(feat_cols),
                        "model_key": model_key,
                        "model_name": display_name,
                        "acc_mean": float(f_df["accuracy"].mean()),
                        "acc_std": float(f_df["accuracy"].std(ddof=1)),
                        "acc_ci95_low": cis["accuracy_ci95"][0],
                        "acc_ci95_high": cis["accuracy_ci95"][1],
                        "macro_f1_mean": float(f_df["macro_f1"].mean()),
                        "macro_f1_std": float(f_df["macro_f1"].std(ddof=1)),
                        "macro_f1_ci95_low": cis["macro_f1_ci95"][0],
                        "macro_f1_ci95_high": cis["macro_f1_ci95"][1],
                        "macro_precision_mean": float(f_df["macro_precision"].mean()),
                        "macro_recall_mean": float(f_df["macro_recall"].mean()),
                        "weighted_f1_mean": float(f_df["weighted_f1"].mean()),
                        "roc_auc_macro_mean": float(f_df["roc_auc_macro"].mean()),
                        "pr_auc_macro_mean": float(f_df["pr_auc_macro"].mean()),
                        "train_time_total_s": float(f_df["train_time_s"].sum()),
                        "train_time_mean_s": float(f_df["train_time_s"].mean()),
                        "infer_ms_per_1k_mean": float(f_df["infer_ms_per_1k"].mean()),
                    }
                )
                print(
                    f"  [{target_col} | {feat_label}] {display_name:28s} "
                    f"Acc={f_df['accuracy'].mean():.4f} Macro-F1={f_df['macro_f1'].mean():.4f} "
                    f"Train/fold={f_df['train_time_s'].mean():.2f}s",
                    flush=True,
                )

        oof_df.to_parquet(interim_dir / f"oof_predictions_{target_col.lower()}.parquet", index=False)

    fold_metrics_df = pd.DataFrame(fold_records)
    summary_df = pd.DataFrame(summary_records)
    fold_metrics_df.to_csv(tables_dir / "cv_fold_metrics.csv", index=False)
    summary_df.to_csv(tables_dir / "cv_summary_metrics.csv", index=False)
    return fold_metrics_df, summary_df


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    interim_dir = root / "data" / "interim"
    tables_dir = root / "reports" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(interim_dir / "darknet_cleaned.parquet")
    with (interim_dir / "feature_sets.json").open("r", encoding="utf-8") as fh:
        feature_sets = json.load(fh)

    ablation_path = tables_dir / "scaler_smote_ablation.csv"
    if ablation_path.exists():
        print("1/3 Reusing saved scaler_smote_ablation.csv", flush=True)
    else:
        print("1/3 Running scaler, k-NN metric, and SMOTE ablations...", flush=True)
        run_ablations(df, feature_sets["consensus_18_features"], tables_dir)

    params_path = interim_dir / "best_hyperparams.json"
    if params_path.exists():
        print("2/3 Reusing saved best_hyperparams.json", flush=True)
        with params_path.open("r", encoding="utf-8") as fh:
            best_params = json.load(fh)
    else:
        print("2/3 Tuning hyperparameters on stratified 20% of dev folds (fold_id > 0)...", flush=True)
        df_dev = df.loc[df["fold_id"] > 0].reset_index(drop=True)
        best_params = tune_hyperparameters(df_dev, feature_sets["consensus_18_features"], interim_dir)

    print("3/3 Running outer 10-fold Stratified Cross-Validation...", flush=True)
    run_outer_10fold_cv(df, feature_sets, best_params, interim_dir, tables_dir)
    print("All modeling experiments complete.", flush=True)


if __name__ == "__main__":
    main()

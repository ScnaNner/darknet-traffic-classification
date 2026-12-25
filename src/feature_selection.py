"""Leak-free collinearity pruning and multi-method consensus feature selection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.model_selection import StratifiedShuffleSplit

SEED = 42


def _entropy_from_counts(counts: np.ndarray) -> float:
    """Compute Shannon entropy in bits from integer count array."""
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts[counts > 0] / total
    return float(-np.sum(probs * np.log2(probs)))


def _discretize_series(series: pd.Series, n_bins: int = 10) -> np.ndarray:
    """Discretize a continuous or low-cardinality series into integer bin codes."""
    arr = series.to_numpy()
    uniq = np.unique(arr)
    if len(uniq) <= n_bins:
        _, codes = np.unique(arr, return_inverse=True)
        return codes.astype(np.int32)
    try:
        binned = pd.qcut(series, q=n_bins, labels=False, duplicates="drop")
        return binned.fillna(0).to_numpy(dtype=np.int32)
    except ValueError:
        _, codes = np.unique(arr, return_inverse=True)
        return codes.astype(np.int32)


def compute_ig_and_gain_ratio(
    X_disc: np.ndarray,
    y_codes: np.ndarray,
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Shannon Information Gain, Gain Ratio, and feature entropy H(X) for every feature."""
    n_samples, n_features = X_disc.shape
    y_counts = np.bincount(y_codes)
    h_y = _entropy_from_counts(y_counts)
    n_classes = len(y_counts)

    ig = np.zeros(n_features, dtype=np.float64)
    gr = np.zeros(n_features, dtype=np.float64)
    h_x = np.zeros(n_features, dtype=np.float64)

    for j in range(n_features):
        col = X_disc[:, j]
        x_vals, x_inv, x_counts = np.unique(col, return_inverse=True, return_counts=True)
        hx = _entropy_from_counts(x_counts)
        h_x[j] = hx
        if len(x_vals) <= 1 or hx == 0.0:
            continue

        joint = np.zeros((len(x_vals), n_classes), dtype=np.int64)
        np.add.at(joint, (x_inv, y_codes), 1)

        cond_h = 0.0
        for b_idx in range(len(x_vals)):
            p_b = x_counts[b_idx] / n_samples
            cond_h += p_b * _entropy_from_counts(joint[b_idx])

        gain = max(0.0, h_y - cond_h)
        ig[j] = gain
        gr[j] = gain / hx if hx > 1e-12 else 0.0

    return ig, gr, h_x


def _symmetrical_uncertainty_matrix(X_disc: np.ndarray, h_x: np.ndarray) -> np.ndarray:
    """Compute pairwise Symmetrical Uncertainty SU(X_i, X_j) matrix on discretized features."""
    n_samples, n_features = X_disc.shape
    su = np.eye(n_features, dtype=np.float64)

    inv_list = []
    counts_list = []
    for j in range(n_features):
        _, inv, cnt = np.unique(X_disc[:, j], return_inverse=True, return_counts=True)
        inv_list.append(inv)
        counts_list.append(cnt)

    for i in range(n_features):
        if h_x[i] <= 1e-12:
            continue
        inv_i = inv_list[i]
        cnt_i = counts_list[i]
        n_i = len(cnt_i)
        for j in range(i + 1, n_features):
            if h_x[j] <= 1e-12:
                continue
            inv_j = inv_list[j]
            n_j = len(counts_list[j])
            joint = np.zeros((n_i, n_j), dtype=np.int64)
            np.add.at(joint, (inv_i, inv_j), 1)
            h_ij = _entropy_from_counts(joint.ravel())
            ig_ij = max(0.0, h_x[i] + h_x[j] - h_ij)
            val = (2.0 * ig_ij) / (h_x[i] + h_x[j])
            su[i, j] = su[j, i] = val

    return su


def run_cfs_best_first(
    r_cf: np.ndarray,
    r_ff: np.ndarray,
    feature_names: list[str],
    max_features: int = 25,
    max_stale: int = 5,
) -> tuple[list[str], np.ndarray]:
    """Hall's Correlation-based Feature Selection using Symmetrical Uncertainty and Best-First search."""
    n_features = len(feature_names)
    selected: list[int] = []
    remaining = set(range(n_features))
    best_merit = -1.0
    stale = 0

    def merit(subset: list[int]) -> float:
        k = len(subset)
        if k == 0:
            return 0.0
        mean_cf = float(np.mean(r_cf[subset]))
        if k == 1:
            return mean_cf
        sub_ff = r_ff[np.ix_(subset, subset)]
        mean_ff = float((np.sum(sub_ff) - k) / (k * (k - 1)))
        denom = np.sqrt(k + k * (k - 1) * mean_ff)
        return float((k * mean_cf) / max(denom, 1e-12))

    # Greedy forward Best-First search (Hall's CFS merit)
    order_ranks = np.full(n_features, n_features, dtype=np.float64)
    while remaining and len(selected) < max_features:
        best_cand = None
        best_cand_merit = -1.0
        for idx in sorted(remaining):
            m = merit(selected + [idx])
            if m > best_cand_merit:
                best_cand_merit = m
                best_cand = idx

        if best_cand is None:
            break

        selected.append(best_cand)
        remaining.remove(best_cand)
        order_ranks[best_cand] = len(selected)

        if best_cand_merit > best_merit + 1e-9:
            best_merit = best_cand_merit
            stale = 0
        else:
            stale += 1
            if stale >= max_stale:
                break

    if remaining:
        rem_sorted = sorted(remaining, key=lambda idx: (-r_cf[idx], idx))
        for offset, idx in enumerate(rem_sorted, start=len(selected) + 1):
            order_ranks[idx] = offset

    peak_merit = -1.0
    peak_k = 1
    for k in range(1, len(selected) + 1):
        m = merit(selected[:k])
        if m > peak_merit:
            peak_merit = m
            peak_k = k

    cfs_subset = [feature_names[i] for i in selected[:peak_k]]
    return cfs_subset, order_ranks


def _stratified_subsample(
    df: pd.DataFrame,
    target_col: str,
    n_samples: int,
    seed: int = SEED,
) -> pd.DataFrame:
    """Return a stratified subsample capped at n_samples."""
    if len(df) <= n_samples:
        return df
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n_samples, random_state=seed)
    idx, _ = next(sss.split(df, df[target_col]))
    return df.iloc[idx]


def prune_collinear_features(
    df_train: pd.DataFrame,
    feature_cols: list[str],
    threshold: float = 0.95,
) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Prune collinear pairs (|r| > threshold) keeping the feature with higher mean IG across Label_1 & Label_2."""
    X_disc = np.column_stack([_discretize_series(df_train[c]) for c in feature_cols])
    y1_codes = pd.Categorical(df_train["Label_1"]).codes
    y2_codes = pd.Categorical(df_train["Label_2"]).codes

    ig1, _, _ = compute_ig_and_gain_ratio(X_disc, y1_codes, feature_cols)
    ig2, _, _ = compute_ig_and_gain_ratio(X_disc, y2_codes, feature_cols)
    mean_ig = {col: float(0.5 * (ig1[i] + ig2[i])) for i, col in enumerate(feature_cols)}

    corr_matrix = df_train[feature_cols].corr(method="pearson").abs().fillna(0.0)

    pairs: list[tuple[float, str, str]] = []
    cols = list(feature_cols)
    corr_vals = corr_matrix.to_numpy()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r_val = float(corr_vals[i, j])
            if r_val > threshold:
                pairs.append((r_val, cols[i], cols[j]))
    pairs.sort(key=lambda x: -x[0])

    dropped: set[str] = set()
    pruned_records: list[dict[str, Any]] = []
    for r_val, c_a, c_b in pairs:
        if c_a in dropped or c_b in dropped:
            continue
        if mean_ig[c_a] >= mean_ig[c_b]:
            keep, drop = c_a, c_b
        else:
            keep, drop = c_b, c_a
        dropped.add(drop)
        pruned_records.append(
            {
                "dropped_feature": drop,
                "retained_partner": keep,
                "abs_pearson_r": round(r_val, 6),
                "retained_mean_ig": round(mean_ig[keep], 6),
                "dropped_mean_ig": round(mean_ig[drop], 6),
            }
        )

    kept_cols = [c for c in feature_cols if c not in dropped]
    pruned_df = pd.DataFrame(pruned_records)
    return kept_cols, pruned_df, corr_matrix


def _ranks_from_scores_desc(scores: np.ndarray) -> np.ndarray:
    """Convert descending scores to 1-based ordinal ranks (1 = best)."""
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    return ranks


def _borda_from_ranks(ranks: np.ndarray) -> np.ndarray:
    """Normalize 1-based ranks into [0, 1] Borda scores where 1.0 is top rank."""
    n = len(ranks)
    if n <= 1:
        return np.ones_like(ranks, dtype=np.float64)
    return (n - ranks) / (n - 1.0)


def rank_and_select_consensus(
    df_train: pd.DataFrame,
    candidate_cols: list[str],
    top_k: int = 18,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run IG, Gain Ratio, MI, CFS, and RF-RFE for Label_1 and Label_2 on fold_id > 0."""
    X_disc = np.column_stack([_discretize_series(df_train[c]) for c in candidate_cols])
    y1_codes = pd.Categorical(df_train["Label_1"]).codes
    y2_codes = pd.Categorical(df_train["Label_2"]).codes

    # Information Gain and Gain Ratio
    ig1, gr1, h_x = compute_ig_and_gain_ratio(X_disc, y1_codes, candidate_cols)
    ig2, gr2, _ = compute_ig_and_gain_ratio(X_disc, y2_codes, candidate_cols)

    # CFS via Symmetrical Uncertainty
    r_ff = _symmetrical_uncertainty_matrix(X_disc, h_x)
    h_y1 = _entropy_from_counts(np.bincount(y1_codes))
    h_y2 = _entropy_from_counts(np.bincount(y2_codes))
    su_cf1 = np.where((h_x + h_y1) > 0, (2.0 * ig1) / (h_x + h_y1), 0.0)
    su_cf2 = np.where((h_x + h_y2) > 0, (2.0 * ig2) / (h_x + h_y2), 0.0)

    cfs1_subset, cfs1_ranks = run_cfs_best_first(su_cf1, r_ff, candidate_cols)
    cfs2_subset, cfs2_ranks = run_cfs_best_first(su_cf2, r_ff, candidate_cols)

    # Mutual Information on stratified subsample
    mi_sub1 = _stratified_subsample(df_train, "Label_1", 30000, seed=seed)
    mi1 = mutual_info_classif(
        mi_sub1[candidate_cols].to_numpy(dtype=np.float64),
        pd.Categorical(mi_sub1["Label_1"]).codes,
        discrete_features=[c == "Protocol" for c in candidate_cols],
        random_state=seed,
    )
    mi_sub2 = _stratified_subsample(df_train, "Label_2", 30000, seed=seed + 1)
    mi2 = mutual_info_classif(
        mi_sub2[candidate_cols].to_numpy(dtype=np.float64),
        pd.Categorical(mi_sub2["Label_2"]).codes,
        discrete_features=[c == "Protocol" for c in candidate_cols],
        random_state=seed,
    )

    # RF-RFE wrapper on stratified subsample
    rfe_scores: dict[str, np.ndarray] = {}
    rfe_ranks: dict[str, np.ndarray] = {}
    for target_col, s_off in (("Label_1", 0), ("Label_2", 2)):
        rfe_sub = _stratified_subsample(df_train, target_col, 40000, seed=seed + s_off)
        y_sub = pd.Categorical(rfe_sub[target_col]).codes
        rf_est = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            random_state=seed,
            n_jobs=-1,
        )
        selector = RFE(estimator=rf_est, n_features_to_select=top_k, step=3)
        selector.fit(rfe_sub[candidate_cols].to_numpy(dtype=np.float64), y_sub)

        raw_rank = selector.ranking_.astype(np.float64)
        tie_imp = np.zeros(len(candidate_cols), dtype=np.float64)
        tie_imp[selector.support_] = selector.estimator_.feature_importances_
        order = np.lexsort((-tie_imp, raw_rank))
        strict_rank = np.empty(len(candidate_cols), dtype=np.float64)
        strict_rank[order] = np.arange(1, len(candidate_cols) + 1, dtype=np.float64)
        rfe_ranks[target_col] = strict_rank
        rfe_scores[target_col] = tie_imp

    ig1_rank = _ranks_from_scores_desc(ig1)
    gr1_rank = _ranks_from_scores_desc(gr1)
    mi1_rank = _ranks_from_scores_desc(mi1)

    ig2_rank = _ranks_from_scores_desc(ig2)
    gr2_rank = _ranks_from_scores_desc(gr2)
    mi2_rank = _ranks_from_scores_desc(mi2)

    score_l1 = (
        _borda_from_ranks(ig1_rank)
        + _borda_from_ranks(gr1_rank)
        + _borda_from_ranks(cfs1_ranks)
        + _borda_from_ranks(mi1_rank)
        + _borda_from_ranks(rfe_ranks["Label_1"])
    ) / 5.0

    score_l2 = (
        _borda_from_ranks(ig2_rank)
        + _borda_from_ranks(gr2_rank)
        + _borda_from_ranks(cfs2_ranks)
        + _borda_from_ranks(mi2_rank)
        + _borda_from_ranks(rfe_ranks["Label_2"])
    ) / 5.0

    consensus_score = 0.5 * (score_l1 + score_l2)

    rankings_df = pd.DataFrame(
        {
            "feature": candidate_cols,
            "ig_label1": ig1,
            "gr_label1": gr1,
            "mi_label1": mi1,
            "cfs_rank_label1": cfs1_ranks,
            "rfe_rank_label1": rfe_ranks["Label_1"],
            "borda_label1": score_l1,
            "ig_label2": ig2,
            "gr_label2": gr2,
            "mi_label2": mi2,
            "cfs_rank_label2": cfs2_ranks,
            "rfe_rank_label2": rfe_ranks["Label_2"],
            "borda_label2": score_l2,
            "consensus_score": consensus_score,
            "in_cfs_label1": [c in cfs1_subset for c in candidate_cols],
            "in_cfs_label2": [c in cfs2_subset for c in candidate_cols],
        }
    ).sort_values("consensus_score", ascending=False).reset_index(drop=True)

    rankings_df["consensus_rank"] = np.arange(1, len(rankings_df) + 1)
    consensus_18 = rankings_df.head(top_k)["feature"].tolist()
    l1_top18 = rankings_df.sort_values("borda_label1", ascending=False).head(top_k)["feature"].tolist()
    l2_top18 = rankings_df.sort_values("borda_label2", ascending=False).head(top_k)["feature"].tolist()

    meta = {
        "top_k": top_k,
        "consensus_18_features": consensus_18,
        "label1_top18_features": l1_top18,
        "label2_top18_features": l2_top18,
        "cfs_label1_subset": cfs1_subset,
        "cfs_label2_subset": cfs2_subset,
    }
    return rankings_df, meta


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    interim_dir = root / "data" / "interim"
    tables_dir = root / "reports" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(interim_dir / "darknet_cleaned.parquet")
    with (interim_dir / "cleaning_report.json").open("r", encoding="utf-8") as fh:
        clean_report = json.load(fh)
    all_features: list[str] = clean_report["cleaned_features"]

    # Fit feature selection on dev folds only (fold_id > 0)
    df_train = df.loc[df["fold_id"] > 0].copy()

    non_collinear, pruned_df, corr_matrix = prune_collinear_features(
        df_train=df_train,
        feature_cols=all_features,
        threshold=0.95,
    )
    rankings_df, meta = rank_and_select_consensus(
        df_train=df_train,
        candidate_cols=non_collinear,
        top_k=18,
        seed=SEED,
    )

    feature_sets = {
        "all_cleaned_features": all_features,
        "non_collinear_features": non_collinear,
        **meta,
    }

    pruned_df.to_csv(tables_dir / "collinearity_pruned_pairs.csv", index=False)
    rankings_df.to_csv(tables_dir / "feature_selection_rankings.csv", index=False)
    corr_matrix.to_parquet(interim_dir / "pearson_corr_train.parquet")
    with (interim_dir / "feature_sets.json").open("w", encoding="utf-8") as fh:
        json.dump(feature_sets, fh, indent=2)

    print("Feature selection complete (fit strictly on fold_id > 0):")
    print(f"  All cleaned features:   {len(all_features)}")
    print(f"  Collinear dropped:      {len(all_features) - len(non_collinear)}")
    print(f"  Non-collinear pool:     {len(non_collinear)}")
    print(f"  Consensus 18 features:  {meta['consensus_18_features']}")


if __name__ == "__main__":
    main()

"""Deterministic data cleaning, label harmonization, fold assignment, and outlier diagnostics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import StratifiedKFold

SEED = 42

VALID_L1 = ("Non-Tor", "Non-VPN", "Tor", "VPN")
VALID_L2 = (
    "Audio-Streaming",
    "Browsing",
    "Chat",
    "Email",
    "File-Transfer",
    "P2P",
    "Video-Streaming",
    "VOIP",
)

L1_CANONICAL_MAP = {
    "non-tor": "Non-Tor",
    "nontor": "Non-Tor",
    "non_tor": "Non-Tor",
    "non-vpn": "Non-VPN",
    "nonvpn": "Non-VPN",
    "non_vpn": "Non-VPN",
    "tor": "Tor",
    "vpn": "VPN",
}

L2_CANONICAL_MAP = {
    "audio-streaming": "Audio-Streaming",
    "audiostreaming": "Audio-Streaming",
    "audio_streaming": "Audio-Streaming",
    "audio-stream": "Audio-Streaming",
    "browsing": "Browsing",
    "chat": "Chat",
    "email": "Email",
    "file-transfer": "File-Transfer",
    "filetransfer": "File-Transfer",
    "file_transfer": "File-Transfer",
    "transfer": "File-Transfer",
    "p2p": "P2P",
    "video-streaming": "Video-Streaming",
    "videostreaming": "Video-Streaming",
    "video_streaming": "Video-Streaming",
    "video-stream": "Video-Streaming",
    "voip": "VOIP",
}

IDENTIFIER_CANDIDATES = {
    "flow id",
    "src ip",
    "source ip",
    "dst ip",
    "destination ip",
    "timestamp",
}


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 checksum of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_raw_csv(raw_path: Path) -> pd.DataFrame:
    """Read raw CIC-Darknet2020 CSV with UTF-8/latin-1 fallback."""
    try:
        return pd.read_csv(raw_path, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(raw_path, low_memory=False, encoding="latin-1")


def _resolve_target_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip header whitespace and normalize hierarchical label column names."""
    df = df.copy()
    stripped_cols = [str(c).strip() for c in df.columns]
    df.columns = stripped_cols

    cols_lower = [c.lower() for c in df.columns]
    if "label_1" in cols_lower and "label_2" in cols_lower:
        rename_map = {
            df.columns[cols_lower.index("label_1")]: "Label_1",
            df.columns[cols_lower.index("label_2")]: "Label_2",
        }
        return df.rename(columns=rename_map)

    if "label-1" in cols_lower and "label-2" in cols_lower:
        rename_map = {
            df.columns[cols_lower.index("label-1")]: "Label_1",
            df.columns[cols_lower.index("label-2")]: "Label_2",
        }
        return df.rename(columns=rename_map)

    if "label" in cols_lower and "label.1" in cols_lower:
        return df.rename(
            columns={
                df.columns[cols_lower.index("label")]: "Label_1",
                df.columns[cols_lower.index("label.1")]: "Label_2",
            }
        )

    label_indices = [i for i, c in enumerate(cols_lower) if c == "label"]
    if len(label_indices) == 2:
        new_cols = list(df.columns)
        new_cols[label_indices[0]] = "Label_1"
        new_cols[label_indices[1]] = "Label_2"
        df.columns = new_cols
        return df

    raise ValueError(f"Could not locate two hierarchical label columns in: {list(df.columns[-5:])}")


def _canonicalize_label(series: pd.Series, mapping: dict[str, str]) -> pd.Series:
    """Normalize string label series via canonical lookup."""
    cleaned = series.astype(str).str.strip().str.lower().str.replace(" ", "-", regex=False)
    return cleaned.map(mapping)


def _assign_stratified_folds(df: pd.DataFrame, n_splits: int = 10, seed: int = SEED) -> pd.Series:
    """Assign deterministic stratified folds on joint Label_1__Label_2 with fallback for tiny cells."""
    joint = df["Label_1"].astype(str) + "__" + df["Label_2"].astype(str)
    counts = joint.value_counts()
    rare_strata = set(counts[counts < n_splits].index)
    strata = joint.where(~joint.isin(rare_strata), df["Label_1"].astype(str))

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_ids = np.empty(len(df), dtype=np.int32)
    for fold_idx, (_, val_idx) in enumerate(skf.split(df, strata)):
        fold_ids[val_idx] = fold_idx
    return pd.Series(fold_ids, index=df.index, name="fold_id")


def load_and_clean_darknet(
    raw_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run deterministic cleaning funnel on CIC-Darknet2020 and return clean DataFrame, funnel table, and audit report."""
    raw_df = _read_raw_csv(raw_path)
    raw_rows, raw_cols = raw_df.shape
    sha256 = compute_sha256(raw_path)

    df = _resolve_target_columns(raw_df)
    funnel_steps: list[dict[str, Any]] = [
        {
            "stage": "01_raw_loaded",
            "rows_remaining": int(len(df)),
            "rows_removed": 0,
            "cols_remaining": int(df.shape[1]),
            "tor_rows": int((_canonicalize_label(df["Label_1"], L1_CANONICAL_MAP) == "Tor").sum()),
            "notes": f"Raw CSV loaded (SHA-256: {sha256[:12]}...)",
        }
    ]

    # Normalize and validate target labels
    raw_l1_unique = sorted(df["Label_1"].dropna().astype(str).str.strip().unique().tolist())
    raw_l2_unique = sorted(df["Label_2"].dropna().astype(str).str.strip().unique().tolist())

    df["Label_1"] = _canonicalize_label(df["Label_1"], L1_CANONICAL_MAP)
    df["Label_2"] = _canonicalize_label(df["Label_2"], L2_CANONICAL_MAP)

    valid_target_mask = df["Label_1"].isin(VALID_L1) & df["Label_2"].isin(VALID_L2)
    malformed_rows = df.loc[~valid_target_mask]
    n_malformed = int((~valid_target_mask).sum())
    df = df.loc[valid_target_mask].copy()
    funnel_steps.append(
        {
            "stage": "02_valid_harmonized_targets",
            "rows_remaining": int(len(df)),
            "rows_removed": n_malformed,
            "cols_remaining": int(df.shape[1]),
            "tor_rows": int((df["Label_1"] == "Tor").sum()),
            "notes": "Dropped missing/non-schema target rows; harmonized Label-1 (4) and Label-2 (8).",
        }
    )

    id_cols = [c for c in df.columns if c.lower() in IDENTIFIER_CANDIDATES]
    df = df.drop(columns=id_cols)
    funnel_steps.append(
        {
            "stage": "03_drop_identifiers",
            "rows_remaining": int(len(df)),
            "rows_removed": 0,
            "cols_remaining": int(df.shape[1]),
            "tor_rows": int((df["Label_1"] == "Tor").sum()),
            "notes": f"Dropped identifiers: {id_cols}",
        }
    )

    feature_cols = [c for c in df.columns if c not in ("Label_1", "Label_2")]

    # Count Inf/NaN before numeric coercion
    inf_tokens = {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
    inf_cell_count = 0
    nan_cell_count = 0
    for col in feature_cols:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            inf_cell_count += int(np.isinf(s.to_numpy(dtype=np.float64, copy=False)).sum())
            nan_cell_count += int(s.isna().sum())
        else:
            s_str = s.astype(str).str.strip().str.lower()
            inf_cell_count += int(s_str.isin(inf_tokens).sum())
            nan_cell_count += int((s.isna() | (s_str == "nan") | (s_str == "")).sum())
            df[col] = pd.to_numeric(s, errors="coerce")

    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)

    neg_duration_removed = 0
    if "Flow Duration" in df.columns:
        neg_mask = df["Flow Duration"] < 0
        neg_duration_removed = int(neg_mask.sum())
        if neg_duration_removed > 0:
            df = df.loc[~neg_mask].copy()
    funnel_steps.append(
        {
            "stage": "04_drop_negative_duration",
            "rows_remaining": int(len(df)),
            "rows_removed": neg_duration_removed,
            "cols_remaining": int(df.shape[1]),
            "tor_rows": int((df["Label_1"] == "Tor").sum()),
            "notes": "Removed rows with Flow Duration < 0 (CICFlowMeter timestamp skew).",
        }
    )

    nan_row_mask = df[feature_cols].isna().any(axis=1)
    n_nan_rows = int(nan_row_mask.sum())
    nan_pct = n_nan_rows / max(len(df), 1)
    tor_total = max(int((df["Label_1"] == "Tor").sum()), 1)
    tor_nan = int((nan_row_mask & (df["Label_1"] == "Tor")).sum())
    tor_nan_pct = tor_nan / tor_total
    nan_by_l1 = df.loc[nan_row_mask, "Label_1"].value_counts().to_dict()

    if n_nan_rows > 0 and nan_pct < 0.005 and tor_nan_pct < 0.01:
        df = df.loc[~nan_row_mask].copy()
        nan_action = "dropped_negligible"
        rows_removed_nan = n_nan_rows
    else:
        nan_action = "retained_for_fold_imputation"
        rows_removed_nan = 0

    funnel_steps.append(
        {
            "stage": "05_handle_nan_inf",
            "rows_remaining": int(len(df)),
            "rows_removed": rows_removed_nan,
            "cols_remaining": int(df.shape[1]),
            "tor_rows": int((df["Label_1"] == "Tor").sum()),
            "notes": f"Action={nan_action}; detected {n_nan_rows} rows ({nan_pct:.4%}) with NaN/Inf.",
        }
    )

    # Drop constant and exact duplicate columns
    constant_cols = [c for c in feature_cols if df[c].nunique(dropna=True) <= 1]
    if constant_cols:
        df = df.drop(columns=constant_cols)
        feature_cols = [c for c in feature_cols if c not in constant_cols]

    duplicate_cols: list[str] = []
    seen_hashes: dict[bytes, str] = {}
    for col in feature_cols:
        arr_bytes = np.ascontiguousarray(df[col].to_numpy()).tobytes()
        if arr_bytes in seen_hashes:
            duplicate_cols.append(col)
        else:
            seen_hashes[arr_bytes] = col
    if duplicate_cols:
        df = df.drop(columns=duplicate_cols)
        feature_cols = [c for c in feature_cols if c not in duplicate_cols]

    funnel_steps.append(
        {
            "stage": "06_drop_constant_and_dup_cols",
            "rows_remaining": int(len(df)),
            "rows_removed": 0,
            "cols_remaining": int(df.shape[1]),
            "tor_rows": int((df["Label_1"] == "Tor").sum()),
            "notes": f"Dropped {len(constant_cols)} constant cols and {len(duplicate_cols)} duplicate cols.",
        }
    )

    # Drop exact and conflicting-label duplicate rows
    before_exact_dup = len(df)
    df = df.drop_duplicates(subset=feature_cols + ["Label_1", "Label_2"], keep="first").copy()
    exact_dups_removed = before_exact_dup - len(df)
    funnel_steps.append(
        {
            "stage": "07_drop_exact_duplicate_rows",
            "rows_remaining": int(len(df)),
            "rows_removed": exact_dups_removed,
            "cols_remaining": int(df.shape[1]),
            "tor_rows": int((df["Label_1"] == "Tor").sum()),
            "notes": "Removed exact duplicate feature+label rows.",
        }
    )

    before_conflict = len(df)
    df = df.drop_duplicates(subset=feature_cols, keep=False).copy()
    conflicting_dups_removed = before_conflict - len(df)
    funnel_steps.append(
        {
            "stage": "08_drop_conflicting_duplicates",
            "rows_remaining": int(len(df)),
            "rows_removed": conflicting_dups_removed,
            "cols_remaining": int(df.shape[1]),
            "tor_rows": int((df["Label_1"] == "Tor").sum()),
            "notes": "Removed ambiguous feature vectors carrying conflicting labels.",
        }
    )

    df = df.reset_index(drop=True)
    if "Protocol" in df.columns:
        df["Protocol"] = df["Protocol"].round().astype(np.int64)

    df["fold_id"] = _assign_stratified_folds(df, n_splits=10, seed=SEED)

    assert sorted(df["Label_1"].unique().tolist()) == sorted(VALID_L1)
    assert sorted(df["Label_2"].unique().tolist()) == sorted(VALID_L2)
    assert int(df[feature_cols].isna().sum().sum()) == 0
    assert int(np.isinf(df[feature_cols].to_numpy(dtype=np.float64)).sum()) == 0

    funnel_df = pd.DataFrame(funnel_steps)
    report: dict[str, Any] = {
        "raw_shape": [raw_rows, raw_cols],
        "sha256": sha256,
        "cleaned_shape": [int(df.shape[0]), int(df.shape[1])],
        "n_cleaned_features": len(feature_cols),
        "cleaned_features": feature_cols,
        "raw_label1_values": raw_l1_unique,
        "raw_label2_values": raw_l2_unique,
        "dropped_identifier_cols": id_cols,
        "dropped_constant_cols": constant_cols,
        "dropped_duplicate_cols": duplicate_cols,
        "inf_cells_detected": inf_cell_count,
        "nan_cells_detected": nan_cell_count,
        "nan_inf_rows_detected": n_nan_rows,
        "nan_inf_rows_by_label1": nan_by_l1,
        "nan_action": nan_action,
        "malformed_target_rows_removed": n_malformed,
        "malformed_examples_head": malformed_rows[["Label_1", "Label_2"]].head(5).to_dict(orient="records"),
        "negative_flow_duration_removed": neg_duration_removed,
        "exact_duplicate_rows_removed": exact_dups_removed,
        "conflicting_duplicate_rows_removed": conflicting_dups_removed,
        "label1_distribution": df["Label_1"].value_counts().to_dict(),
        "label2_distribution": df["Label_2"].value_counts().to_dict(),
        "fold_distribution": df["fold_id"].value_counts().sort_index().to_dict(),
    }
    return df, funnel_df, report


def run_outlier_diagnostics(
    df: pd.DataFrame,
    feature_cols: list[str],
    seed: int = SEED,
) -> pd.DataFrame:
    """Fit IQR, Z-score, and Isolation Forest strictly on fold_id > 0 and profile flag rates by class."""
    train_mask = df["fold_id"] > 0
    X_train = df.loc[train_mask, feature_cols].to_numpy(dtype=np.float64)
    X_all = df[feature_cols].to_numpy(dtype=np.float64)

    # Fit outlier detectors on dev folds only (fold_id > 0)
    q1 = np.percentile(X_train, 25, axis=0)
    q3 = np.percentile(X_train, 75, axis=0)
    iqr = np.where((q3 - q1) > 0, q3 - q1, 1e-9)
    iqr_15_any = np.any((X_all < q1 - 1.5 * iqr) | (X_all > q3 + 1.5 * iqr), axis=1)
    iqr_30_any = np.any((X_all < q1 - 3.0 * iqr) | (X_all > q3 + 3.0 * iqr), axis=1)

    mean = np.mean(X_train, axis=0)
    std = np.where(np.std(X_train, axis=0) > 0, np.std(X_train, axis=0), 1e-9)
    z_gt3_any = np.any(np.abs((X_all - mean) / std) > 3.0, axis=1)
    z_gt3_multi5 = np.sum(np.abs((X_all - mean) / std) > 3.0, axis=1) >= 5

    iso = IsolationForest(n_estimators=150, contamination=0.01, random_state=seed, n_jobs=-1)
    iso.fit(X_train)
    iso_flag = iso.predict(X_all) == -1

    diag = pd.DataFrame(
        {
            "Label_1": df["Label_1"],
            "Label_2": df["Label_2"],
            "is_train_dev": train_mask,
            "iqr_1_5_any": iqr_15_any,
            "iqr_3_0_any": iqr_30_any,
            "z_gt3_any": z_gt3_any,
            "z_gt3_5plus_feats": z_gt3_multi5,
            "isoforest_1pct": iso_flag,
        }
    )

    records: list[dict[str, Any]] = []
    for level in ("Label_1", "Label_2"):
        grouped = diag.groupby(level, observed=True)
        for cls_name, grp in grouped:
            records.append(
                {
                    "hierarchy_level": level,
                    "class_name": cls_name,
                    "total_rows": int(len(grp)),
                    "iqr_1_5_any_pct": round(100.0 * grp["iqr_1_5_any"].mean(), 2),
                    "iqr_3_0_any_pct": round(100.0 * grp["iqr_3_0_any"].mean(), 2),
                    "z_gt3_any_pct": round(100.0 * grp["z_gt3_any"].mean(), 2),
                    "z_gt3_5plus_feats_pct": round(100.0 * grp["z_gt3_5plus_feats"].mean(), 2),
                    "isoforest_1pct_flag_pct": round(100.0 * grp["isoforest_1pct"].mean(), 2),
                }
            )
    return pd.DataFrame(records)


def save_cleaning_outputs(
    df: pd.DataFrame,
    funnel_df: pd.DataFrame,
    outlier_df: pd.DataFrame,
    report: dict[str, Any],
    interim_dir: Path,
    tables_dir: Path,
) -> None:
    """Persist cleaned dataset, fold assignments, cleaning funnel, and outlier summary."""
    interim_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    df.to_parquet(interim_dir / "darknet_cleaned.parquet", index=False)
    df[["fold_id", "Label_1", "Label_2"]].to_csv(interim_dir / "fold_ids.csv", index=True)
    funnel_df.to_csv(tables_dir / "cleaning_funnel.csv", index=False)
    outlier_df.to_csv(tables_dir / "outlier_diagnostics_by_class.csv", index=False)

    cross_tab = pd.crosstab(df["Label_1"], df["Label_2"], margins=True)
    cross_tab.to_csv(tables_dir / "hierarchical_class_crosstab.csv")

    with (interim_dir / "cleaning_report.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

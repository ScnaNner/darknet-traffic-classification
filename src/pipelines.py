"""Leak-free preprocessing, scaling, and controlled SMOTE pipelines."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

SEED = 42


def build_preprocessor(
    feature_cols: list[str],
    scaler_type: str = "standard",
) -> ColumnTransformer:
    """Build ColumnTransformer encoding Protocol and scaling continuous features."""
    cat_cols = [c for c in feature_cols if c == "Protocol"]
    num_cols = [c for c in feature_cols if c != "Protocol"]

    if scaler_type == "standard":
        scaler = StandardScaler()
    elif scaler_type == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unsupported scaler_type: {scaler_type}")

    transformers: list[tuple[str, Any, list[str]]] = [("num", scaler, num_cols)]
    if cat_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def compute_smote_strategy(
    y_train: np.ndarray,
    mode: str = "controlled",
    target_col: str = "Label_1",
) -> dict[int, int] | str | None:
    """Compute leak-free SMOTE target counts strictly from training fold label frequencies."""
    if mode == "none":
        return None
    if mode == "full":
        return "not majority"
    if mode != "controlled":
        raise ValueError(f"Unsupported SMOTE mode: {mode}")

    counts = Counter(int(v) for v in y_train)
    maj_count = max(counts.values())
    ratio = 0.25 if target_col == "Label_1" else 0.30
    target_floor = int(round(ratio * maj_count))
    strategy: dict[int, int] = {}
    for cls_id, cnt in counts.items():
        if cnt < target_floor:
            strategy[cls_id] = target_floor
    return strategy if strategy else None


def prepare_training_fold(
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    X_val_df: pd.DataFrame,
    feature_cols: list[str],
    scaler_type: str = "standard",
    smote_mode: str = "controlled",
    target_col: str = "Label_1",
    max_train_samples: int | None = None,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit preprocessor & SMOTE strictly on training fold and transform validation fold."""
    prep = build_preprocessor(feature_cols, scaler_type=scaler_type)
    X_tr = prep.fit_transform(X_train_df[feature_cols])
    X_va = prep.transform(X_val_df[feature_cols])

    strategy = compute_smote_strategy(y_train, mode=smote_mode, target_col=target_col)
    if strategy is not None:
        min_count = min(Counter(int(v) for v in y_train).values())
        k_neighbors = min(5, max(1, min_count - 1))
        smote = SMOTE(
            sampling_strategy=strategy,
            k_neighbors=k_neighbors,
            random_state=seed,
        )
        X_tr, y_tr = smote.fit_resample(X_tr, y_train)
    else:
        y_tr = y_train

    if max_train_samples is not None and len(X_tr) > max_train_samples:
        sss = StratifiedShuffleSplit(
            n_splits=1,
            train_size=max_train_samples,
            random_state=seed,
        )
        sub_idx, _ = next(sss.split(X_tr, y_tr))
        X_tr = X_tr[sub_idx]
        y_tr = y_tr[sub_idx]

    return np.asarray(X_tr, dtype=np.float32), np.asarray(y_tr, dtype=np.int32), np.asarray(X_va, dtype=np.float32)

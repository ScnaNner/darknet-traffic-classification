"""Export synchronized CSV and strictly typed WEKA ARFF datasets with validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.cleaning import VALID_L1, VALID_L2

SEED = 42


def _quote_arff_name(name: str) -> str:
    """Safely quote an ARFF attribute or relation name."""
    escaped = name.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def write_and_validate_arff(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    class_values: tuple[str, ...],
    relation_name: str,
    out_path: Path,
) -> None:
    """Write a clean WEKA-compliant ARFF file and validate header/data integrity."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    protocol_vals: list[int] = []
    if "Protocol" in feature_cols:
        protocol_vals = sorted(df["Protocol"].round().astype(int).unique().tolist())

    lines: list[str] = [f"@RELATION {_quote_arff_name(relation_name)}", ""]
    for col in feature_cols:
        if col == "Protocol":
            nom = ",".join(str(v) for v in protocol_vals)
            lines.append(f"@ATTRIBUTE {_quote_arff_name(col)} {{{nom}}}")
        else:
            lines.append(f"@ATTRIBUTE {_quote_arff_name(col)} NUMERIC")

    cls_str = ",".join(class_values)
    lines.append(f"@ATTRIBUTE class {{{cls_str}}}")
    lines.append("")
    lines.append("@DATA")

    data_df = df[feature_cols].copy()
    if "Protocol" in data_df.columns:
        data_df["Protocol"] = data_df["Protocol"].round().astype(int).astype(str)
    data_df["__target__"] = df[target_col].astype(str)

    num_cols = [c for c in feature_cols if c != "Protocol"]
    num_arr = data_df[num_cols].to_numpy(dtype=np.float64)
    if np.isnan(num_arr).any() or np.isinf(num_arr).any():
        raise ValueError(f"Cannot write ARFF {out_path.name}: contains NaN or Inf values.")

    with out_path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
        data_df.to_csv(fh, header=False, index=False, lineterminator="\n")

    # Verify written ARFF structure and row count
    attr_count = 0
    data_rows = 0
    in_data = False
    with out_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if not in_data:
                if s.upper().startswith("@ATTRIBUTE"):
                    attr_count += 1
                elif s.upper() == "@DATA":
                    in_data = True
            else:
                if "?" in s or "nan" in s.lower() or "inf" in s.lower():
                    raise ValueError(f"Invalid missing/inf token found in {out_path.name}: {s[:80]}")
                data_rows += 1

    assert attr_count == len(feature_cols) + 1, f"Attr mismatch in {out_path.name}"
    assert data_rows == len(df), f"Row count mismatch in {out_path.name}"


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    interim_dir = root / "data" / "interim"
    proc_dir = root / "data" / "processed"
    demo_dir = root / "weka_orange"

    df = pd.read_parquet(interim_dir / "darknet_cleaned.parquet")
    with (interim_dir / "feature_sets.json").open("r", encoding="utf-8") as fh:
        fsets = json.load(fh)

    all_feats = fsets["all_cleaned_features"]
    sel18_feats = fsets["consensus_18_features"]

    exports = [
        (all_feats, "Label_1", VALID_L1, "darknet_all_label1", proc_dir / "darknet_all_features_label1.arff"),
        (sel18_feats, "Label_1", VALID_L1, "darknet_sel18_label1", proc_dir / "darknet_selected18_label1.arff"),
        (all_feats, "Label_2", VALID_L2, "darknet_all_label2", proc_dir / "darknet_all_features_label2.arff"),
        (sel18_feats, "Label_2", VALID_L2, "darknet_sel18_label2", proc_dir / "darknet_selected18_label2.arff"),
    ]
    for feats, tgt, classes, rel, path in exports:
        write_and_validate_arff(df, feats, tgt, classes, rel, path)

    df[sel18_feats + ["Label_1", "Label_2", "fold_id"]].to_csv(
        proc_dir / "darknet_selected18.csv", index=False
    )
    df[all_feats + ["Label_1", "Label_2", "fold_id"]].to_csv(
        proc_dir / "darknet_all_features.csv", index=False
    )

    # 5,000-row stratified demo slice from held-out fold 0
    fold0 = df.loc[df["fold_id"] == 0].copy()
    demo_size = min(5000, len(fold0))
    if demo_size < len(fold0):
        joint = fold0["Label_1"].astype(str) + "__" + fold0["Label_2"].astype(str)
        rare = set(joint.value_counts()[joint.value_counts() < 2].index)
        strata = joint.where(~joint.isin(rare), fold0["Label_1"].astype(str))
        sss = StratifiedShuffleSplit(n_splits=1, train_size=demo_size, random_state=SEED)
        idx, _ = next(sss.split(fold0, strata))
        demo_df = fold0.iloc[idx].copy()
    else:
        demo_df = fold0.copy()

    write_and_validate_arff(
        demo_df, sel18_feats, "Label_1", VALID_L1, "demo_sel18_label1", demo_dir / "demo_sample_stratified_label1.arff"
    )
    write_and_validate_arff(
        demo_df, sel18_feats, "Label_2", VALID_L2, "demo_sel18_label2", demo_dir / "demo_sample_stratified_label2.arff"
    )
    demo_df[sel18_feats + ["Label_1", "Label_2"]].to_csv(
        demo_dir / "demo_sample_stratified_selected18.csv", index=False
    )

    print("Validated ARFF and CSV exports written to data/processed/ and weka_orange/.")


if __name__ == "__main__":
    main()

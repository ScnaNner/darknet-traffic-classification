"""CLI entrypoint for Phase 1 deterministic cleaning and outlier diagnostics."""

from __future__ import annotations

from pathlib import Path

from src.cleaning import load_and_clean_darknet, run_outlier_diagnostics, save_cleaning_outputs


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    raw_path = root / "data" / "raw" / "Darknet.CSV"
    if not raw_path.exists():
        raise FileNotFoundError(f"Expected raw dataset at {raw_path}")

    df, funnel_df, report = load_and_clean_darknet(raw_path)
    outlier_df = run_outlier_diagnostics(df, report["cleaned_features"])
    save_cleaning_outputs(
        df=df,
        funnel_df=funnel_df,
        outlier_df=outlier_df,
        report=report,
        interim_dir=root / "data" / "interim",
        tables_dir=root / "reports" / "tables",
    )

    print("Cleaning complete:")
    print(f"  Raw shape:     {report['raw_shape']}")
    print(f"  Cleaned shape: {report['cleaned_shape']} ({report['n_cleaned_features']} features)")
    print(f"  Label_1 counts: {report['label1_distribution']}")
    print(f"  Label_2 counts: {report['label2_distribution']}")


if __name__ == "__main__":
    main()

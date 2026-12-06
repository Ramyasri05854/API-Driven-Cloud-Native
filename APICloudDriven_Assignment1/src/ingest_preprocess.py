from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def ensure_raw_dataset(raw_path: str = "data/raw/tumor_data.csv") -> Path:
    path = Path(raw_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        data = load_breast_cancer(as_frame=True)
        df = data.frame.copy()
        df["diagnosis_label"] = df["target"].map({0: "malignant", 1: "benign"})
        df["radius_tier"] = pd.qcut(
            df["mean radius"], q=3, labels=["low", "medium", "high"]
        ).astype(str)

        rng = np.random.default_rng(42)
        for col in ["mean texture", "mean area"]:
            idx = rng.choice(df.index, size=12, replace=False)
            df.loc[idx, col] = np.nan
        cat_idx = rng.choice(df.index, size=8, replace=False)
        df.loc[cat_idx, "radius_tier"] = np.nan

        df.to_csv(path, index=False)
    return path


def run_preprocessing(
    raw_csv_path: str = "data/raw/tumor_data.csv",
    target_col: str = "target",
    output_dir: str = "data/processed",
) -> dict:
    raw_file = ensure_raw_dataset(raw_csv_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_file)

    dtypes_before = df.dtypes.astype(str).to_dict()
    missing_before = df.isna().sum().to_dict()
    summary_stats = df.describe(include="all").fillna("N/A").to_dict()

    exclude_cols = {target_col, "diagnosis_label"}
    num_cols = [
        c for c in df.select_dtypes(include=["number"]).columns if c not in exclude_cols
    ]
    cat_cols = [
        c for c in df.columns if c not in num_cols and c not in exclude_cols
    ]

    df_imputed = df.copy()
    if num_cols:
        imputer = SimpleImputer(strategy="median")
        df_imputed[num_cols] = imputer.fit_transform(df_imputed[num_cols])

    for col in cat_cols:
        if df_imputed[col].isna().any():
            mode_val = df_imputed[col].mode(dropna=True)
            df_imputed[col] = df_imputed[col].fillna(
                mode_val.iloc[0] if not mode_val.empty else "unknown"
            )

    missing_after = df_imputed[num_cols + cat_cols].isna().sum().to_dict()

    df_normalized = df_imputed.copy()
    if num_cols:
        scaler = StandardScaler()
        df_normalized[num_cols] = scaler.fit_transform(df_imputed[num_cols])

    imputed_path = out_dir / "preprocessed_data.csv"
    normalized_path = out_dir / "normalized_data.csv"
    report_path = out_dir / "preprocessing_report.json"

    df_imputed.to_csv(imputed_path, index=False)
    df_normalized.to_csv(normalized_path, index=False)

    report = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_columns": num_cols,
        "categorical_columns": cat_cols,
        "dtypes": dtypes_before,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "total_missing_before": int(sum(missing_before.values())),
        "total_missing_after": int(sum(missing_after.values())),
        "summary_stats": summary_stats,
        "preprocessed_file": str(imputed_path),
        "normalized_file": str(normalized_path),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
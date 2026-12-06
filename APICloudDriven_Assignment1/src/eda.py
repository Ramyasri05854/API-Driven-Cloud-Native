from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import chi2_contingency, f_oneway
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder


def run_eda(
    preprocessed_csv: str = "data/processed/preprocessed_data.csv",
    target_col: str = "target",
    output_dir: str = "data/processed/eda",
) -> dict:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(preprocessed_csv)
    key_num = [
        c for c in ["mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness"]
        if c in df.columns
    ]

    corr_matrix = df[key_num].corr(method="pearson") if key_num else pd.DataFrame()
    top_target_corr = {}
    num_all = [c for c in df.select_dtypes(include=["number"]).columns if c != target_col]
    if num_all and target_col in df.columns:
        corrs = df[num_all].corrwith(df[target_col]).dropna().abs().sort_values(ascending=False)
        top_target_corr = corrs.head(8).round(4).to_dict()

    df_feat = df.copy()
    if "mean area" in df_feat.columns:
        df_feat["area_bin"] = pd.cut(
            df_feat["mean area"],
            bins=3,
            labels=["small_area", "medium_area", "large_area"],
        ).astype(str)

    cat_cols = [c for c in ["radius_tier", "area_bin"] if c in df_feat.columns]
    encoded_cols = []
    if cat_cols:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        enc_arr = encoder.fit_transform(df_feat[cat_cols])
        enc_names = encoder.get_feature_names_out(cat_cols).tolist()
        enc_df = pd.DataFrame(enc_arr, columns=enc_names, index=df_feat.index)
        df_feat = pd.concat([df_feat, enc_df], axis=1)
        encoded_cols = enc_names

    cat_to_num_summary = {}
    if "radius_tier" in df_feat.columns and "mean area" in df_feat.columns:
        groups = [g["mean area"].values for _, g in df_feat.groupby("radius_tier")]
        if len(groups) > 1:
            f_stat, p_val = f_oneway(*groups)
            cat_to_num_summary["radius_tier_vs_mean_area"] = {
                "group_means": df_feat.groupby("radius_tier")["mean area"].mean().round(2).to_dict(),
                "anova_f": round(float(f_stat), 4),
                "p_value": float(p_val),
            }

    cat_to_cat_summary = {}
    if "radius_tier" in df_feat.columns and "diagnosis_label" in df_feat.columns:
        ct = pd.crosstab(df_feat["radius_tier"], df_feat["diagnosis_label"])
        chi2, p_val, dof, _ = chi2_contingency(ct)
        cat_to_cat_summary["radius_tier_vs_diagnosis"] = {
            "crosstab": ct.to_dict(),
            "chi2": round(float(chi2), 4),
            "dof": int(dof),
            "p_value": float(p_val),
        }

    feature_importance = {}
    model_cols = [c for c in num_all if c != target_col] + encoded_cols
    if model_cols and target_col in df_feat.columns:
        X = df_feat[model_cols].fillna(0)
        y = df_feat[target_col]
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X, y)
        imp = pd.Series(clf.feature_importances_, index=model_cols).sort_values(ascending=False)
        feature_importance = imp.head(10).round(4).to_dict()

    univariate_path = out_dir / "univariate_mean_radius.png"
    plt.figure(figsize=(6, 4))
    df["mean radius"].hist(bins=20, color="#2563eb", edgecolor="white")
    plt.title("Univariate Distribution: Mean Radius")
    plt.xlabel("Mean Radius")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(univariate_path, dpi=120)
    plt.close()

    bivariate_path = out_dir / "bivariate_radius_vs_diagnosis.png"
    plt.figure(figsize=(6, 4))
    df.boxplot(column="mean radius", by="diagnosis_label")
    plt.title("Bivariate Analysis: Mean Radius by Diagnosis")
    plt.suptitle("")
    plt.xlabel("Diagnosis")
    plt.ylabel("Mean Radius")
    plt.tight_layout()
    plt.savefig(bivariate_path, dpi=120)
    plt.close()

    heatmap_path = out_dir / "correlation_heatmap.png"
    if not corr_matrix.empty:
        plt.figure(figsize=(6, 5))
        plt.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1, vmax=1)
        plt.colorbar(label="Pearson r")
        plt.xticks(range(len(key_num)), key_num, rotation=30, ha="right")
        plt.yticks(range(len(key_num)), key_num)
        plt.title("Correlation Heatmap (Key Numeric Features)")
        plt.tight_layout()
        plt.savefig(heatmap_path, dpi=120)
        plt.close()

    eda_report = {
        "top_abs_target_correlations": top_target_corr,
        "binned_and_encoded_columns": encoded_cols,
        "categorical_to_numeric": cat_to_num_summary,
        "categorical_to_categorical": cat_to_cat_summary,
        "top_feature_importances": feature_importance,
        "charts": {
            "univariate": str(univariate_path),
            "bivariate": str(bivariate_path),
            "correlation_heatmap": str(heatmap_path),
        },
    }
    (out_dir / "eda_report.json").write_text(json.dumps(eda_report, indent=2), encoding="utf-8")
    return eda_report
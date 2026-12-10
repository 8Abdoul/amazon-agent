# phase2_scientist/outlier.py
from __future__ import annotations
import os
import pandas as pd
from eda import load_data, DATA_DIR

def detect_iqr(df: pd.DataFrame, col: str = "price", factor: float = 1.5) -> dict:
    """IQR calcule par categorie : un laptop a 1500$ n'est pas un outlier, une souris a 1500$ oui."""
    g = df.groupby("category")[col]
    q1 = g.transform("quantile", 0.25)
    q3 = g.transform("quantile", 0.75)
    iqr = q3 - q1
    low = q1 - factor * iqr
    high = q3 + factor * iqr

    is_out = (df[col] < low) | (df[col] > high)
    outliers = df[is_out]
    clean = df[~is_out]

    print(f"=== OUTLIERS IQR ({col}, par categorie) ===")
    print(f"Outliers    : {len(outliers)} produits ({len(outliers)/len(df)*100:.1f}%)")
    print(f"Dataset propre : {len(clean)} produits")
    print(f"\nOutliers par categorie :\n{outliers['category'].value_counts().to_string()}")
    print(f"\nTop outliers prix eleves :")
    print(outliers.nlargest(5, col)[["title", "category", col]].to_string(index=False))
    return {"outliers": outliers, "clean": clean, "low": low, "high": high}

def save_clean(clean: pd.DataFrame, out_path: str = os.path.join(DATA_DIR, "amazon_no_outliers.csv")) -> None:
    clean.to_csv(out_path, index=False)
    print(f"\n[OK] Sauvegarde : {out_path} ({len(clean)} lignes)")

if __name__ == "__main__":
    df = load_data()
    result = detect_iqr(df)
    save_clean(result["clean"])

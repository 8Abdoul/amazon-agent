# phase2_scientist/outliers.py
from __future__ import annotations
import pandas as pd
import numpy as np
from eda import load_data

def detect_iqr(df: pd.DataFrame, col: str = "price", factor: float = 1.5) -> dict:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    low = q1 - factor * iqr
    high = q3 + factor * iqr

    outliers = df[(df[col] < low) | (df[col] > high)]
    clean = df[(df[col] >= low) & (df[col] <= high)]

    print(f"=== OUTLIERS IQR ({col}) ===")
    print(f"Q1={q1:.2f} | Q3={q3:.2f} | IQR={iqr:.2f}")
    print(f"Borne basse : {low:.2f} | Borne haute : {high:.2f}")
    print(f"Outliers    : {len(outliers)} produits ({len(outliers)/len(df)*100:.1f}%)")
    print(f"Dataset propre : {len(clean)} produits")
    print(f"\nTop outliers prix eleves :")
    print(outliers.nlargest(5, col)[["title", "category", col]].to_string(index=False))
    return {"outliers": outliers, "clean": clean, "low": low, "high": high}

def save_clean(clean: pd.DataFrame, out_path: str = "../data/amazon_no_outliers.csv") -> None:
    clean.to_csv(out_path, index=False)
    print(f"\n[OK] Sauvegarde : {out_path} ({len(clean)} lignes)")

if __name__ == "__main__":
    df = load_data()
    result = detect_iqr(df)
    save_clean(result["clean"])
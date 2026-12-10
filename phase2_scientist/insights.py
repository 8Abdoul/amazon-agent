# phase2_scientist/insights.py
from __future__ import annotations
import os
import pandas as pd
from eda import load_data, DATA_DIR

def best_value(df: pd.DataFrame, top: int = 5) -> None:
    """Top produits par rapport qualite/prix (note / prix relatif a la mediane de la categorie)."""
    print("=== MEILLEUR RAPPORT QUALITE/PRIX ===")
    df = df.dropna(subset=["rating", "price"])
    df = df[df["price"] > 0].copy()
    median = df.groupby("category")["price"].transform("median")
    df["score"] = (df["rating"] / (df["price"] / median)).round(4)
    top_df = df.nlargest(top, "score")[["title", "category", "price", "rating", "score"]]
    print(top_df.to_string(index=False))

def price_per_category(df: pd.DataFrame) -> None:
    """Prix min, max, moyen par categorie."""
    print("\n=== PRIX PAR CATEGORIE ===")
    stats = df.groupby("category")["price"].agg(["min", "max", "mean"]).round(2)
    stats.columns = ["min", "max", "moyenne"]
    print(stats.sort_values("moyenne", ascending=False).to_string())

def correlation(df: pd.DataFrame) -> None:
    """Correlation prix / note."""
    print("\n=== CORRELATION PRIX / NOTE ===")
    df_clean = df.dropna(subset=["rating", "price"])
    corr = df_clean["price"].corr(df_clean["rating"])
    print(f"Correlation prix/note : {corr:.4f}")
    if abs(corr) < 0.2:
        print("-> Tres faible correlation : le prix n'influence pas la note")
    elif abs(corr) < 0.5:
        print("-> Correlation moderee")
    else:
        print("-> Forte correlation")

def top_by_category(df: pd.DataFrame) -> None:
    """Meilleur produit par categorie selon la note."""
    print("\n=== MEILLEUR PRODUIT PAR CATEGORIE ===")
    df_clean = df.dropna(subset=["rating"])
    idx = df_clean.groupby("category")["rating"].idxmax()
    top = df_clean.loc[idx][["category", "title", "price", "rating"]]
    print(top.to_string(index=False))

if __name__ == "__main__":
    df = load_data(os.path.join(DATA_DIR, "amazon_no_outliers.csv"))
    best_value(df)
    price_per_category(df)
    correlation(df)
    top_by_category(df)
# phase2_scientist/eda.py
from __future__ import annotations
import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

def load_data(path: str = os.path.join(DATA_DIR, "amazon_clean.csv")) -> pd.DataFrame:
    return pd.read_csv(path)

def overview(df: pd.DataFrame) -> None:
    print("=== VUE GLOBALE ===")
    print(f"Dimensions      : {df.shape[0]} lignes x {df.shape[1]} colonnes")
    print(f"Colonnes        : {list(df.columns)}")
    print(f"\nTypes :\n{df.dtypes}")
    print(f"\nValeurs manquantes :\n{df.isna().sum()}")
    print(f"\nApercu :\n{df.head()}")

def price_stats(df: pd.DataFrame) -> None:
    print("\n=== STATISTIQUES PRIX ===")
    print(df["price"].describe())
    print(f"\nPrix moyen par categorie :")
    print(df.groupby("category")["price"].mean().sort_values(ascending=False).round(2))

def top_rated(df: pd.DataFrame, n: int = 10) -> None:
    print(f"\n=== TOP {n} PRODUITS MIEUX NOTES ===")
    top = df.dropna(subset=["rating"]).nlargest(n, "rating")[["title", "category", "price", "rating"]]
    print(top.to_string(index=False))

def category_counts(df: pd.DataFrame) -> None:
    print("\n=== PRODUITS PAR CATEGORIE ===")
    print(df["category"].value_counts())

if __name__ == "__main__":
    df = load_data()
    overview(df)
    price_stats(df)
    top_rated(df)
    category_counts(df)
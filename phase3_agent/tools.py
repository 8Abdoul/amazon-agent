# phase3_agent/tools.py
from __future__ import annotations
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_STATE = {"df": None, "path": None}

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "amazon_no_outliers.csv")
#DATA_PATH = "../data/amazon_no_outliers.csv"

def load_data(path: str = DATA_PATH) -> dict:
    """Charge le dataset Amazon propre."""
    try:
        df = pd.read_csv(path)
        _STATE["df"] = df
        _STATE["path"] = path
        return {"ok": True, "rows": int(df.shape[0]), "cols": int(df.shape[1]), "columns": list(df.columns)}
    except Exception as e:
        return {"ok": False, "error": str(e)}

def dataset_overview() -> dict:
    """Vue globale du dataset."""
    df = _STATE["df"]
    if df is None:
        return {"ok": False, "error": "Dataset non charge. Appelle load_data() d'abord."}
    return {
        "ok": True,
        "shape": list(df.shape),
        "columns": list(df.columns),
        "missing": df.isna().sum().to_dict(),
        "head": df.head(5).to_dict(orient="records")
    }

def price_stats(category: str = None) -> dict:
    """Statistiques de prix globales ou par categorie."""
    df = _STATE["df"]
    if df is None:
        return {"ok": False, "error": "Dataset non charge."}
    if category:
        df = df[df["category"].str.lower() == category.lower()]
        if df.empty:
            return {"ok": False, "error": f"Categorie introuvable: {category}"}
    stats = df["price"].describe().round(2).to_dict()
    return {"ok": True, "category": category or "toutes", "stats": stats}

def top_products(category: str = None, n: int = 5, by: str = "rating") -> dict:
    """Top N produits par note ou par prix."""
    df = _STATE["df"]
    if df is None:
        return {"ok": False, "error": "Dataset non charge."}
    n = int(n)
    by = str(by)
    if category:
        df = df[df["category"].str.lower() == category.lower()]
    df = df.dropna(subset=[by])
    top = df.nlargest(n, by)[["title", "category", "price", "rating"]].round(2)
    return {"ok": True, "top": top.to_dict(orient="records")}

def cheapest_products(category: str = None, n: int = 5) -> dict:
    """Produits les moins chers globalement ou par categorie."""
    n = int(n)
    df = _STATE["df"]
    if df is None:
        return {"ok": False, "error": "Dataset non charge."}
    
    if category:
        df = df[df["category"].str.lower() == category.lower()]
    top = df.nsmallest(n, "price")[["title", "category", "price", "rating"]].round(2)
    return {"ok": True, "cheapest": top.to_dict(orient="records")}

def detect_outliers(category: str = None, factor: float = 1.5) -> dict:
    """Detecte les outliers de prix via IQR."""
    df = _STATE["df"]
    if df is None:
        return {"ok": False, "error": "Dataset non charge."}
    if category:
        df = df[df["category"].str.lower() == category.lower()]
    q1 = df["price"].quantile(0.25)
    q3 = df["price"].quantile(0.75)
    iqr = q3 - q1
    low = q1 - factor * iqr
    high = q3 + factor * iqr
    outliers = df[(df["price"] < low) | (df["price"] > high)]
    return {
        "ok": True,
        "low_fence": round(low, 2),
        "high_fence": round(high, 2),
        "outliers_count": int(len(outliers)),
        "outliers": outliers[["title", "category", "price"]].to_dict(orient="records")
    }

def best_value_products(category: str = None, n: int = 5) -> dict:
    """Produits avec le meilleur rapport qualite/prix (note/prix)."""
    df = _STATE["df"]
    if df is None:
        return {"ok": False, "error": "Dataset non charge."}
    n = int(n)
    if category:
        df = df[df["category"].str.lower() == category.lower()]
    df = df.dropna(subset=["rating", "price"])
    df = df[df["price"] > 0].copy()
    df["score"] = (df["rating"] / df["price"] * 100).round(4)
    top = df.nlargest(n, "score")[["title", "category", "price", "rating", "score"]]
    return {"ok": True, "top": top.to_dict(orient="records")}

def plot_histogram(category: str = None, out_path: str = "../data/plots/agent_hist.png") -> dict:
    """Histogramme des prix."""
    df = _STATE["df"]
    if df is None:
        return {"ok": False, "error": "Dataset non charge."}
    if category:
        df = df[df["category"].str.lower() == category.lower()]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.hist(df["price"].dropna(), bins=30, color="steelblue", edgecolor="white")
    plt.title(f"Distribution des prix{' - ' + category if category else ''}")
    plt.xlabel("Prix ($)")
    plt.ylabel("Frequence")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return {"ok": True, "saved": out_path, "n": int(len(df))}

def category_summary() -> dict:
    """Resume par categorie : nombre de produits, prix moyen, note moyenne."""
    df = _STATE["df"]
    if df is None:
        return {"ok": False, "error": "Dataset non charge."}
    summary = df.groupby("category").agg(
        nb_produits=("title", "count"),
        prix_moyen=("price", "mean"),
        note_moyenne=("rating", "mean")
    ).round(2).reset_index()
    return {"ok": True, "summary": summary.to_dict(orient="records")}
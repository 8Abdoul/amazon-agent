# phase3_agent/tools.py
from __future__ import annotations
import os
import uuid
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_STATE = {"df": None, "path": None}

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "amazon_no_outliers.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "data", "plots")

def load_data(path: str = DATA_PATH) -> dict:
    """Charge le dataset Amazon propre."""
    try:
        df = pd.read_csv(path)
        _STATE["df"] = df
        _STATE["path"] = path
        return {"ok": True, "rows": int(df.shape[0]), "cols": int(df.shape[1]), "columns": list(df.columns)}
    except Exception as e:
        return {"ok": False, "error": str(e)}

def categories() -> list[str]:
    """Categories presentes dans le dataset charge."""
    df = _STATE["df"]
    return [] if df is None else sorted(df["category"].dropna().unique().tolist())

def _filter(category: str | None) -> tuple[pd.DataFrame | None, dict | None]:
    """Renvoie (df filtre, None) ou (None, erreur) si dataset absent ou categorie inconnue."""
    df = _STATE["df"]
    if df is None:
        return None, {"ok": False, "error": "Dataset non charge."}
    # titres Amazon tres longs : tronques pour limiter les tokens envoyes au modele
    df = df.assign(title=df["title"].str.slice(0, 80))
    if category:
        df = df[df["category"].str.lower() == category.lower()]
        if df.empty:
            return None, {"ok": False, "error": f"Categorie introuvable: {category}. Disponibles: {categories()}"}
    return df, None

def dataset_overview() -> dict:
    """Vue globale du dataset."""
    df, err = _filter(None)
    if err:
        return err
    return {
        "ok": True,
        "shape": list(df.shape),
        "columns": list(df.columns),
        "missing": df.isna().sum().to_dict(),
        "head": df.head(5).to_dict(orient="records")
    }

def price_stats(category: str = None) -> dict:
    """Statistiques de prix globales ou par categorie."""
    df, err = _filter(category)
    if err:
        return err
    stats = df["price"].describe().round(2).to_dict()
    return {"ok": True, "category": category or "toutes", "stats": stats}

def top_products(category: str = None, n: int = 5, by: str = "rating") -> dict:
    """Top N produits par note ou par prix."""
    if by not in ("rating", "price"):
        return {"ok": False, "error": "by doit valoir 'rating' ou 'price'."}
    df, err = _filter(category)
    if err:
        return err
    top = df.dropna(subset=[by]).nlargest(int(n), by)[["title", "category", "price", "rating"]].round(2)
    return {"ok": True, "top": top.to_dict(orient="records")}

def cheapest_products(category: str = None, n: int = 5) -> dict:
    """Produits les moins chers globalement ou par categorie."""
    df, err = _filter(category)
    if err:
        return err
    top = df.nsmallest(int(n), "price")[["title", "category", "price", "rating"]].round(2)
    return {"ok": True, "cheapest": top.to_dict(orient="records")}

def detect_outliers(category: str = None, factor: float = 1.5) -> dict:
    """Detecte les outliers de prix via IQR."""
    df, err = _filter(category)
    if err:
        return err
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
        "outliers": outliers[["title", "category", "price"]].head(10).to_dict(orient="records")
    }

def value_score(df: pd.DataFrame) -> pd.Series:
    """Note / (prix relatif a la mediane de sa categorie) : un cable a 5$ ne bat plus un laptop."""
    median = df.groupby("category")["price"].transform("median")
    return (df["rating"] / (df["price"] / median)).round(4)

def best_value_products(category: str = None, n: int = 5) -> dict:
    """Produits avec le meilleur rapport qualite/prix (note / prix relatif a la categorie)."""
    df, err = _filter(category)
    if err:
        return err
    df = df.dropna(subset=["rating", "price"])
    df = df[df["price"] > 0].copy()
    df["score"] = value_score(df)
    top = df.nlargest(int(n), "score")[["title", "category", "price", "rating", "score"]]
    return {"ok": True, "top": top.to_dict(orient="records")}

def plot_histogram(category: str = None) -> dict:
    """Histogramme des prix, sauvegarde sous un nom unique."""
    df, err = _filter(category)
    if err:
        return err
    os.makedirs(PLOTS_DIR, exist_ok=True)
    # shortcut: les PNG s'accumulent dans data/plots, ajouter un nettoyage si l'app est utilisee longtemps
    out_path = os.path.join(PLOTS_DIR, f"agent_hist_{uuid.uuid4().hex[:8]}.png")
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
    df, err = _filter(None)
    if err:
        return err
    summary = df.groupby("category").agg(
        nb_produits=("title", "count"),
        prix_moyen=("price", "mean"),
        note_moyenne=("rating", "mean")
    ).round(2).reset_index()
    return {"ok": True, "summary": summary.to_dict(orient="records")}

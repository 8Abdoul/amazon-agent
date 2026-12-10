# phase2_scientist/visualisation.py
from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from eda import load_data, DATA_DIR

PLOTS_DIR = os.path.join(DATA_DIR, "plots")
sns.set_theme(style="whitegrid")

def plot_price_distribution(df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 5))
    sns.histplot(df["price"], bins=40, kde=True, color="steelblue")
    plt.title("Distribution des prix")
    plt.xlabel("Prix ($)")
    plt.ylabel("Frequence")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "price_distribution.png"), dpi=150)
    plt.close()
    print("[OK] price_distribution.png")

def plot_boxplot_category(df: pd.DataFrame) -> None:
    plt.figure(figsize=(14, 6))
    order = df.groupby("category")["price"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="category", y="price", order=order, hue="category", palette="Set2", legend=False)
    plt.xticks(rotation=45, ha="right")
    plt.title("Distribution des prix par categorie")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "boxplot_category.png"), dpi=150)
    plt.close()
    print("[OK] boxplot_category.png")

def plot_scatter_price_rating(df: pd.DataFrame) -> None:
    df_clean = df.dropna(subset=["rating"])
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df_clean, x="price", y="rating",
                    hue="category", alpha=0.7, s=60)
    plt.title("Prix vs Note par categorie")
    plt.xlabel("Prix ($)")
    plt.ylabel("Note")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "scatter_price_rating.png"), dpi=150)
    plt.close()
    print("[OK] scatter_price_rating.png")

def plot_avg_price_category(df: pd.DataFrame) -> None:
    avg = df.groupby("category")["price"].mean().sort_values(ascending=False)
    plt.figure(figsize=(12, 6))
    sns.barplot(x=avg.index, y=avg.values, hue=avg.index, palette="Blues_d", legend=False)
    plt.xticks(rotation=45, ha="right")
    plt.title("Prix moyen par categorie")
    plt.ylabel("Prix moyen ($)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "avg_price_category.png"), dpi=150)
    plt.close()
    print("[OK] avg_price_category.png")

if __name__ == "__main__":
    os.makedirs(PLOTS_DIR, exist_ok=True)
    df = load_data(os.path.join(DATA_DIR, "amazon_no_outliers.csv"))
    print("=== GENERATION DES GRAPHIQUES ===")
    plot_price_distribution(df)
    plot_boxplot_category(df)
    plot_scatter_price_rating(df)
    plot_avg_price_category(df)
    print("\n[OK] Tous les graphiques sauvegardes dans data/plots/")
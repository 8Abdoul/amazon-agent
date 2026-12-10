# phase1_Engineer/cleaner.py
from __future__ import annotations
import html
import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

def clean(in_path: str = os.path.join(DATA_DIR, "amazon_raw.csv"),
          out_path: str = os.path.join(DATA_DIR, "amazon_clean.csv")) -> pd.DataFrame:

    df = pd.read_csv(in_path)
    print(f"Brut : {df.shape}")

    # 1. Decoder les entites HTML des titres (&quot; &amp; ...)
    df["title"] = df["title"].map(html.unescape, na_action="ignore")

    # 2. Supprimer les doublons : meme titre+categorie, ou meme produit (URL /dp/ASIN)
    #    trouve par plusieurs mots-cles (on garde la 1re categorie)
    df = df.drop_duplicates(subset=["title", "category"])
    df = df[df["url"].isna() | ~df["url"].duplicated()]

    # 3. Nettoyer le prix
    df["price"] = (df["price"]
                   .astype(str)
                   .str.replace(r"[$,]", "", regex=True)
                   .str.strip())
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    # 4. Nettoyer la note
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    # 5. Supprimer les lignes sans prix ni titre
    df = df.dropna(subset=["title", "price"])

    # 6. Reinitialiser l'index
    df = df.reset_index(drop=True)

    df.to_csv(out_path, index=False)
    print(f"Propre : {df.shape}")
    print(f"[OK] Sauvegarde : {out_path}")
    return df

if __name__ == "__main__":
    df = clean()
    print(df.head())

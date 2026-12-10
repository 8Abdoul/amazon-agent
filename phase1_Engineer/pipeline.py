# phase1_Engineer/pipeline.py
from __future__ import annotations
import os
from fetcher import fetch_and_save, KEYWORDS, DATA_DIR
from cleaner import clean

def run():
    print("=== PHASE 1 : DATA ENGINEERING ===\n")

    os.makedirs(DATA_DIR, exist_ok=True)
    raw = os.path.join(DATA_DIR, "amazon_raw.csv")

    print("[1/2] Recuperation des donnees...")
    fetch_and_save(KEYWORDS, pages=2, out_path=raw)

    print("\n[2/2] Nettoyage des donnees...")
    df = clean(in_path=raw, out_path=os.path.join(DATA_DIR, "amazon_clean.csv"))

    print(f"\n=== PIPELINE TERMINE : {df.shape[0]} produits prets ===")

if __name__ == "__main__":
    run()

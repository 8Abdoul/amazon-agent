# 🛒 Amazon Agent — de la donnée brute à l'agent IA conversationnel

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-GPT--OSS%20120B%20(Groq)-F55036)

Un projet de bout en bout en trois phases, qui reprend les rôles d'une équipe data :

1. **Data Engineer** : collecte de produits Amazon réels via API, puis nettoyage.
2. **Data Scientist** : exploration, détection d'outliers, indicateurs et visualisations.
3. **AI Engineer** : un agent conversationnel en français qui répond aux questions sur le catalogue en appelant lui-même des outils d'analyse.

> *« Quel est le meilleur rapport qualité/prix en casques ? »*, *« Montre-moi l'histogramme des prix des laptops »*, *« Quelles catégories sont les plus chères ? »*
> L'agent choisit l'outil, exécute le calcul sur les vraies données et répond, sans halluciner de chiffres.

---

## ✨ Points forts

- **Pipeline reproductible** : API → CSV brut → CSV nettoyé → CSV sans outliers. Chaque étape est un script indépendant.
- **Données réelles** : environ 600 produits répartis sur 15 catégories (laptops, smartphones, casques, moniteurs…).
- **Nettoyage soigné** : conversion des prix (`$1,299.99` → `1299.99`), décodage des entités HTML, doublons détectés par titre et par URL produit.
- **Outliers calculés par catégorie** (méthode IQR) : un laptop à 1 500 $ est normal, une souris à 1 500 $ ne l'est pas.
- **Score qualité/prix pondéré** : `note / (prix / prix médian de la catégorie)`. Un câble à 5 $ ne passe pas devant tous les laptops.
- **Agent à appels d'outils (*function calling*)** :
  - jusqu'à 5 appels d'outils enchaînés par question ;
  - mémoire de conversation bornée ;
  - erreurs gérées (réseau, clé absente, catégorie inconnue) ;
  - le modèle n'a accès qu'aux outils déclarés.
- **Deux interfaces** : un chat web Streamlit avec affichage des graphiques, et un mode terminal.
- **Tests hors ligne** : l'agent est testé avec un faux modèle, sans consommer d'API.
- **Lecture seule** : le projet ne fait que de la recherche et de l'analyse. Aucun achat, aucune commande.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    API[("RapidAPI<br/>Real-Time Amazon Data")] -->|fetcher.py| RAW[data/amazon_raw.csv]

    subgraph P1["Phase 1 · Data Engineering"]
        RAW -->|cleaner.py| CLEAN[data/amazon_clean.csv]
    end

    subgraph P2["Phase 2 · Data Science"]
        CLEAN -->|outlier.py · IQR par catégorie| NO[data/amazon_no_outliers.csv]
        CLEAN --> EDA[eda.py · insights.py]
        NO --> VIZ[visualisation.py → data/plots/*.png]
    end

    subgraph P3["Phase 3 · Agent IA"]
        NO --> TOOLS[tools.py<br/>8 outils pandas]
        AGENT[agent.py<br/>prompt · schéma · boucle d'outils] <--> TOOLS
        AGENT <-->|function calling| LLM[("Groq<br/>GPT-OSS 120B")]
        UI1[streamlit_app.py · web] --> AGENT
        UI2[app.py · terminal] --> AGENT
    end
```

### Fonctionnement de l'agent

```mermaid
sequenceDiagram
    actor U as Utilisateur
    participant A as agent.py
    participant L as GPT-OSS 120B (Groq)
    participant T as tools.py
    U->>A: « meilleur rapport qualité/prix en headphones ? »
    A->>L: historique + schéma des outils
    L-->>A: appel best_value_products(category="headphones")
    A->>T: exécution sur le DataFrame
    T-->>A: {"ok": true, "top": [...]}
    A->>L: résultat de l'outil
    L-->>A: réponse rédigée en français
    A-->>U: réponse (+ graphique si généré)
```

### Outils disponibles pour l'agent

| Outil | Rôle |
|---|---|
| `dataset_overview` | Dimensions, colonnes, valeurs manquantes, aperçu |
| `price_stats` | Statistiques de prix, globales ou par catégorie |
| `top_products` | Top N produits par note ou par prix |
| `cheapest_products` | Les N produits les moins chers |
| `best_value_products` | Meilleur rapport qualité/prix (score pondéré par catégorie) |
| `detect_outliers` | Outliers de prix par IQR |
| `plot_histogram` | Histogramme des prix, affiché dans le chat |
| `category_summary` | Nombre de produits, prix moyen et note moyenne par catégorie |

---

## 🚀 Démarrage rapide

### 1. Installation

```bash
git clone https://github.com/8Abdoul/amazon-agent.git
cd amazon-agent
pip install -r requirements.txt
```

### 2. Clés API

Crée un fichier `.env` à la racine. Il est ignoré par git et ne doit jamais être commité.

```
RAPIDAPI_KEY=ta_cle_rapidapi   # phase 1 uniquement
GROQ_API_KEY=ta_cle_groq       # phase 3
# GROQ_MODEL=openai/gpt-oss-120b  # optionnel
```

### 3. Lancer le pipeline puis l'agent

Toutes les commandes se lancent depuis la racine du projet.

```bash
python phase1_Engineer/pipeline.py          # collecte + nettoyage (appelle l'API)
python phase2_scientist/outlier.py          # retire les outliers
streamlit run phase3_agent/streamlit_app.py # 🎉 ouvre le chat dans le navigateur
```

### Toutes les commandes

| Étape | Commande | Sortie |
|---|---|---|
| Collecte + nettoyage | `python phase1_Engineer/pipeline.py` | `data/amazon_raw.csv`, `data/amazon_clean.csv` |
| Nettoyage seul (sans API) | `python phase1_Engineer/cleaner.py` | `data/amazon_clean.csv` |
| Outliers | `python phase2_scientist/outlier.py` | `data/amazon_no_outliers.csv` |
| Exploration | `python phase2_scientist/eda.py` | console |
| Indicateurs | `python phase2_scientist/insights.py` | console |
| Graphiques | `python phase2_scientist/visualisation.py` | `data/plots/*.png` |
| Agent web | `streamlit run phase3_agent/streamlit_app.py` | http://localhost:8501 |
| Agent terminal | `python phase3_agent/app.py` | |
| Tests | `python phase3_agent/test_agent.py` | |

---

## 📱 Utiliser l'agent depuis un téléphone

**Sur le même réseau Wi-Fi que le PC.** Lance `streamlit run phase3_agent/streamlit_app.py`, puis ouvre sur le téléphone la *Network URL* affichée, par exemple `http://192.168.x.x:8501`.

**Depuis n'importe où, avec Streamlit Community Cloud (gratuit).**

1. Va sur [share.streamlit.io](https://share.streamlit.io) et connecte-toi avec GitHub.
2. Clique sur **Create app**, puis choisis le dépôt `amazon-agent`, la branche `main` et le fichier `phase3_agent/streamlit_app.py`.
3. Dans **Advanced settings**, choisis Python 3.12 et colle les secrets :
   ```toml
   GROQ_API_KEY = "ta_cle_groq"
   APP_PASSWORD = "un_mot_de_passe"
   ```
4. Clique sur **Deploy**. Tu obtiens une URL publique `https://….streamlit.app`, utilisable sur téléphone.

`APP_PASSWORD` affiche un écran de connexion, pour que des inconnus ne consomment pas ta clé Groq. Sans cette variable, l'application est ouverte à tous, ce qui convient en local. Le dataset `data/amazon_no_outliers.csv` est versionné pour que l'application en ligne fonctionne sans relancer la collecte.

---

## 📁 Structure

```
amazon-agent/
├── phase1_Engineer/
│   ├── fetcher.py        # appels RapidAPI, 15 mots-clés × 2 pages
│   ├── cleaner.py        # prix, notes, HTML, doublons
│   └── pipeline.py       # orchestration de la phase 1
├── phase2_scientist/
│   ├── eda.py            # vue globale, stats, top notes
│   ├── outlier.py        # IQR par catégorie
│   ├── insights.py       # qualité/prix, corrélation prix/note
│   └── visualisation.py  # 4 graphiques seaborn
├── phase3_agent/
│   ├── tools.py          # outils d'analyse appelés par le LLM
│   ├── agent.py          # prompt, schéma JSON, boucle d'appels
│   ├── streamlit_app.py  # interface web
│   ├── app.py            # interface terminal
│   └── test_agent.py     # tests hors ligne
├── data/                 # généré (seul amazon_no_outliers.csv est versionné)
└── requirements.txt
```

---

## 🧠 Choix techniques

- **Groq + GPT-OSS 120B** : inférence très rapide et *function calling* natif, adapté à un agent interactif. Le modèle se change avec la variable `GROQ_MODEL`, car Groq retire régulièrement des modèles.
- **Outils déterministes** : les chiffres viennent de pandas, pas du modèle. Le LLM choisit l'outil et rédige la réponse, il ne calcule pas lui-même.
- **Résultats structurés** : chaque outil renvoie un JSON `{"ok": ..., ...}`. Une erreur, comme une catégorie inconnue, est renvoyée au modèle, qui peut alors corriger son appel.
- **Historique borné** aux 10 dernières questions, sans jamais couper un échange d'outils, pour rester dans la fenêtre de contexte.

## 🔭 Pistes d'évolution

- Récupérer le nombre d'avis pour pondérer les notes : 5★ sur 2 avis ne vaut pas 5★ sur 10 000.
- Ajouter la comparaison de deux produits et la recherche par mot-clé dans les titres.
- Planifier une collecte régulière pour suivre l'évolution des prix.
- Déployer sur Streamlit Community Cloud.

---

👤 **Auteur** : [8Abdoul](https://github.com/8Abdoul) — projet réalisé dans le cadre du cursus MISC, 2026.

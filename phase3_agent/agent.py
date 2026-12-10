# phase3_agent/agent.py
# Logique commune a app.py (terminal) et streamlit_app.py (web).
from __future__ import annotations
import json
import os
import re
import tools

# Groq retire regulierement des modeles : surchargeable via GROQ_MODEL (.env ou secrets)
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_TOOL_ROUNDS = 5     # tours d'outils max par question
MAX_USER_TURNS = 6      # questions gardees : le palier gratuit Groq limite ~8000 tokens/minute

def system_prompt() -> str:
    df = tools._STATE["df"]
    n = 0 if df is None else len(df)
    return f"""Tu es un agent IA specialise dans l'analyse de produits Amazon.
Tu discutes en français.
Tu as acces a un dataset de {n} produits Amazon avec les colonnes : title, price, rating, category, url.
Categories disponibles : {", ".join(tools.categories())}.
Pour toute question sur les donnees, appelle l'outil approprie au lieu d'inventer :
- rapport qualite/prix → best_value_products
- moins cher → cheapest_products
- histogramme / graphique / visualisation des prix → plot_histogram
- statistiques de prix → price_stats
- top / mieux notes / plus chers → top_products
- resume par categorie → category_summary
Les prix sont en dollars US ($), jamais en euros.
Tu ne fournis jamais de code ni de chemin de fichier. Reponses courtes, claires et operationnelles.
"""

# parametres optionnels : null accepte, sinon Groq rejette l'appel quand le modele envoie null
_CAT = {"type": ["string", "null"], "description": "Categorie de produit (optionnel)"}
_N = {"type": ["integer", "null"], "description": "Nombre de produits (defaut 5)"}

def _tool(name: str, description: str, properties: dict | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": []}}}

TOOL_SCHEMA = [
    _tool("dataset_overview", "Vue globale du dataset Amazon"),
    _tool("price_stats", "Statistiques de prix globales ou par categorie", {"category": _CAT}),
    _tool("top_products", "Top N produits par note ou par prix (les plus chers avec by=price)",
          {"category": _CAT, "n": _N, "by": {"type": ["string", "null"], "enum": ["rating", "price", None]}}),
    _tool("best_value_products", "Meilleur rapport qualite/prix, value for money, bon plan. "
          "Score = note / prix relatif a la mediane de la categorie.", {"category": _CAT, "n": _N}),
    _tool("cheapest_products", "Produits les moins chers globalement ou par categorie", {"category": _CAT, "n": _N}),
    _tool("detect_outliers", "Detecte les outliers de prix via IQR",
          {"category": _CAT, "factor": {"type": ["number", "null"], "description": "Facteur IQR (defaut 1.5)"}}),
    _tool("plot_histogram", "Histogramme / graphique / visualisation des prix, global ou par categorie",
          {"category": _CAT}),
    _tool("category_summary", "Resume par categorie : nombre produits, prix moyen, note moyenne"),
]
_TOOL_NAMES = {t["function"]["name"] for t in TOOL_SCHEMA}

def call_tool(name: str, args: dict) -> dict:
    if name not in _TOOL_NAMES:  # n'expose que les outils declares, pas tout le module tools
        return {"ok": False, "error": f"Outil inconnu: {name}"}
    try:
        args = {k: v for k, v in args.items() if v != "" and v is not None}
        return getattr(tools, name)(**args)
    except Exception as e:
        return {"ok": False, "error": str(e)}

def trim_history(messages: list[dict]) -> list[dict]:
    """Garde le prompt systeme + les MAX_USER_TURNS dernieres questions (sans couper un echange d'outils).
    Les resultats d'outils des questions precedentes sont resumes : la reponse de l'agent les contient deja."""
    user_idx = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if len(user_idx) > MAX_USER_TURNS:
        messages = messages[:1] + messages[user_idx[-MAX_USER_TURNS]:]
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=0)
    return [{**m, "content": '{"ok": true, "note": "resultat deja exploite"}'}
            if m["role"] == "tool" and i < last_user else m
            for i, m in enumerate(messages)]

def run_agent(client, messages: list[dict]) -> tuple[str, list[str]]:
    """Fait tourner le modele et les outils jusqu'a une reponse texte.
    Modifie `messages` en place. Renvoie (reponse, chemins des images generees)."""
    images = []
    try:
        for _ in range(MAX_TOOL_ROUNDS):
            resp = client.chat.completions.create(
                model=MODEL, messages=trim_history(messages),
                tools=TOOL_SCHEMA, tool_choice="auto", temperature=0)
            msg = resp.choices[0].message
            if not msg.tool_calls:
                # les images reelles sont affichees par l'interface : on retire celles que le modele invente
                answer = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", msg.content or "").strip()
                messages.append({"role": "assistant", "content": answer})
                return answer, images
            messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    result = call_tool(tc.function.name, args)
                except json.JSONDecodeError:
                    result = {"ok": False, "error": "Arguments JSON invalides."}
                if result.get("ok") and "saved" in result:
                    # l'interface affiche l'image ; le modele ne voit pas le chemin local
                    images.append(result.pop("saved"))
                    result["image"] = "affichee automatiquement sous ta reponse"
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(result, ensure_ascii=False, default=str)})
        answer = "Je n'ai pas pu conclure apres plusieurs appels d'outils. Reformule ta question."
    except Exception as e:  # reseau, cle API, rate limit...
        if getattr(e, "status_code", None) in (413, 429):
            answer = ("Limite du forfait gratuit Groq atteinte. Attends une minute, "
                      "ou demarre une nouvelle conversation.")
        else:
            answer = f"Erreur lors de l'appel au modele : {e}"
    messages.append({"role": "assistant", "content": answer})
    return answer, images

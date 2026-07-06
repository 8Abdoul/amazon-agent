# phase3_agent/app.py
from __future__ import annotations
import json
import os
from dotenv import load_dotenv
from groq import Groq
import tools

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Charger le dataset au démarrage
result = tools.load_data()
print(f"Dataset : {result}")

SYSTEM = """Tu es un agent IA specialise dans l'analyse de produits Amazon.
Tu discutes en français.
Tu as acces a un dataset de 538 produits Amazon avec les colonnes : title, price, rating, category, url.
Les categories disponibles sont : laptop, smartphone, headphones, keyboard, monitor,
tablet, camera, mouse, printer, speaker, smartwatch, gaming chair, webcam, microphone, hard drive.
Quand l'utilisateur pose une question sur les donnees, appelle l'outil approprie.
Repenses courtes, claires et operationnelles.
Pour toute question sur le rapport qualite/prix, appelle TOUJOURS best_value_products.
Pour toute question sur les produits les moins chers, appelle TOUJOURS cheapest_products.
"""

TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "dataset_overview",
            "description": "Vue globale du dataset Amazon",
            "parameters": {"type": "object", "properties": {}}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "price_stats",
            "description": "Statistiques de prix globales ou par categorie",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "description": "Categorie de produit (optionnel)"}
                }
            }
        }
    },
    {
    "type": "function",
    "function": {
        "name": "top_products",
        "description": "Top N produits par note ou par prix",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": "string"},
                "n": {"type": "integer"},
                "by": {"type": "string"}
            },
            "required": []
        }
    }
},
{
    "type": "function",
    "function": {
        "name": "best_value_products",
        "description": "TOUJOURS appeler cet outil quand l'utilisateur parle de rapport qualite/prix, meilleur produit qualite prix, value for money, bon plan. Calcule le score note/prix pour trouver les meilleurs produits.",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": "string"},
                "n": {"type": "integer"}
            },
            "required": []
        }
    }
},
    {
        "type": "function",
        "function": {
            "name": "cheapest_products",
            "description": "Produits les moins chers globalement ou par categorie",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "n": {"type": "integer", "default": 5}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "detect_outliers",
            "description": "Detecte les outliers de prix via IQR",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "factor": {"type": "number", "default": 1.5}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "plot_histogram",
            "description": "Trace un histogramme des prix et sauvegarde en PNG",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "out_path": {"type": "string", "default": "../data/plots/agent_hist.png"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "category_summary",
            "description": "Resume par categorie : nombre produits, prix moyen, note moyenne",
            "parameters": {"type": "object", "properties": {}}
        }
    }
]

def call_tool(name: str, args: dict) -> dict:
    fn = getattr(tools, name, None)
    if fn is None:
        return {"ok": False, "error": f"Outil inconnu: {name}"}
    try:
        # Nettoyer les args vides
        args = {k: v for k, v in args.items() if v != "" and v is not None}
        return fn(**args)
    except Exception as e:
        return {"ok": False, "error": str(e)}

def chat():
    messages = [{"role": "system", "content": SYSTEM}]
    print("=== Agent Amazon IA ===")
    print("Dataset charge : 538 produits Amazon")
    print("Tape 'exit' pour quitter.\n")

    while True:
        user = input("Toi> ").strip()
        if user.lower() in {"exit", "quit"}:
            break

        messages.append({"role": "user", "content": user})

        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            tools=TOOL_SCHEMA,
            tool_choice="auto"
        )

        msg = resp.choices[0].message

        if msg.tool_calls:
            messages.append(msg)

            for tc in msg.tool_calls:
                tool_name = tc.function.name
                tool_args = json.loads(tc.function.arguments or "{}")
                result = call_tool(tool_name, tool_args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False)
                })

            resp2 = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages
            )
            final = resp2.choices[0].message.content
            messages.append({"role": "assistant", "content": final})
            print(f"Agent> {final}\n")
        else:
            messages.append({"role": "assistant", "content": msg.content})
            print(f"Agent> {msg.content}\n")

if __name__ == "__main__":
    chat()
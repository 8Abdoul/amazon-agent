# phase3_agent/app.py
from __future__ import annotations
import os
from dotenv import load_dotenv
from groq import Groq
load_dotenv()  # avant agent : MODEL lit GROQ_MODEL a l'import
import tools
from agent import run_agent, system_prompt


def chat():
    result = tools.load_data()
    if not result["ok"]:
        print(f"Impossible de charger le dataset : {result['error']}")
        return
    if not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY manquante dans .env")
        return
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    messages = [{"role": "system", "content": system_prompt()}]
    print("=== Agent Amazon IA ===")
    print(f"Dataset charge : {result['rows']} produits Amazon")
    print("Tape 'exit' pour quitter.\n")

    while True:
        user = input("Toi> ").strip()
        if user.lower() in {"exit", "quit"}:
            break
        if not user:
            continue
        messages.append({"role": "user", "content": user})
        answer, images = run_agent(client, messages)
        print(f"Agent> {answer}")
        for path in images:
            print(f"       (graphique : {path})")
        print()

if __name__ == "__main__":
    chat()

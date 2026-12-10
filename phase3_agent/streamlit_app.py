# phase3_agent/streamlit_app.py
import hmac
import os
import sys
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
load_dotenv()  # avant agent : MODEL lit GROQ_MODEL a l'import
import tools
from agent import MODEL, run_agent, system_prompt

st.set_page_config(page_title="Agent Amazon IA", page_icon="🛒", layout="wide")

# En ligne, APP_PASSWORD empeche des inconnus de consommer la cle Groq
app_password = os.getenv("APP_PASSWORD")
if app_password and not st.session_state.get("auth"):
    st.title("Agent Amazon IA")
    pwd = st.text_input("Mot de passe", type="password")
    if pwd and hmac.compare_digest(pwd, app_password):
        st.session_state.auth = True
        st.rerun()
    if pwd:
        st.error("Mot de passe incorrect")
    st.stop()

# Le dataset vit dans le module tools : charge une fois par processus, en lecture seule
if tools._STATE["df"] is None:
    loaded = tools.load_data()
    if not loaded["ok"]:
        st.error(f"Impossible de charger le dataset : {loaded['error']}")
        st.stop()
n_rows = len(tools._STATE["df"])

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY manquante dans .env")
    st.stop()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
cats = tools.categories()

st.title("Agent Amazon IA")
st.caption(f"Posez vos questions sur {n_rows} produits Amazon")

with st.sidebar:
    st.header("Info dataset")
    st.metric("Produits", n_rows)
    st.metric("Categories", len(cats))
    st.metric("Modele", MODEL)
    if st.button("Nouvelle conversation"):
        st.session_state.pop("messages", None)
        st.session_state.pop("chat_display", None)
    st.markdown("---")
    st.markdown("**Categories disponibles :**")
    st.markdown("\n".join(f"- {c}" for c in cats))

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": system_prompt()}]
if "chat_display" not in st.session_state:
    st.session_state.chat_display = []

for msg in st.session_state.chat_display:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for img in msg.get("images", []):
            if os.path.exists(img):
                st.image(img)

if prompt := st.chat_input("Posez votre question..."):
    st.session_state.chat_display.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyse en cours..."):
            response, images = run_agent(client, st.session_state.messages)
        st.markdown(response)
        for img in images:
            st.image(img)
    st.session_state.chat_display.append({"role": "assistant", "content": response, "images": images})

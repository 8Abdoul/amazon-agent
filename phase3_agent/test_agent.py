# phase3_agent/test_agent.py
# Tests hors ligne (aucun appel API) : python phase3_agent/test_agent.py  ou  pytest phase3_agent
from __future__ import annotations
import os
import sys
from types import SimpleNamespace as NS
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tools
import agent

def _fake_data():
    tools._STATE["df"] = pd.DataFrame({
        "title":    ["cable", "souris", "laptop A", "laptop B"],
        "price":    [5.0, 20.0, 500.0, 1000.0],
        "rating":   [4.0, 4.5, 4.8, 4.0],
        "category": ["mouse", "mouse", "laptop", "laptop"],
        "url":      ["u1", "u2", "u3", "u4"],
    })

def test_unknown_category_is_an_error():
    _fake_data()
    for fn in (tools.top_products, tools.cheapest_products, tools.best_value_products, tools.price_stats):
        assert fn(category="frigo")["ok"] is False

def test_top_products_validates_by():
    _fake_data()
    assert tools.top_products(by="foo")["ok"] is False
    assert tools.top_products(by="price", n=1)["top"][0]["title"] == "laptop B"

def test_best_value_is_relative_to_category():
    _fake_data()
    titles = [p["title"] for p in tools.best_value_products(n=4)["top"]]
    # avec note/prix brut, "laptop A" serait dernier derriere les deux produits a 5$ et 20$
    assert titles.index("laptop A") < titles.index("souris")

def test_call_tool_only_exposes_declared_tools():
    assert agent.call_tool("load_data", {"path": "x"})["ok"] is False
    assert agent.call_tool("_filter", {})["ok"] is False

def test_trim_history_keeps_system_and_recent_turns():
    msgs = [{"role": "system", "content": "s"}]
    for i in range(15):
        msgs += [{"role": "user", "content": str(i)}, {"role": "assistant", "content": "r"}]
    trimmed = agent.trim_history(msgs)
    assert trimmed[0]["role"] == "system"
    assert trimmed[1] == {"role": "user", "content": str(15 - agent.MAX_USER_TURNS)}
    assert sum(m["role"] == "user" for m in trimmed) == agent.MAX_USER_TURNS

def test_trim_history_summarizes_old_tool_results():
    msgs = [{"role": "system", "content": "s"},
            {"role": "user", "content": "q1"}, {"role": "tool", "tool_call_id": "a", "content": "GROS1"},
            {"role": "assistant", "content": "r1"},
            {"role": "user", "content": "q2"}, {"role": "tool", "tool_call_id": "b", "content": "GROS2"}]
    trimmed = agent.trim_history(msgs)
    assert "GROS1" not in trimmed[2]["content"] and trimmed[2]["tool_call_id"] == "a"
    assert trimmed[5]["content"] == "GROS2"   # resultat de la question en cours intact
    assert msgs[2]["content"] == "GROS1"      # l'historique d'origine n'est pas modifie

def test_titles_are_truncated():
    _fake_data()
    tools._STATE["df"].loc[0, "title"] = "x" * 300
    assert len(tools.cheapest_products(n=1)["cheapest"][0]["title"]) == 80

def test_run_agent_tool_then_answer():
    _fake_data()
    tc = NS(id="c1", function=NS(name="cheapest_products", arguments='{"category": "mouse", "n": 1}'))
    replies = iter([NS(tool_calls=[tc], content=None), NS(tool_calls=None, content="La moins chere: cable")])
    client = NS(chat=NS(completions=NS(create=lambda **kw: NS(choices=[NS(message=next(replies))]))))
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "moins cher ?"}]
    answer, images = agent.run_agent(client, messages)
    assert answer == "La moins chere: cable" and images == []
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert '"cable"' in messages[3]["content"]

def test_plot_path_goes_to_ui_not_to_model():
    _fake_data()
    tc = NS(id="c1", function=NS(name="plot_histogram", arguments='{"category": "laptop"}'))
    replies = iter([NS(tool_calls=[tc], content=None), NS(tool_calls=None, content="Voici ![h](attachment://x.png)")])
    client = NS(chat=NS(completions=NS(create=lambda **kw: NS(choices=[NS(message=next(replies))]))))
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "histogramme"}]
    answer, images = agent.run_agent(client, messages)
    try:
        assert answer == "Voici"
        assert len(images) == 1 and os.path.exists(images[0])
        assert "agent_hist_" not in messages[3]["content"]
    finally:
        for img in images:
            os.remove(img)

def test_run_agent_api_error_is_caught():
    def boom(**kw):
        raise ConnectionError("reseau")
    client = NS(chat=NS(completions=NS(create=boom)))
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    answer, _ = agent.run_agent(client, messages)
    assert "reseau" in answer and messages[-1]["role"] == "assistant"

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"[OK] {name}")

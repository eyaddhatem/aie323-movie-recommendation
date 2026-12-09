"""Tests for the Gemini assistant bot. Gemini is replaced by a fake transport, so no API key or network is needed."""
import os, sys, json, glob
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
from engine import Engine; from assistant import Assistant
from gemini_bot import GeminiBot, extract_numbers, ungrounded_numbers


@pytest.fixture(scope="module")
def assistant():
    return Assistant(Engine())


def fake(reply_text, calls=None):
    def transport(url, headers, payload, timeout):
        if calls is not None: calls.append((url, headers, payload))
        return {"candidates": [{"content": {"parts": [{"text": reply_text}]}}]}
    return transport


def failing(url, headers, payload, timeout):
    raise RuntimeError("Gemini API error 400: API key not valid")


def test_number_extraction_and_grounding_check():
    assert extract_numbers("100,836 ratings, NDCG 0.195, 98.30% empty, top 10") == [(100836, 0), (0.195, 3), (98.3, 2), (10, 0)]
    ctx = "UserCF NDCG@10 0.1952; 100,836 ratings; 610 users"
    assert ungrounded_numbers("UserCF reaches 0.195 (about 0.20) on 610 users and 100,836 ratings", ctx) == []
    assert ungrounded_numbers("UserCF reaches 0.31", ctx) == [0.31]
    assert ungrounded_numbers("the top 5 movies", ctx) == []   # small counts are allowed


def test_facts_sheet_comes_from_project_results(assistant):
    facts = GeminiBot(assistant, api_key="x").facts()
    best = max((json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "results", "test_*.json"))), key=lambda d: d["NDCG"])
    assert f"{best['NDCG']:.3f}" in facts and "100,836" in facts and "cluster" in facts.lower()
    assert "no matching intent" not in facts


def test_no_key_falls_back_to_verified_answer(assistant):
    bot = GeminiBot(assistant, api_key="")
    out = bot.reply("Which model has the best NDCG@10?")
    assert not bot.enabled and out["source"] == "assistant"
    assert out["text"] == assistant.answer("Which model has the best NDCG@10?")[0]


def test_grounded_gemini_reply_is_used_and_request_is_well_formed(assistant):
    calls = []
    verified = assistant.answer("Which model has the best NDCG@10?")[0]
    best = assistant.res.NDCG.idxmax()
    reply = f"The best ranker is {best}, with NDCG@10 of {assistant.res.NDCG.max():.3f} on the test set."
    bot = GeminiBot(assistant, api_key="KEY", model="gemini-test", transport=fake(reply, calls))
    out = bot.reply("Which model has the best NDCG@10?", history=[{"question": "hi", "text": "hello"}], my_ratings={1: 5.0})
    assert out["source"] == "gemini" and "gemini-test" in out["note"]
    url, headers, payload = calls[0]
    assert url.endswith("/models/gemini-test:generateContent") and headers["x-goog-api-key"] == "KEY"
    assert "KEY" not in json.dumps(payload)                                  # key only in the header
    assert payload["contents"][0]["parts"][0]["text"] == "hi"                # history is sent
    last = payload["contents"][-1]["parts"][0]["text"]
    assert verified in last and "Toy Story (1995): 5.0" in last             # verified answer and user's ratings are given
    assert "ONLY" in payload["system_instruction"]["parts"][0]["text"]


def test_invented_numbers_are_rejected(assistant):
    bot = GeminiBot(assistant, api_key="KEY", transport=fake("UserCF has an NDCG@10 of 0.4271 and RMSE 0.512."))
    out = bot.reply("Which model has the best NDCG@10?")
    assert out["source"] == "assistant" and "0.4271" in out["note"]
    assert out["text"] == assistant.answer("Which model has the best NDCG@10?")[0]


def test_api_error_falls_back(assistant):
    out = GeminiBot(assistant, api_key="BAD", transport=failing).reply("How many users are there?")
    assert out["source"] == "assistant" and "not reachable" in out["note"] and "610" in out["text"]


def test_off_topic_question_is_not_answered_from_outside_knowledge(assistant):
    # Gemini says it cannot answer: no numbers, so it passes the check and is shown as is
    bot = GeminiBot(assistant, api_key="KEY", transport=fake("The project results do not cover the weather. Try asking about the models."))
    out = bot.reply("What is the weather tomorrow?")
    assert out["source"] == "gemini" and "do not cover" in out["text"]
    # and if Gemini tried to answer with made-up figures, it is blocked
    out2 = GeminiBot(assistant, api_key="KEY", transport=fake("Tomorrow will be 27 degrees.")).reply("What is the weather tomorrow?")
    assert out2["source"] == "assistant"


def test_browser_transport_used_in_pyodide(assistant, monkeypatch):
    """In the static Space (Pyodide), the bot calls Gemini with the browser's XMLHttpRequest."""
    import types, gemini_bot
    sent = {}
    class XHR:
        status = 200; responseText = json.dumps({"candidates": [{"content": {"parts": [{"text": "The project results do not cover that."}]}}]})
        def open(self, method, url, is_async): sent.update(method=method, url=url, is_async=is_async)
        def setRequestHeader(self, k, v): sent.setdefault("headers", {})[k] = v
        def send(self, body): sent["body"] = json.loads(body)
    fake_js = types.SimpleNamespace(XMLHttpRequest=types.SimpleNamespace(new=XHR))
    monkeypatch.setitem(sys.modules, "js", fake_js); monkeypatch.setattr(sys, "platform", "emscripten")
    out = GeminiBot(assistant, api_key="KEY").reply("What is the weather tomorrow?")
    assert out["source"] == "gemini" and sent["method"] == "POST" and sent["is_async"] is False
    assert sent["headers"]["x-goog-api-key"] == "KEY" and "contents" in sent["body"]
    XHR.status, XHR.responseText = 400, json.dumps({"error": {"message": "API key not valid."}})
    out = GeminiBot(assistant, api_key="BAD").reply("How many users are there?")
    assert out["source"] == "assistant" and "API key not valid" in out["note"]


def test_greetings_get_a_friendly_help_reply(assistant):
    from gemini_bot import small_talk_reply
    calls = []
    bot = GeminiBot(assistant, api_key="KEY", transport=fake("should not be called", calls))
    for q in ["hi", "Hello!", "what can you do?", "thanks"]:
        out = bot.reply(q)
        assert out["text"].startswith("Hi!") and "NDCG@10" in out["text"]
    assert "أهلاً" in GeminiBot(assistant).reply("مرحبا")["text"]
    assert calls == []                                          # greetings never call Gemini
    assert small_talk_reply("hi, which model is best?") is None   # real questions still go to the assistant

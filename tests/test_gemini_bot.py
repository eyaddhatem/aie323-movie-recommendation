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
    raise ConnectionError("connection reset by peer")   # network failure, not an HTTP answer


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
    assert out["source"] == "assistant" and "rejected the API key" in out["note"]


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


def test_arabic_questions_reach_the_verified_assistant(assistant):
    from gemini_bot import to_english_intent
    assert to_english_intent("قولي احسن فيلم") == "What is the best rated movie with at least 100 ratings?"
    assert to_english_intent("احسن نوع افلام") == "Which genre has the highest average rating?"
    assert to_english_intent("انهي موديل احسن؟") == "Which model has the best NDCG@10?"
    assert to_english_intent("which model is best?") is None
    out = GeminiBot(assistant).reply("قولي احسن فيلم")            # no Gemini: verified answer, not "no match"
    assert out["source"] == "assistant" and "Shawshank" in out["text"]


def _status_transport(statuses, ok_text="The project results do not cover that.", calls=None):
    """Fake Gemini that fails with the given HTTP statuses in order, then answers."""
    from gemini_bot import GeminiHTTPError
    seq = list(statuses)
    def transport(url, headers, payload, timeout):
        if calls is not None: calls.append(url.split("/models/")[1].split(":")[0])
        if seq:
            st = seq.pop(0); st, msg, reason = st if isinstance(st, tuple) else (st, "test error", "")
            raise GeminiHTTPError(st, msg, reason)
        return {"candidates": [{"content": {"parts": [{"text": ok_text}]}}]}
    return transport


def test_busy_gemini_is_retried_then_falls_back_to_other_models(assistant):
    from gemini_bot import FALLBACK_MODELS
    calls = []
    out = GeminiBot(assistant, api_key="K", model="m1", transport=_status_transport([503], calls=calls), retry_wait=0).reply("What is the weather?")
    assert out["source"] == "gemini" and calls == ["m1", "m1"]                 # one retry on the same model
    calls = []
    out = GeminiBot(assistant, api_key="K", model="m1", transport=_status_transport([503, 503], calls=calls), retry_wait=0).reply("What is the weather?")
    assert out["source"] == "gemini" and calls[:2] == ["m1", "m1"] and calls[2] == FALLBACK_MODELS[0] and FALLBACK_MODELS[0] in out["note"]
    calls = []
    out = GeminiBot(assistant, api_key="K", model="gone", transport=_status_transport([404], calls=calls), retry_wait=0).reply("What is the weather?")
    assert out["source"] == "gemini" and calls == ["gone", FALLBACK_MODELS[0]]   # unknown model name: next model
    out = GeminiBot(assistant, api_key="K", transport=_status_transport([503] * 10), retry_wait=0).reply("How many users are there?")
    assert out["source"] == "assistant" and "busy" in out["note"] and "610" in out["text"]
    calls = []
    bad_key = (400, "API key not valid. Please pass a valid API key.", "API_KEY_INVALID")
    out = GeminiBot(assistant, api_key="BAD", transport=_status_transport([bad_key] * 10, calls=calls), retry_wait=0).reply("How many users are there?")
    assert out["source"] == "assistant" and len(calls) == 1 and "rejected the API key" in out["note"]   # bad key: no retries
    assert "not valid" in out["note"] and "aistudio.google.com/apikey" in out["note"]                  # says why and what to do
    calls = []
    out = GeminiBot(assistant, api_key="K", model="m1", transport=_status_transport([(400, "model not supported", "")], calls=calls), retry_wait=0).reply("What is the weather?")
    assert out["source"] == "gemini" and calls == ["m1", FALLBACK_MODELS[0]]   # a 400 that is not about the key: next model


def test_key_problems_are_explained(assistant):
    from gemini_bot import GeminiHTTPError, _parse_error, key_problem
    body = json.dumps({"error": {"code": 403, "message": "Requests from referer <empty> are blocked.", "status": "PERMISSION_DENIED",
                                 "details": [{"reason": "API_KEY_HTTP_REFERRER_BLOCKED"}]}})
    ex = _parse_error(403, body)
    assert ex.reason == "API_KEY_HTTP_REFERRER_BLOCKED" and "website" in key_problem(ex)
    assert "Generative Language API" in key_problem(GeminiHTTPError(403, "Generative Language API has not been used in project 1", "SERVICE_DISABLED"))
    assert key_problem(GeminiHTTPError(400, "Invalid JSON payload", "")) is None
    out = GeminiBot(assistant, api_key="K", transport=_status_transport([(403, "blocked", "API_KEY_HTTP_REFERRER_BLOCKED")] * 5), retry_wait=0).reply("How many users are there?")
    assert out["key_rejected"] is True and "referrer" in out["note"]


def test_rejected_key_is_flagged_so_the_app_stops_calling_gemini(assistant):
    out = GeminiBot(assistant, api_key="REVOKED", transport=_status_transport([401] * 5), retry_wait=0).reply("How many users are there?")
    assert out["source"] == "assistant" and out["key_rejected"] is True and "610" in out["text"]
    out = GeminiBot(assistant, api_key="K", transport=_status_transport([503] * 10), retry_wait=0).reply("How many users are there?")
    assert out["key_rejected"] is False                         # busy is not a key problem

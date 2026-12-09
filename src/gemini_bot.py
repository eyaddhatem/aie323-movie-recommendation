"""Gemini-powered chat bot on top of the grounded Assistant.

How it stays grounded (bonus rule: "accurate, evidence-based answers; do not invent results"):
1. Every question first goes through the existing rule-based Assistant, which computes the answer from the data / results files.
2. Gemini receives only a facts sheet (built by the same Assistant handlers), that computed answer, the user's own ratings,
   and the recent conversation, and is told to use nothing else.
3. Every number in Gemini's reply is checked against the numbers it was given. If any number is not found there, the bot
   discards Gemini's reply and shows the verified Assistant answer instead (and says why).
4. With no API key, or if the call fails, the bot answers with the verified Assistant answer, so the app always works.
"""
import os
import re

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Questions whose verified answers form the facts sheet Gemini may use.
FACT_QUESTIONS = [
    "How many users, movies and ratings are there and how sparse is the data?",
    "What is the average rating and the rating distribution?",
    "Which model has the best NDCG@10?",
    "Which model has the best RMSE?",
    "Compare all models",
    "Describe the user clusters",
    "Which genre has the highest average rating?",
    "Which genre has the lowest average rating?",
    "Which genre is the most rated?",
    "What are the most popular movies?",
    "What is the best rated movie with at least 100 ratings?",
    "How many movies have fewer than 5 ratings?",
    "How do ratings change over the years?",
]

SYSTEM_PROMPT = """You are the assistant bot of a university data-mining project: movie recommendation and audience mining on the
MovieLens ml-latest-small dataset. You answer questions about the dataset, the recommendation models, the evaluation results,
the user clusters and the user's own recommendations.

Strict rules:
- Use ONLY the facts in the PROJECT FACTS, the VERIFIED ANSWER and the USER RATINGS sections. Never use outside knowledge about
  movies, actors, box office, or other datasets.
- Never invent, estimate or recompute numbers. Copy numbers exactly as written in the facts (you may round them to fewer decimals).
- If the facts do not contain the answer, say clearly that the project results do not cover it, and suggest a question they do cover.
- Prefer the VERIFIED ANSWER when it answers the question; explain it in clear, friendly language for a student.
- Model results are associations measured offline; do not claim causes.
- Reply in the same language as the user's question (English or Arabic), always using Western digits (0-9). Keep answers short:
  at most 6 sentences or a short list."""

_SMALL_TALK = re.compile(
    r"^\s*(hi+|hello|hey|hiya|yo|good (morning|afternoon|evening)|salam|assalamu? ?alaikum|thanks?( you)?|thank u|ty|ok(ay)?|"
    r"who are you|what are you|what can you do|help|how (do|can) i use (this|you)|"
    r"مرحبا|اهلا|أهلا|السلام عليكم|سلام|هاي|شكرا|شكراً|من انت|من أنت|ماذا تستطيع|مساعدة)[\s!.?؟,]*$", re.I)

HELP_EN = ("Hi! I'm the project's assistant bot. I answer from this project's MovieLens data and results only. You can ask, for example: "
           "\"How many users, movies and ratings are there?\", \"Which model has the best NDCG@10?\", \"Describe the user clusters\", "
           "\"Which movies are most similar to Toy Story?\" or, after rating 3 movies, \"Recommend movies for me\".")
HELP_AR = ("أهلاً! أنا مساعد المشروع. أجيب فقط من بيانات MovieLens ونتائج هذا المشروع. جرّب مثلاً: "
           "\"How many users, movies and ratings are there?\" أو \"Which model has the best NDCG@10?\" أو \"Describe the user clusters\".")


def small_talk_reply(question):
    """Friendly reply for greetings / 'what can you do', or None. Contains no numbers, so it never needs checking."""
    if not _SMALL_TALK.match(question or ""):
        return None
    return HELP_AR if re.search(r"[؀-ۿ]", question) else HELP_EN


_NUM = re.compile(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?")


def extract_numbers(text):
    """Numbers written in a text, as (value, decimals). Handles thousands separators and decimals."""
    out = []
    for m in _NUM.finditer(text or ""):
        s = m.group(0).replace(",", "")
        dec = len(s.split(".")[1]) if "." in s else 0
        try:
            out.append((float(s), dec))
        except ValueError:
            pass
    return out


def ungrounded_numbers(reply, context, always_ok=range(0, 11)):
    """Numbers in `reply` that cannot be traced to `context`.

    A reply number with d decimals is accepted if some context number rounds to it at d decimals
    (so 0.1952 in the results may be written 0.195 or 0.20), or if it is a small count 0-10 ("top 5", "3 ratings")."""
    ctx = [v for v, _ in extract_numbers(context)]
    bad = []
    for v, d in extract_numbers(reply):
        if d == 0 and v in always_ok:
            continue
        if any(abs(round(c, d) - v) < 1e-9 for c in ctx):
            continue
        bad.append(v)
    return bad


def _requests_transport(url, headers, payload, timeout):
    import requests
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if r.status_code != 200:
        try:
            msg = r.json().get("error", {}).get("message", "")
        except Exception:
            msg = r.text[:200]
        raise RuntimeError(f"Gemini API error {r.status_code}: {msg}")
    return r.json()


def _browser_transport(url, headers, payload, timeout):
    """Used when the app runs in the browser (stlite / Pyodide, as on the static Hugging Face Space).
    Python there runs in a web worker, where a synchronous XMLHttpRequest is allowed."""
    import json
    import js  # provided by Pyodide
    xhr = js.XMLHttpRequest.new()
    xhr.open("POST", url, False)
    for k, v in headers.items():
        xhr.setRequestHeader(k, v)
    xhr.send(json.dumps(payload))
    if xhr.status != 200:
        try:
            msg = json.loads(xhr.responseText).get("error", {}).get("message", "")
        except Exception:
            msg = str(xhr.responseText)[:200]
        raise RuntimeError(f"Gemini API error {xhr.status}: {msg}")
    return json.loads(xhr.responseText)


def default_transport():
    import sys
    return _browser_transport if sys.platform == "emscripten" else _requests_transport


class GeminiBot:
    def __init__(self, assistant, api_key=None, model=None, transport=None, timeout=30):
        self.a = assistant
        self.api_key = (api_key or "").strip() or None
        self.model = (model or DEFAULT_MODEL).strip()
        self.transport = transport or default_transport()
        self.timeout = timeout
        self._facts = None

    @property
    def enabled(self):
        return self.api_key is not None

    def facts(self):
        """Facts sheet: verified answers from the rule-based Assistant (computed from data/ and results/)."""
        if self._facts is None:
            lines = []
            for q in FACT_QUESTIONS:
                txt, ev = self.a.answer(q)
                if ev and ev != "no matching intent":
                    lines.append(f"- {txt} [source: {ev}]")
            self._facts = "\n".join(lines)
        return self._facts

    def _ratings_block(self, my_ratings):
        if not my_ratings:
            return "The user has not rated any movies yet."
        titles = getattr(self.a.e, "title", {})
        return "; ".join(f"{titles.get(i, i)}: {r}" for i, r in my_ratings.items())

    def build_request(self, question, verified, evidence, history, my_ratings):
        context = (f"PROJECT FACTS (computed from the data and saved results):\n{self.facts()}\n\n"
                   f"VERIFIED ANSWER to this question (from the project's own code; source: {evidence}):\n{verified}\n\n"
                   f"USER RATINGS: {self._ratings_block(my_ratings)}")
        contents = []
        for h in (history or [])[-6:]:
            contents.append({"role": "user", "parts": [{"text": h["question"]}]})
            contents.append({"role": "model", "parts": [{"text": h["text"]}]})
        contents.append({"role": "user", "parts": [{"text": f"{context}\n\nQUESTION: {question}"}]})
        payload = {"system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]}, "contents": contents}
        return payload, context

    def reply(self, question, history=None, my_ratings=None):
        """Returns dict(text, evidence, source, note). source is 'gemini' or 'assistant'."""
        my_ratings = my_ratings or {}
        verified, evidence = self.a.answer(question, my_ratings)
        base = {"question": question, "text": verified, "evidence": evidence or "no evidence", "source": "assistant", "note": ""}
        if not question.strip():
            return base
        greeting = small_talk_reply(question)
        if greeting:
            return {**base, "text": greeting, "evidence": "built-in help text", "note": ""}
        if not self.enabled:
            base["note"] = "Gemini is off (no API key), showing the verified answer."
            return base
        payload, context = self.build_request(question, verified, evidence, history, my_ratings)
        try:
            data = self.transport(API_URL.format(model=self.model),
                                  {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}, payload, self.timeout)
            text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]).strip()
            if not text:
                raise RuntimeError("Gemini returned an empty answer")
        except Exception as ex:
            base["note"] = f"Gemini was not reachable ({str(ex)[:160]}), showing the verified answer."
            return base
        bad = ungrounded_numbers(text, context + "\n" + question)
        if bad:
            base["note"] = ("Gemini's reply contained numbers that are not in the project results ("
                            + ", ".join(f"{b:g}" for b in bad[:5]) + "), so the verified answer is shown instead.")
            return base
        return {"question": question, "text": text, "evidence": evidence or "project facts sheet", "source": "gemini",
                "note": f"Written by Gemini ({self.model}); every number was checked against the project results."}

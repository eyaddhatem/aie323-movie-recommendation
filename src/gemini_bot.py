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
# Tried in order when the chosen model is busy (503/429) or unavailable (404). Google renames models often.
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"]

# Arabic questions are mapped to the English question the verified assistant understands (first match wins).
# Gemini still replies in Arabic; without Gemini the verified answer is shown.
ARABIC_INTENTS = [
    (r"(رشح|رشّح|اقترح|انصحني|اختار).{0,12}(لي|ليا|ليّ)|(أفلام|افلام) (لي|ليا)|اتفرج على ايه|أشوف ايه|اشوف ايه", "Recommend movies for me"),
    (r"(شبه|يشبه|مشابه|زي) ", "Which movies are most similar to {rest}"),
    (r"(مجموع|عنقود|عناقيد|كلاستر|شرائح|جمهور|فئات المستخدمين)", "Describe the user clusters"),
    (r"(أحسن|احسن|أفضل|افضل|أعلى|اعلى).{0,10}(نوع|تصنيف|جنرا|genre)", "Which genre has the highest average rating?"),
    (r"(أسوأ|اسوأ|اوحش|أوحش|أقل تقييم|اقل تقييم).{0,10}(فيلم|افلام|أفلام)", "What is the worst rated movie with at least 100 ratings?"),
    (r"(أحسن|احسن|أفضل|افضل|أعلى تقييم|اعلى تقييم).{0,10}(فيلم|افلام|أفلام)", "What is the best rated movie with at least 100 ratings?"),
    (r"(أشهر|اشهر|أكثر|اكثر).{0,12}(فيلم|افلام|أفلام|مشاهدة|تقييم)", "What are the most popular movies?"),
    (r"(أحسن|احسن|أفضل|افضل|انهي|أنهي|اي|أي).{0,10}(موديل|نموذج|خوارزمية|طريقة)", "Which model has the best NDCG@10?"),
    (r"(نوع|تصنيف|أنواع|انواع)", "Which genre is the most rated?"),
    (r"(كم|عدد).{0,15}(مستخدم|فيلم|أفلام|افلام|تقييم)|حجم البيانات|البيانات", "How many users, movies and ratings are there and how sparse is the data?"),
    (r"(متوسط|توزيع).{0,10}(التقييم|التقييمات)", "What is the average rating and the rating distribution?"),
]


def to_english_intent(question):
    """English question for the verified assistant if `question` is Arabic and matches a known intent, else None."""
    q = question or ""
    if not re.search(r"[\u0600-\u06FF]", q):
        return None
    for pat, en in ARABIC_INTENTS:
        m = re.search(pat, q)
        if m:
            if "{rest}" in en:
                rest = re.sub(r"[\u0600-\u06FF؟?]+", " ", q[m.end():]).strip()   # keep the Latin movie title, if any
                if not rest:
                    continue
                en = en.replace("{rest}", rest)
            return en
    return None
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


class GeminiHTTPError(RuntimeError):
    """HTTP error from the Gemini API, with its status code and Google's reason code (e.g. API_KEY_INVALID)."""
    def __init__(self, status, message, reason=""):
        super().__init__(f"Gemini API error {status}: {message}")
        self.status = int(status)
        self.message = message or ""
        self.reason = reason or ""


def _parse_error(status, body):
    """GeminiHTTPError from an error response body: keeps Google's message and its reason code."""
    import json
    try:
        err = json.loads(body).get("error", {})
        msg = err.get("message", "") or err.get("status", "")
        reason = next((d.get("reason", "") for d in err.get("details", []) if d.get("reason")), "")
    except Exception:
        msg, reason = str(body)[:200], ""
    return GeminiHTTPError(status, msg, reason)


# Google reason codes / messages that mean the key itself cannot be used, with what the site owner should do.
KEY_PROBLEMS = [
    (r"API_KEY_INVALID|API key not valid", "the key is not valid (mistyped, deleted or revoked). Create a new key at "
     "aistudio.google.com/apikey and put it in gemini_key.txt"),
    (r"API_KEY_HTTP_REFERRER_BLOCKED|referer|referrer", "the key has a website (HTTP referrer) restriction that blocks this site. "
     "In Google Cloud Console > Credentials, remove the restriction or add this site's address"),
    (r"API_KEY_SERVICE_BLOCKED|API_KEY_.*BLOCKED", "the key is restricted to other APIs. In Google Cloud Console > Credentials, "
     "allow the Generative Language API for this key"),
    (r"SERVICE_DISABLED|has not been used in project|is disabled", "the Generative Language API is not enabled in the key's "
     "Google Cloud project. Enable it, or create the key in aistudio.google.com/apikey"),
    (r"API_KEY_EXPIRED|expired", "the key has expired. Create a new key at aistudio.google.com/apikey"),
    (r"location is not supported|FAILED_PRECONDITION", "Gemini's free tier is not available in this region for this key"),
]


def key_problem(ex):
    """What is wrong with the key, if the error is about the key; None for other errors (bad request, model, network)."""
    st = getattr(ex, "status", None)
    text = f"{getattr(ex, 'reason', '')} {getattr(ex, 'message', '')} {ex}"
    for pat, why in KEY_PROBLEMS:
        if re.search(pat, text, re.I):
            return why
    if st in (401, 403):
        return "Google refused the key (" + (getattr(ex, "message", "") or f"HTTP {st}")[:150] + ")"
    return None


RETRYABLE = {429, 500, 502, 503, 504}   # busy / rate-limited / temporary server errors


def _requests_transport(url, headers, payload, timeout):
    import requests
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if r.status_code != 200:
        raise _parse_error(r.status_code, r.text)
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
        if xhr.status == 0:   # the browser blocked the request (network, CORS or an ad blocker): no HTTP answer at all
            raise RuntimeError("the browser could not reach generativelanguage.googleapis.com")
        raise _parse_error(xhr.status, str(xhr.responseText))
    return json.loads(xhr.responseText)


def default_transport():
    import sys
    return _browser_transport if sys.platform == "emscripten" else _requests_transport


class GeminiBot:
    def __init__(self, assistant, api_key=None, model=None, transport=None, timeout=30, retry_wait=1.5):
        self.a = assistant
        self.api_key = (api_key or "").strip() or None
        self.model = (model or DEFAULT_MODEL).strip()
        self.transport = transport or default_transport()
        self.timeout = timeout
        self.retry_wait = retry_wait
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

    def _models_to_try(self):
        return list(dict.fromkeys([self.model] + FALLBACK_MODELS))

    def _call(self, payload):
        """Call Gemini with retries: a busy model is retried once, then the next model is tried.
        Returns (text, model). Raises the last error if every model fails."""
        import time
        last = None
        for i, model in enumerate(self._models_to_try()):
            for attempt in range(2 if i == 0 else 1):
                try:
                    data = self.transport(API_URL.format(model=model),
                                          {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}, payload, self.timeout)
                    text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]).strip()
                    if not text:
                        raise RuntimeError("Gemini returned an empty answer")
                    return text, model
                except GeminiHTTPError as ex:
                    last = ex
                    if ex.status in RETRYABLE:
                        if attempt == 0 and i == 0:
                            time.sleep(self.retry_wait)
                        continue                      # retry / next model
                    if key_problem(ex):
                        raise                         # the key is unusable: every model would refuse it
                    break                             # model not found / not supported for this request: next model
                except Exception as ex:
                    last = ex
                    break
        raise last if last else RuntimeError("Gemini did not answer")

    @staticmethod
    def _friendly(ex):
        st = getattr(ex, "status", None)
        if st in (503, 500, 502, 504):
            return "Gemini is busy right now, showing the verified answer. Try again in a minute."
        if st == 429:
            return "Gemini's free quota is used up for the moment, showing the verified answer."
        why = key_problem(ex)
        if why:
            return f"Gemini is unavailable (Google rejected the API key: {why}), so this is the verified answer."
        if st in (400, 404):
            return f"Gemini could not answer ({(getattr(ex, 'message', '') or str(ex))[:150]}), showing the verified answer."
        return f"Gemini was not reachable ({str(ex)[:120]}), showing the verified answer."

    def reply(self, question, history=None, my_ratings=None):
        """Returns dict(question, text, evidence, source, note). source is 'gemini' or 'assistant'."""
        my_ratings = my_ratings or {}
        routed = to_english_intent(question) or question
        verified, evidence = self.a.answer(routed, my_ratings)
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
            text, model = self._call(payload)
        except Exception as ex:
            base["note"] = self._friendly(ex)
            # the key itself is unusable (invalid, revoked, restricted or disabled): let the app stop calling Gemini this session
            base["key_rejected"] = key_problem(ex) is not None
            return base
        bad = ungrounded_numbers(text, context + "\n" + question)
        if bad:
            base["note"] = ("Gemini's reply contained numbers that are not in the project results ("
                            + ", ".join(f"{b:g}" for b in bad[:5]) + "), so the verified answer is shown instead.")
            return base
        return {"question": question, "text": text, "evidence": evidence or "project facts sheet", "source": "gemini",
                "note": f"Written by Gemini ({model}); every number was checked against the project results."}

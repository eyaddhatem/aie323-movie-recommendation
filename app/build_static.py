"""Build the static Hugging Face Space (one self-contained index.html) from this repository.

The Space runs the real app in the visitor's browser with stlite (Streamlit on Pyodide), so it needs no server.
Run from the repository root after the notebook has produced data/, results/ and figures/:

    python app/build_static.py            # writes app/static/index.html

Then upload app/static/index.html to the Space (Files > Add file > Upload files), replacing the old one.

Differences from the normal app, applied only inside the bundle:
- app.py gets a short prefix that installs numpy/pandas/scipy with micropip if stlite has not loaded them yet;
- recsys.py uses a small NumPy row-normaliser instead of scikit-learn's (scikit-learn is not loaded in the browser).
  tests/test_static_build.py checks that both normalisers give the same result.
No API key is ever written into the bundle. To switch Gemini on for every visitor, add a file gemini_key.txt (containing only
the key) to the Space; index.html loads it at start-up. That file is public on a static Space: use a restricted key.
"""
import base64
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STLITE = "0.85.1"

STLITE_PREFIX = 'try:\n    import numpy, pandas, scipy\nexcept ImportError:\n    import micropip\n    await micropip.install(["numpy", "pandas", "scipy"])\n' * 3

SKLEARN_IMPORT = "from sklearn.preprocessing import normalize\n"
NUMPY_NORMALIZE = '''def normalize(X):
    if sparse.issparse(X):
        n = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel()); n[n == 0] = 1.0
        return sparse.diags(1.0 / n) @ X
    n = np.sqrt((X * X).sum(axis=1, keepdims=True)); n[n == 0] = 1.0
    return X / n
'''

SRC_FILES = ["src/assistant.py", "src/engine.py", "src/gemini_bot.py", "src/recsys.py"]
RESULT_FILES = ["test_Content.json", "test_ItemCF.json", "test_Popularity.json", "test_SVD.json", "test_UserCF.json",
                "cluster_k.json", "cluster_centroids.csv", "cluster_profiles.csv", "cluster_scaler.csv"]
DATA_FILES = ["ratings.csv", "movies.csv"]

HEAD = f'''<!doctype html>
<html><head><meta charset="UTF-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Movie Recommendation &amp; Audience Mining</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@stlite/browser@{STLITE}/build/stlite.css" />
</head><body><div id="root"></div>
<script type="module">
import {{ mount }} from "https://cdn.jsdelivr.net/npm/@stlite/browser@{STLITE}/build/stlite.js";
const bundle = '''

TAIL = ''';
const files = {};
for (const [path, v] of Object.entries(bundle)) {
  if (v.b64) { const bin = atob(v.b64); const arr = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i); files[path] = { data: arr }; }
  else files[path] = { data: v.text };
}
try { const k = await fetch("gemini_key.txt", { cache: "no-store" }); if (k.ok) { const t = (await k.text()).trim(); if (/^(AIza|AQ\\.)[A-Za-z0-9_.-]{20,}$/.test(t)) files["gemini_key.txt"] = { data: t }; } } catch (e) {}
mount({ requirements: ["pandas", "numpy", "scipy"], entrypoint: "app.py", files }, document.getElementById("root"));
</script></body></html>'''


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def browser_recsys(text):
    if SKLEARN_IMPORT not in text:
        raise ValueError("src/recsys.py no longer imports sklearn's normalize; update build_static.py")
    return text.replace(SKLEARN_IMPORT, NUMPY_NORMALIZE, 1)


def make_bundle(root=ROOT):
    missing = [p for p in ["data/ratings.csv", "data/movies.csv", "results/cluster_centroids.csv"] if not os.path.exists(os.path.join(root, p))]
    if missing:
        raise FileNotFoundError(f"Missing {missing}: run AIE323_Project5_Full.ipynb first (it downloads the data and writes results/).")
    bundle = {"app.py": {"text": STLITE_PREFIX + _read("app/app.py")}}
    for p in SRC_FILES:
        t = _read(p)
        bundle[p] = {"text": browser_recsys(t) if p.endswith("recsys.py") else t}
    for f in RESULT_FILES:
        bundle[f"results/{f}"] = {"text": _read(f"results/{f}")}
    for f in DATA_FILES:
        bundle[f"data/{f}"] = {"text": _read(f"data/{f}")}
    for f in sorted(os.listdir(os.path.join(root, "figures"))):
        if f.endswith(".png"):
            with open(os.path.join(root, "figures", f), "rb") as fh:
                bundle[f"figures/{f}"] = {"b64": base64.b64encode(fh.read()).decode()}
    return bundle


def build(out=os.path.join(ROOT, "app", "static", "index.html")):
    html = HEAD + json.dumps(make_bundle()) + TAIL
    if re.search(r"(AIza[0-9A-Za-z_-]{30,}|AQ\.[0-9A-Za-z_.-]{30,})", html):   # Google API keys (AIza... or AQ....): refuse to publish one
        raise ValueError("An API key appears in the bundle; remove it before building.")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    return out, len(html)


if __name__ == "__main__":
    path, size = build(*sys.argv[1:2])
    print(f"wrote {path} ({size / 1e6:.2f} MB)")

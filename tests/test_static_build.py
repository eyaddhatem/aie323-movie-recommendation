"""Checks for the static (in-browser) build of the app used on the Hugging Face Space."""
import ast, json, os, sys
import numpy as np
import pytest
from scipy import sparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "app"))
import build_static as bs


@pytest.fixture(scope="module")
def bundle():
    return bs.make_bundle()


def test_bundle_has_every_file_the_app_needs(bundle):
    for p in ["app.py", "src/engine.py", "src/recsys.py", "src/assistant.py", "src/gemini_bot.py",
              "data/ratings.csv", "data/movies.csv", "results/cluster_centroids.csv", "results/cluster_profiles.csv", "results/cluster_scaler.csv", "results/test_UserCF.json"]:
        assert p in bundle
    assert any(p.startswith("figures/") and "b64" in v for p, v in bundle.items())


def test_bundled_python_is_valid_and_sklearn_free(bundle):
    flags = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
    for p, v in bundle.items():
        if p.endswith(".py"):
            compile(v["text"], p, "exec", flags=flags)       # app.py uses top-level await (stlite)
    assert "sklearn" not in bundle["src/recsys.py"]["text"]


def test_numpy_normalize_matches_sklearn():
    from sklearn.preprocessing import normalize as sk
    ns = {}; exec("import numpy as np\nfrom scipy import sparse\n" + bs.NUMPY_NORMALIZE, ns); nn = ns["normalize"]
    rng = np.random.default_rng(0)
    D = rng.random((30, 12)); D[3] = 0
    S = sparse.random(40, 25, density=0.2, random_state=0, format="csr"); S = S.tolil(); S[5] = 0; S = S.tocsr()
    assert np.allclose(nn(D), sk(D))
    assert np.allclose(nn(S).toarray(), sk(S).toarray())


def test_no_api_key_in_bundle(bundle):
    import re
    assert not re.search(r"(AIza[0-9A-Za-z_-]{30,}|AQ\.[0-9A-Za-z_.-]{30,})", bs.HEAD + json.dumps(bundle) + bs.TAIL)


def test_page_loads_owner_key_file_at_startup():
    # the static page adds gemini_key.txt (if the Space has one) to the app's files before mounting
    assert 'fetch("gemini_key.txt"' in bs.TAIL and bs.TAIL.index("gemini_key.txt") < bs.TAIL.index("mount(")

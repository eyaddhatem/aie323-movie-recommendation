"""Download and unpack MovieLens ml-latest-small into data/ (run this on your own computer)."""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
dest = Path(__file__).resolve().parents[1] / "data"
dest.mkdir(exist_ok=True)
with urllib.request.urlopen(URL) as r:
    zipfile.ZipFile(io.BytesIO(r.read())).extractall(dest)
print("Done:", dest / "ml-latest-small")

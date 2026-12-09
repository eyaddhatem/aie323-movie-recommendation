# Deploying the app (public link)

1. On your computer: `pip install -r requirements.txt`, then `python scripts/download_data.py` (creates `data/ml-latest-small`, about 3 MB).
2. Run the pipeline once: `python run.py` (creates `results/`), then `streamlit run app.py` and check every tab.
3. Commit `data/ml-latest-small` and `results/` to the repo (both are small) and push.
4. Go to https://share.streamlit.io, sign in with GitHub, choose this repo, branch `main`, main file `app.py`, and deploy.
   The app reads `data/ml-latest-small` by default; set `MOVIELENS_DIR` in the app's secrets/environment to change it.
5. (Bonus assistant) Optionally add `ANTHROPIC_API_KEY` in the app's secrets so an LLM can phrase answers from the evidence tables.
6. Put the public URL in README.md before the discussion, and test it from a phone or another browser.

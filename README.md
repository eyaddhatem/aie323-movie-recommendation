# AIE323 Data Mining, Project 5: Movie Recommendation & Audience Mining
MovieLens `ml-latest-small` (100,836 ratings, 610 users, 9,724 movies).

Team (6): Aly Aldein Hassan (24100421) · Yasmine Ahmed (24100664) · Eyad Hatem (24100507) · Haneen Ehab (24102094) · Amir Emil (24100316) · Youssef Islam Sayeh (24100674)

[![Live app](https://img.shields.io/badge/Live%20app-Hugging%20Face-yellow)](https://huggingface.co/spaces/eyaddhatem/movie-recommendation-audience-mining)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eyaddhatem/aie323-movie-recommendation/blob/main/AIE323_Project5_Full.ipynb)

Live app (public, no install): https://huggingface.co/spaces/eyaddhatem/movie-recommendation-audience-mining
(first load takes 15-40 s because the models are fitted in the browser)

![The app: live UserCF recommendations for a sci-fi profile](demo/live_app_recommend.png)

Plain-language walkthrough of the whole project (data, models, metrics, app, bonus, discussion questions): [`report/AIE323_Project5_Explained.pdf`](report/AIE323_Project5_Explained.pdf)

## Where each requirement is
| Requirement (project PDF) | Where |
|---|---|
| Dataset understanding, EDA (15 plots in 11 figures, each with a written interpretation) | Notebook Part 1, `figures/01` to `11` |
| Data preparation and feature engineering decisions (missing, duplicates, outliers, encoding, scaling, leakage) | Notebook Part 1, table "Data preparation and feature engineering decisions" |
| User-item matrix, user-based CF, item-based CF, genre content baseline, popularity baseline, SVD | `src/recsys.py`, notebook Part 2 |
| Tuning on validation, held-out test (RMSE, MAE, Precision/Recall/NDCG@10, coverage, diversity), error analysis | Notebook Part 2, `results/` |
| Cold start, diversity, limitations | Notebook Part 2 "Cold-start discussion", Part 4 |
| User clustering (k-means, Ward compared) and PCA comparison | Notebook Part 3, `results/cluster_*` |
| Five insights, limitations, prioritized future work (why, how, metric) | Notebook Part 4, report sections 8 and 9 |
| Deployed app (rate or pick movies, live recommendations, charts, input checks) | `app/app.py`, live link above |
| Bonus 1: assistant grounded in project results (3+ verified questions) | App tab "Data-mining assistant", `src/assistant.py`, `src/gemini_bot.py`, notebook "Bonus 1" |
| Bonus 2: What-If simulator (3 scenarios, original vs modified) | App tab "What-If simulator", `src/engine.py`, notebook "Bonus 2", `results/whatif_scenarios.json` |
| Report, slides, demo video, tests | `report/`, `slides/`, `demo/`, `tests/` |

## What to run (Google Colab)
Open `AIE323_Project5_Full.ipynb` from this folder with "Open with > Google Colab", then Runtime > Run all. It is one notebook for the whole project (Part 0 setup, Part 1 EDA with outliers, Part 2 models, tuning grids, test evaluation and error analysis, Part 3 clustering, PCA dimension comparison, bonus assistant and What-If simulator, Gemini assistant bot, unit tests, deployed-app check, Part 4 insights, limitations and future work). No upload is needed: it downloads MovieLens from the public GroupLens URL and writes `src/*.py` (including the Gemini bot) and its tests itself. Only libraries Colab already has are used (numpy, pandas, scipy, scikit-learn, matplotlib, seaborn). Run time is about 8 to 12 minutes. Results are deterministic (seed 42).

The notebook in this folder is saved with its outputs. Those outputs, `results/`, `figures/` and the report all come from the same single run (local run, scikit-learn 1.7.2). An earlier Colab-saved run differed slightly for the genre content model only (NDCG@10 0.020 and coverage 0.812 instead of 0.018 and 0.810); a fresh Colab run may differ in the third decimal for that model.

## Run the app on Streamlit Community Cloud
Deploy it in one click (sign in with GitHub): https://share.streamlit.io/deploy?repository=eyaddhatem/aie323-movie-recommendation&branch=main&mainModule=app/app.py
Main file `app/app.py`; Streamlit Cloud installs `app/requirements.txt`. The repository has no `data/` folder, so on its first start the app downloads MovieLens ml-latest-small from GroupLens (a few seconds). For Gemini, add `GEMINI_API_KEY = "..."` under the app's Settings > Secrets. After deploying, the app has its own address, `https://<name-you-choose>.streamlit.app`.

## Run the app locally
```
pip install -r app/requirements.txt
streamlit run app/app.py          # needs data/ and results/ (run the notebook once first)
python -m pytest -q tests         # 34 tests
node tests/e2e/app_e2e.js docs/test_evidence   # 28 browser checks of the running app (needs Playwright; start the app first)
```

## Gemini assistant bot (bonus)
The "Data-mining assistant" tab is a chat bot (English or Arabic). Each question is answered first by the grounded assistant (`src/assistant.py`), which computes the answer from the data and saved results. With a Gemini API key, `src/gemini_bot.py` lets Gemini turn that verified answer into a conversational reply, using only a facts sheet built by the same assistant code. Every number in Gemini's reply is checked against those facts; if one cannot be traced, the reply is discarded and the verified answer is shown, with a note. If Gemini is busy it retries once and then tries the next Gemini model; without a key, or if every attempt fails, the bot answers with the verified assistant, so the app always works. Arabic questions are mapped to the matching verified answer, and Gemini replies in Arabic.
- Live (static) Space: add a file named `gemini_key.txt` to the Space containing only the key (Google keys start with `AQ.` or the older `AIza`) (Files > Add file > Create a new file). The page loads it at start-up and Gemini switches on for every visitor; there is no key box in the app. On a static Space that file is publicly readable, so use a dedicated key restricted to the Gemini API with a low quota, and delete it after grading. The key is never stored in this GitHub repository (`gemini_key.txt` is git-ignored).
- Server hosting: set `GEMINI_API_KEY` as a secret instead (see `.streamlit/secrets.toml.example`); never commit a real key.
- If the app says Google rejected the key, the status line now gives Google's reason and the fix: an invalid or deleted key (make a new one at aistudio.google.com/apikey), a website (HTTP referrer) restriction that blocks the Space, a key restricted to other APIs, or the Generative Language API not enabled in the key's project.
- Model: `gemini-3.5-flash-lite` by default; change it in the app or with `GEMINI_MODEL`.

## Updating the live Space
The Space is a single static `index.html` that runs the app in the browser with stlite (no server). Rebuild it from this repository with `python app/build_static.py` (writes `app/static/index.html`, about 4.3 MB) and upload that file to the Space, replacing the old one. The build swaps scikit-learn's `normalize` for an identical NumPy version (scikit-learn is not loaded in the browser); `tests/test_static_build.py` checks that they match and that no API key is in the bundle.

## Folder map
- `AIE323_Project5_Full.ipynb` the project notebook (with outputs)
- `notebooks/` the three earlier notebooks (01 to 03). They are superseded by the single notebook above and kept only for history; numbers in them can differ slightly.
- `src/` project code: `recsys.py` (split, models, metrics), `engine.py` (recommendations and What-If used by the app), `assistant.py` (grounded assistant), `gemini_bot.py` (Gemini chat bot with number check)
- `tests/` 34 tests: `test_project.py` (16: leakage, metrics, models, assistant, app cluster placement = k-means labels), `test_gemini_bot.py` (13: Gemini bot with a fake Gemini, no key needed), `test_static_build.py` (5: the Space bundle). Run `python -m pytest -q tests` from the project root with `data/` and `results/` in place; the notebook runs them for you
- `results/` test metrics (`test_*.json`, `test_summary.csv`), tuning grids (UserCF, ItemCF k / shrinkage / damping, SVD factors), candidate-pool check, error analysis by user activity, movie popularity and genre, outlier sensitivity, PCA dimension comparison, clusters, What-If scenarios
- `figures/` all plots (17 tuning grids, 18 error analysis, 19 PCA dimensions are new)
- `report/` `AIE323_Project5_Report_EN.pdf` (the report, 4 pages; section 7 covers the app and bonus features; rebuild it with `python report/build_report.py` after filling the team list at its top), `AIE323_Project5_Explained.pdf` (plain-language walkthrough and discussion questions, matches the current results), `AIE323_Project5_Code_Explanation_AR.pdf` (Arabic code explanation, written before the fix pass), `AIE323_Project5_Code_Explanation_EN.pdf` (the notebook explained cell by cell: what each cell does and how it is used; rebuild with `python report/build_code_explanation.py`)
- `slides/` presentation (pptx and pdf); `demo/` demo video (`AIE323_Project5_Demo.mp4`, captioned, about 4 min), its script and app screenshots
- `docs/` `Project_Explanation.pdf` (and `.md`): the whole project explained simply, requirement map for both PDFs, test report and likely discussion questions; `test_evidence/` browser-test screenshots and results
- `app/` `app.py` (the Streamlit app), `build_static.py` (builds the Space's `index.html`), `requirements.txt`

## Headline results (held-out test, K=10)
| Model | RMSE | NDCG@10 |
|---|---|---|
| UserCF | 0.888 | 0.195 (best ranking) |
| ItemCF | 0.866 (best rating) | 0.093 |
| SVD | 0.877 | 0.114 |
| Popularity | 0.976 | 0.096 |
| Content (genre) | 0.936 | 0.019 |

Known limits (details and prioritized future work in Part 4 of the notebook and in the report): random per-user split instead of a temporal split, one seed and 597 test users, ItemCF k=300 is not the validation optimum (k=500 is 0.006 RMSE better on validation), offline metrics only.

Data: GroupLens MovieLens ml-latest-small, https://grouplens.org/datasets/movielens/ (downloaded automatically, not stored here).

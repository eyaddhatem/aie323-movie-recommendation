# AIE323 Data Mining, Project 5: Movie Recommendation & Audience Mining
MovieLens `ml-latest-small` (100,836 ratings, 610 users, 9,724 movies). Author: Eyad Hatem.

Live app (public, no install): https://huggingface.co/spaces/eyaddhatem/movie-recommendation-audience-mining
(first load takes 15-40 s because the models are fitted in the browser)

## What to run (Google Colab)
Open `AIE323_Project5_Full.ipynb` from this folder with "Open with > Google Colab", then Runtime > Run all. It is one notebook for the whole project (Part 0 setup, Part 1 EDA with outliers, Part 2 models, tuning grids, test evaluation and error analysis, Part 3 clustering, PCA dimension comparison, bonus assistant and What-If simulator, unit tests, deployed-app check, Part 4 insights, limitations and future work). No upload is needed: it downloads MovieLens from the public GroupLens URL and writes `src/*.py` and `tests/test_project.py` itself. Only libraries Colab already has are used (numpy, pandas, scipy, scikit-learn, matplotlib, seaborn). Run time is about 8 to 12 minutes. Results are deterministic (seed 42).

The notebook in this folder is saved with its outputs. Those outputs, `results/`, `figures/` and the report all come from the same single run (local run, scikit-learn 1.7.2). An earlier Colab-saved run differed slightly for the genre content model only (NDCG@10 0.020 and coverage 0.812 instead of 0.018 and 0.810); a fresh Colab run may differ in the third decimal for that model.

## Gemini assistant bot (bonus)
The "Data-mining assistant" tab is a chat bot. Each question is answered first by the grounded assistant (`src/assistant.py`); with a Gemini key, Gemini (`src/gemini_bot.py`) rewrites that verified answer conversationally, using only a facts sheet built from the project results. Every number in Gemini's reply is checked against those facts; if one cannot be traced, the verified answer is shown instead. Without a key the bot still works (verified answers only).
- Key on the server (server-side Streamlit hosting): add `GEMINI_API_KEY` as a secret (see `.streamlit/secrets.toml.example`). Never commit the real key.
- Static (in-browser) hosting: do not put a key in the code (anyone could read it). Each visitor can paste their own key in "Gemini settings"; it stays in their session.
- Model: `gemini-3.5-flash-lite` by default; change it in the app or with `GEMINI_MODEL`.
- Tests: `tests/test_gemini_bot.py` (7 tests, fake Gemini, no key needed).

## Folder map
- `AIE323_Project5_Full.ipynb` the project notebook (with outputs)
- `notebooks/` the three earlier notebooks (01 to 03). They are superseded by the single notebook above and kept only for history; numbers in them can differ slightly.
- `src/` project code: `recsys.py` (split, models, metrics), `engine.py` (recommendations and What-If used by the app), `assistant.py` (grounded assistant)
- `tests/test_project.py` the 12 unit tests, `tests/test_gemini_bot.py` 7 tests for the Gemini bot (`pytest tests`, run from the project root with `src/`, `data/` and `results/` in place; the notebook does this for you)
- `results/` test metrics (`test_*.json`, `test_summary.csv`), tuning grids (UserCF, ItemCF k / shrinkage / damping, SVD factors), candidate-pool check, error analysis by user activity, movie popularity and genre, outlier sensitivity, PCA dimension comparison, clusters, What-If scenarios
- `figures/` all plots (17 tuning grids, 18 error analysis, 19 PCA dimensions are new)
- `report/` `AIE323_Project5_Report_EN.pdf` (the report, 4 pages), `AIE323_Project5_Code_Explanation_AR.pdf` (Arabic code explanation, written before the fix pass)
- `slides/` presentation (pptx and pdf); `demo/` demo script and app screenshots
- `app/` the app source and requirements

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

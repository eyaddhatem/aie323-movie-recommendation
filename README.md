# aie323-movie-recommendation
AIE323 Data Mining final project (Project 5): Movie Recommendation and Audience Mining on MovieLens

## Setup
```
pip install -r requirements.txt
# download ml-latest-small from https://grouplens.org/datasets/movielens/latest/ and unzip to data/ml-latest-small
python run.py --data-dir data/ml-latest-small      # full pipeline, writes results/
python run.py --synthetic                          # smoke test without the dataset
python -m pytest -q                                # tests
```
`ml-1m` (ratings.dat / movies.dat) is also supported via `--data-dir`.

## Run the app
```
MOVIELENS_DIR=data/ml-latest-small streamlit run app.py
```
Without the dataset the app starts in clearly-labelled demo mode on generated data. First start trains the models and writes `results/`.
Tabs: **Recommend** (pick/rate movies, 4 methods, explanations) · **What-if simulator** (edit ratings / method / content blend, compare original vs modified) ·
**Audience segments** · **Model results & EDA** · **Ask the data** (assistant grounded in project results, evidence table shown for every answer; set `ANTHROPIC_API_KEY` to let an LLM phrase the answer from that evidence only).

## What it does (maps to the Project 5 brief)
| Brief item | Where |
|---|---|
| Rating distributions, users, genres, sparsity (12 figures) | `moviereco/eda.py`, notebook section 2 |
| User-item matrix | `moviereco/models.py` (sparse CSR), `moviereco/data.py` |
| User-based and item-based CF | `UserKNN`, `ItemKNN` |
| Genre content baseline | `ContentGenre` |
| User clustering + explanation | `moviereco/mining.py` (K-Means, silhouette, genre-lift profiles), association rules |
| Held-out evaluation | `moviereco/evaluation.py`: RMSE/MAE, Precision/Recall/NDCG@10, coverage |
| Cold start, diversity, limitations | `cold_start_breakdown`, `diversity_novelty`, `REPORT.md` |
| Deployment | `app.py` (Streamlit) |
| Bonus: assistant, what-if | `moviereco/assistant.py`, "What-if simulator" tab |

Models are tuned on a validation split taken from the training data only. Outputs go to `results/` (CSV tables, EDA figures, `facts.json`).

## Status
Everything above runs and is covered by 19 passing tests on generated MovieLens-format data. It has **not** yet been run on the real dataset,
so `REPORT.md` has no result numbers yet and the app has not been deployed to a public URL.

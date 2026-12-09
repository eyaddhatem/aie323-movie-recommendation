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

## What it does
**Recommendation** (`moviereco/models.py`, per-user 80/20 hold-out, validation split from train only for tuning):
Popularity, BiasBaseline, ItemKNN (shrunk cosine on residuals), SVD (rating prediction), ImplicitSVD (top-N).
Metrics: RMSE, MAE, Precision/Recall/NDCG@10 (relevant = held-out rating >= 4, training items excluded), catalogue coverage.

**Audience mining** (`moviereco/mining.py`): user genre profiles, KMeans segmentation (k chosen by silhouette),
segment profiles (genre lift, size, mean rating), and genre association rules (support/confidence/lift).

Outputs in `results/`: `model_metrics.csv`, `audience_segments.csv`, `user_segments.csv`, `genre_rules.csv`, `overview.png`, `segment_genre_lift.png`.

## Status
Tested end to end on synthetic MovieLens-format data only (10 passing tests). Not yet run on the real dataset.

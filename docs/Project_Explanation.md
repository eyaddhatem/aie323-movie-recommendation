---
title: "Movie Recommendation & Audience Mining: The Whole Project, Simply Explained"
subtitle: "AIE323 Data Mining, Project 5 (with both bonus tasks)"
---

# 1. The project in one paragraph

We take **100,836 real movie ratings** (MovieLens, from 610 people on 9,724 movies) and build a system that
**recommends movies** to a person from the few movies they rated. We try **five ways** of recommending
(two "people like you" methods, a matrix-factorisation method, a genre method and a popularity baseline),
tune them on a validation set, and score them once on held-out ratings the models never saw.
We also **group users into 4 audience types** by the genres they watch. Everything is inside a
**public web app** with a recommender, a **What-If simulator** and a **chat assistant** that answers
questions using only the project's real numbers.

# 2. What the two PDFs ask, and where each item is done

## Main project PDF (Project 5)

| # | Requirement | Where it is done | Status |
|---|---|---|---|
| 29 | Rating distributions, users, genres, sparsity | Notebook Part 1, figures 01 to 13 | Done |
| 30 | User-item interaction matrix | `src/recsys.py` (`Index`, sparse matrix), Part 2 | Done |
| 31 | User-based and item-based collaborative filtering | `UserCF`, `ItemCF` in `src/recsys.py` | Done |
| 32 | Genre-based content baseline | `Content` model (genre vectors) | Done |
| 33 | Cluster users by preference and explain the groups | K-Means and Ward hierarchical clustering, Part 3 | Done |
| 34 | Held-out evaluation, rating and ranking metrics | RMSE, MAE, Precision@10, Recall@10, NDCG@10, coverage, diversity | Done |
| 35 | Cold start, diversity, limitations | Part 2 "Cold-start discussion", Part 4 | Done |
| General | 10+ visualisations with interpretations | 19 figures, each followed by an "Interpretation" cell | Done |
| General | Missing values, duplicates, outliers, encoding, scaling, leakage | "Data preparation and feature engineering decisions" table; leakage tests | Done |
| General | Feature engineering and reduction | Damped means, genre-share features, PCA comparison | Done |
| General | 3+ algorithms with a baseline, tuning | 5 models, tuning grids on validation only | Done |
| General | 5+ insights | Part 4, five insights | Done |
| General | Limitations and future work (mandatory) | Part 4: 7 limitations, prioritised table (why, how, metric) | Done |
| Deploy | Public interactive app using the real models | Hugging Face Space (Streamlit running in the browser) | Done |
| Submit | Notebook, GitHub repo, README, PDF report, slides, demo | `AIE323_Project5_Full.ipynb`, `report/`, `slides/`, `demo/` | Done (you still record the 3 to 5 minute video) |

## Bonus PDF

| Task | What is required | What we built | Status |
|---|---|---|---|
| 1. Smart assistant | Natural-language questions, answers from the real data, no invented results, 3+ verified questions | `src/assistant.py` computes every answer from the data or the saved results; optional Gemini rewording is checked number by number (`src/gemini_bot.py`) | Done, 10 questions verified (section 9) |
| 2. What-If analysis | Controls to change inputs, rerun the real model, compare original vs modified, 3+ scenarios, no causal claims | What-If tab: change or remove a rating, add a movie, change k, minimum ratings, popularity push; side-by-side lists, overlap %, genre-mix chart | Done, 3 scenarios (section 7) |

# 3. The data

* **Source:** GroupLens MovieLens `ml-latest-small` (downloaded automatically by the notebook).
* **Files used:** `ratings.csv` (userId, movieId, rating 0.5 to 5 in half stars, timestamp), `movies.csv` (title with year, pipe-separated genres), `tags.csv` (free-text tags, used only in the EDA).
* **Size:** 100,836 ratings, 610 users, 9,724 rated movies (9,742 in the catalog), 19 genres.
* **Target:** there is no single target column. For rating prediction the target is the `rating`; for ranking, a test movie counts as "relevant" when the user rated it **4 or higher**.
* **Key fact:** the user-movie matrix is **98.3% empty**. Most people rated only a small part of the catalog.

# 4. The pipeline, step by step

## 4.1 Exploratory data analysis (Part 1)
What we looked at and what we learned:

1. **Ratings lean positive.** Mean 3.50, and 4.0 is the most common rating. People mostly rate movies they chose to watch.
2. **A few users do a lot of the rating.** Users rated between 20 and 2,698 movies (median 70). 12 heavy users hold 18.4% of all ratings.
3. **Long tail of movies.** The median movie has only 3 ratings, and 62.5% of movies have fewer than 5. That makes those movies hard to recommend (the cold-start problem).
4. **Users differ in how strict they are.** User averages range from 1.28 to 5.0, so we subtract each user's (or movie's) own mean before comparing them. This is called **mean-centring**.
5. **Genres:** Drama, Comedy and Action are the most rated. Film-Noir, War and Documentary have the highest averages, because only fans watch them. Genres overlap a lot, for example Drama with Comedy.
6. **Time, tags, popularity:** no clean trend over time, very few tags, and popularity is only weakly related to quality (r = 0.13).

## 4.2 Data preparation (with reasons)
* **Missing values and duplicates:** none in the ratings, so nothing is dropped.
* **Outliers:** heavy users and very harsh or generous raters are **kept**, because they are real behaviour. Mean-centring and per-user metrics handle them. A sensitivity test showed that removing them does not change the order of the models.
* **Encoding:** genres become a 19-column 0/1 vector, ids become matrix row and column numbers, and the year is read from the title.
* **Scaling:** ratings share one scale. We mean-centre ratings, and we z-score the genre-share features before clustering so that big genres don't dominate the distances.
* **Split without leakage:** each user's ratings are split at random into **train 70% / validation 10% / test 20%**. No (user, movie) pair appears in two splits, and automatic tests check this. Tuning uses only the validation set. The test set is opened **once**, at the end.

## 4.3 The five models (in plain words)

| Model | Idea in one sentence |
|---|---|
| **Popularity** (baseline) | Recommend movies with the best *damped* average rating. A movie with few ratings is pulled toward the overall mean, so one 5-star rating can't put it at the top. |
| **Content (genre)** (baseline) | Build your genre taste from what you rated, then recommend movies whose genres match it best. |
| **UserCF** (user-based CF) | Find users whose ratings look like yours (cosine similarity on mean-centred ratings), then recommend what those neighbours liked. |
| **ItemCF** (item-based CF) | For each movie, find movies rated the same way by the same people, then score a new movie by how similar it is to the movies you liked. |
| **SVD** (matrix factorisation) | Compress the rating matrix into a few hidden "taste factors" per user and per movie, and predict a rating as user factors times movie factors. |

**Two details that matter a lot:**

* **Shrinkage:** a similarity computed from only a few shared ratings is weakened, because it is unreliable.
* **Damping when ranking:** a prediction backed by little evidence is pulled toward the average. Without this, the top-10 fills up with obscure movies. NDCG@10 rose from 0.005 to 0.116, about 24 times better.

## 4.4 Tuning (validation set only)
Grids for UserCF (neighbours k, shrinkage), ItemCF (k, shrinkage, damping) and SVD (number of factors).
The chosen settings are in `results/*_tune*.json` and figures 14 and 17.

## 4.5 How we measure quality
* **RMSE / MAE:** how far predicted stars are from the real stars (lower is better).
* **Precision@10:** share of the 10 recommendations the user actually liked (rated 4+ in the test set).
* **Recall@10:** share of the user's liked test movies that appear in the top 10.
* **NDCG@10:** like precision, but a hit at position 1 counts more than a hit at position 10 (higher is better).
* **Coverage:** share of the catalog that appears in anyone's top 10. **Diversity:** how different the movies in one list are.

## 4.6 Final results (held-out test, test opened once)

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | Coverage | Diversity |
|---|---|---|---|---|---|---|---|
| UserCF | 0.888 | 0.677 | **0.148** | **0.128** | **0.195** | 0.088 | 0.79 |
| ItemCF | **0.866** | **0.655** | 0.076 | 0.054 | 0.093 | 0.065 | 0.73 |
| SVD | 0.877 | 0.672 | 0.092 | 0.065 | 0.114 | 0.067 | 0.76 |
| Popularity | 0.976 | 0.756 | 0.077 | 0.053 | 0.096 | 0.020 | 0.74 |
| Content (genre) | 0.936 | 0.727 | 0.018 | 0.011 | 0.019 | 0.810 | 0.21 |

**How to read it:** ItemCF predicts star ratings best, but **UserCF builds the best top-10 lists**, with about
twice the NDCG of popularity. The genre model covers 81% of the catalog, but its lists are all one genre.

![Model comparison on the held-out test set](../figures/15_model_comparison.png){width=85%}


## 4.7 Error analysis
Errors are largest for **movies with fewer than 5 ratings** (RMSE about 1.0) and **light users** with 20 to 50 ratings (about 0.93),
against about 0.8 for popular movies and heavy users. Average scores hide where the models fail.

## 4.8 Audience clustering (Part 3)
* **Features:** each user's share of ratings per genre (19 numbers), z-scored.
* **Methods:** K-Means and Ward hierarchical clustering for k = 2 to 8, compared by silhouette score. K-Means was better at every k, and k = 4 gives groups that are easy to name.
* **The 4 groups:**

| Cluster | Name | Users | Over-represented genres (lift = how many times the average share) |
|---|---|---|---|
| 0 | Classic and documentary buffs | 131 | Film-Noir ×2.93, Documentary ×2.45 |
| 1 | Romance and feel-good fans | 154 | Musical ×1.76, Romance ×1.59 |
| 2 | Action, sci-fi and thriller fans | 236 | Action ×1.30, Sci-Fi ×1.29, Horror ×1.25 |
| 3 | Family, animation and fantasy fans | 89 | Animation ×2.43, Children ×2.00 |

* **Honest caveat:** the silhouette score is low (about 0.12), so these are **tendencies, not sharp groups**. PCA found no small set of dimensions that captures most of the variation (9 components are needed for 80%).

![Genre lift per audience cluster](../figures/13_cluster_genre_lift.png){width=90%}


# 5. The web app

**Link:** https://huggingface.co/spaces/eyaddhatem/movie-recommendation-audience-mining
(the first load takes 15 to 40 seconds because the real models are fitted inside your browser).

| Tab | What you can do |
|---|---|
| **Recommend** | Search movies and rate them, or load an example profile (sci-fi, family, drama/crime). Choose the model, the list length, the minimum number of ratings and genres. You get a table, charts, a "Why these?" explanation and your closest audience cluster. With fewer than 3 ratings the app uses popularity (cold start). |
| **What-If simulator** | Change or remove one of your ratings, add a hypothetical movie, change k, the minimum ratings or the popularity push. The model runs twice, and you see the original and modified lists, the overlap %, rank changes and a genre-mix chart. |
| **Data-mining assistant** | A chat in English or Arabic. Each answer shows its source (which file or computation it came from). |
| **Models & insights** | The test-results table, every figure and the cluster table. |
| **About** | What the app is and its limits. |

![The What-If tab in the live app](../demo/live_app_whatif.png){width=90%}


# 6. Bonus Task 1: the assistant (how it avoids inventing answers)

1. The question is matched to a topic, for example "model metrics", "genre", "clusters", "one movie's statistics", "similar movies" or "my recommendations".
2. The answer is **computed at that moment** from `ratings.csv`, `movies.csv`, the fitted ItemCF/UserCF models, or the saved `results/` files. No number is typed by hand.
3. If a Gemini key is configured, Gemini rewrites the answer in a friendlier way, using only a sheet of verified facts. **Every number in Gemini's reply is checked.** If any number can't be traced to the facts, the reply is thrown away and the verified answer is shown instead.
4. Off-topic questions (weather, directors) get "I can only answer from this project's data". Questions about models we did not train (for example a neural network) get an honest "this project did not train that model".

# 7. Bonus Task 2: What-If scenarios (sci-fi profile, UserCF)

| Scenario | Change | Top-10 overlap with the original | What it shows |
|---|---|---|---|
| A | Add family favourites (Toy Story, etc.) | 82% | A few extra ratings barely move a list that leans on popular movies. |
| B | Change The Matrix from 5 to 1 star | 25% | The biggest effect. With few ratings, one rating changes who your neighbours are. |
| C | k = 10 neighbours and a strong popularity push (0.7) | 67% | Model settings alone change the list: Star Wars VI and Forrest Gump drop out, and widely rated classics (Fight Club, The Godfather Part II) come in. |

**Note:** these are the model's reactions to different inputs, **not causal effects** on what a person would enjoy.

# 8. Five insights, limitations and future work (short version)

**Insights**

1. The best rating predictor (ItemCF) is not the best ranker (UserCF). Choose the model by the goal.
2. Damping the scores matters more than the choice of model. NDCG went from about 0.001 to 0.116 with it.
3. Models fail on the long tail and on light users. Report results per segment, not only the average.
4. Audience clusters are loose tendencies (silhouette 0.12), but they are still useful for audience-level suggestions.
5. Personalisation broadens exposure. UserCF covers 4 times more of the catalog than popularity (8.8% vs 2.0%) and doubles NDCG.

**Main limitations:** random split instead of a time-based split, one seed, a small and sparse dataset, offline metrics only,
genre-only content, and a browser-hosted app with a slow first load.

**Top future work (each has a metric to prove it):**

1. A time-based split. Compare NDCG@10 and RMSE with the current numbers.
2. 10 seeds with confidence intervals. Check which gaps between models are real.
3. A hybrid of collaborative filtering and genre/tag content. Measure RMSE on movies with fewer than 5 ratings.
4. Diversity re-ranking (MMR). Coverage should go up while NDCG stays within 5%.

# 9. How we tested everything (tester's report)

**Environment:** a fresh Linux container, Python 3, scikit-learn 1.7.2, real MovieLens data, Chromium browser.

| Test area | What was checked | Result |
|---|---|---|
| Full notebook, from scratch | "Run all" in an empty folder, as on a fresh Colab runtime | Completes without errors; regenerates `src/`, `results/`, `figures/` and the tests |
| Unit tests | 32 automatic tests: leakage-free split, metrics, model maths, What-If, recommendations, assistant vs raw data, Gemini number check with a fake Gemini, static build | **32 / 32 pass** |
| Assistant numbers | Answers recomputed independently with plain pandas (users, movies, sparsity, best genre, rare movies, best movie, model metrics) | All match |
| App in a real browser | 24 end-to-end checks: cold start, search, unknown title, add rating, example profile, all 4 models, genre filter, audience cluster, What-If (no change = 100%, change ≠ 100%), 6 assistant questions including Arabic, models tab, about tab, no Python or JavaScript errors | **24 / 24 pass** |
| Edge cases | Empty question, off-topic question, unknown movie, removing a rating, unknown movie id in What-If, filter that matches nothing | Handled cleanly |

**Bugs found while testing, and fixed:**

1. *"How many ratings does Toy Story have?"* returned the totals for the whole dataset. A **movie statistics** answer was added: Toy Story has 215 ratings, mean 3.92, 12th most rated.
2. *"What is the RMSE of a deep neural network?"* returned ItemCF's RMSE as if it answered the question. It now says the project did not train that model, then lists the real models.
3. *"Which cluster likes horror?"* gave a general description of all clusters. It now names the cluster with the highest lift for that genre (cluster 2, Horror ×1.25) and lists the lift for every cluster.

Each fix has a regression test, and the notebook's code cells were updated to match.

**Verified assistant questions for the demo** (answer = what the app says, checked against the data):

| Question | App answer | Checked against |
|---|---|---|
| Which model has the best NDCG@10? | UserCF, 0.195 | `results/test_UserCF.json` |
| What is the RMSE of ItemCF? | 0.866 | `results/test_ItemCF.json` |
| Which genre has the highest average rating? | Film-Noir 3.92 (870 ratings) | pandas group-by on genres |
| How many movies have fewer than 5 ratings? | 6,074 (62.5%) | pandas count |
| Best movie with at least 100 ratings? | Shawshank Redemption 4.43 (317 ratings) | pandas group-by |
| How many ratings does Toy Story have? | 215, mean 3.92 | pandas group-by |
| Which cluster likes horror? | Cluster 2, ×1.25 | `cluster_profiles.csv` |

# 10. How to run it

**Google Colab (recommended):** open `AIE323_Project5_Full.ipynb` with *Open with > Google Colab*, then *Runtime > Run all*.
It downloads the data, writes all the code and tests, trains everything, and runs the tests. It takes about 8 to 12 minutes, and nothing needs to be uploaded.

**On your computer:**

```
pip install -r app/requirements.txt
streamlit run app/app.py        # needs data/ and results/ (run the notebook once first)
python -m pytest -q tests       # 32 tests
```

# 11. Likely discussion questions (short answers)

* **Why split each user's ratings, not the users?** Collaborative filtering needs some ratings from every user to find neighbours. A per-user split keeps every user in training and still hides 20% of their ratings for testing.
* **How did you prevent leakage?** The splits share no (user, movie) pair, tuning uses only validation, the test set is opened once, and the cluster features use only train+validation. Automatic tests check the split.
* **Why does ItemCF win RMSE but lose NDCG?** RMSE averages over all rated movies, including ones the user didn't like. NDCG only cares about putting liked movies at the top. A likely reason is that ItemCF's predictions stay close to each movie's average, which is safe for RMSE but separates good picks from average ones less well.
* **What is cosine similarity on mean-centred ratings?** Subtract each user's mean, then measure the angle between the two users' rating vectors. 1 means the same taste, 0 means unrelated, and −1 means opposite taste.
* **What is NDCG?** A ranking score from 0 to 1 that rewards placing liked movies near the top of the list.
* **How do you handle a brand-new user?** With fewer than 3 ratings the app uses damped popularity. After that it uses UserCF.
* **Why k = 4 clusters?** K-Means silhouette was close for k = 2 to 4. k = 4 gives four clearly different, nameable groups, and we say openly that the separation is weak.
* **Does the What-If prove a cause?** No. It shows how the model's output reacts to changed inputs, not what a person would really enjoy.
* **How do we know the assistant doesn't make things up?** Every answer is computed from the data, the answer shows its source, and Gemini replies are checked number by number. The tests compare the answers with numbers recomputed from the raw files.

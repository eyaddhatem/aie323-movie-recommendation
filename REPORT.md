# Report (AIE323 Project 5): Movie Recommendation & Audience Mining

> Methodology, results and insights are produced by `run.py` / `notebooks/movielens_project.ipynb` on the real MovieLens data
> and must be copied here from `results/` once that run is done. Only the limitations section below is independent of the numbers.

## Limitations and Future Work

### Limitations
1. **Self-selected, positively skewed ratings.** Users rate what they chose to watch, so missing ratings are not random; offline metrics on held-out ratings favour popular movies and can overstate real satisfaction.
2. **Coarse content signal.** The content baseline and the audience segments use only genres (and release year); two films in the same genre can be very different, so content similarity is shallow and segments are broad.
3. **Evaluation is offline and static.** A random per-user hold-out ignores time (a recommender should predict the future from the past) and cannot measure diversity satisfaction, trust or click-through. Item cold-start is only partly measurable because test movies unseen in training cannot be scored by CF.
4. **Deployed app scale.** Similarities are held in memory and the model is retrained at start-up; this suits ml-latest-small but not millions of users.

### Future improvements (prioritised by impact / feasibility)
| # | Improvement | Why | How | Metric / experiment |
|---|---|---|---|---|
| 1 | **Temporal evaluation split** (high impact, easy) | Random splits leak the future and flatter models | Hold out each user's latest 20% of ratings by timestamp; retrain all models | Compare NDCG@10 and RMSE under random vs temporal split; ranking of models should be stable if conclusions are robust |
| 2 | **Hybrid CF + content with learned blend** (high impact, medium) | CF is strong for popular items, content helps cold items; the app already exposes a fixed blend weight | Add movie tags/genome or title text embeddings; learn the blend weight per user-activity bucket on the validation split | NDCG@10 for cold buckets (<20 ratings) and share of test ratings on <5-rating movies; A/B vs best single model |
| 3 | **Popularity-debiased ranking** (medium impact, easy) | Top-N lists concentrate on a few titles | Re-rank with MMR or an inverse-popularity penalty weighted by lambda | Coverage, Novelty, Diversity vs NDCG@10 as lambda increases (Pareto curve); choose lambda at the knee |
| 4 | **Approximate-nearest-neighbour serving + precomputed top-k** (medium, medium) | Needed for larger MovieLens versions | Build similarity index offline (FAISS/annoy), load only the index in the app | Latency per request and recall@k of the ANN lists vs exact lists |

"""Rating-prediction and top-N ranking metrics."""
import numpy as np
from scipy import sparse


def rating_metrics(model, test):
    pred = model.predict(test["u"].to_numpy(), test["i"].to_numpy())
    err = pred - test["rating"].to_numpy()
    return {"RMSE": float(np.sqrt(np.mean(err ** 2))), "MAE": float(np.mean(np.abs(err)))}


def ranking_metrics(model, train, test, n_users, n_items, k=10, rel_threshold=4.0, chunk=256):
    """Precision/Recall/NDCG@k over held-out ratings >= rel_threshold; train items are excluded
    from the candidate list. Also returns catalogue coverage of the recommended lists."""
    tr = sparse.csr_matrix((np.ones(len(train), dtype=bool), (train["u"], train["i"])), shape=(n_users, n_items))
    rel_df = test[test["rating"] >= rel_threshold]
    rel = sparse.csr_matrix((np.ones(len(rel_df), dtype=bool), (rel_df["u"], rel_df["i"])), shape=(n_users, n_items))
    users = np.unique(rel_df["u"].to_numpy())
    discount = 1.0 / np.log2(np.arange(k) + 2)
    prec, rec, ndcg, seen_items = [], [], [], set()
    for s in range(0, len(users), chunk):
        cu = users[s:s + chunk]
        sc = model.score(cu).astype(float)
        sc[tr[cu].toarray()] = -np.inf
        kk = min(k, n_items)
        top = np.argpartition(-sc, kk - 1, axis=1)[:, :kk]
        order = np.argsort(-np.take_along_axis(sc, top, axis=1), axis=1)
        top = np.take_along_axis(top, order, axis=1)
        relc = rel[cu].toarray()
        hits = np.take_along_axis(relc, top, axis=1)
        n_rel = relc.sum(1)
        prec.append(hits.sum(1) / kk)
        rec.append(hits.sum(1) / n_rel)
        dcg = (hits * discount[:kk]).sum(1)
        idcg = np.array([discount[:int(min(n, kk))].sum() for n in n_rel])
        ndcg.append(dcg / idcg)
        seen_items.update(top.ravel().tolist())
    return {f"Precision@{k}": float(np.concatenate(prec).mean()),
            f"Recall@{k}": float(np.concatenate(rec).mean()),
            f"NDCG@{k}": float(np.concatenate(ndcg).mean()),
            "Coverage": len(seen_items) / n_items,
            "UsersEvaluated": int(len(users))}

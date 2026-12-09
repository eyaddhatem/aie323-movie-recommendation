"""Recommenders: popularity, bias baseline, item-based kNN CF, SVD (latent factors)."""
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

RATING_MIN, RATING_MAX = 0.5, 5.0


class Recommender:
    name = "base"
    predicts_ratings = True

    def fit(self, train, n_users, n_items):
        raise NotImplementedError

    def score(self, users):
        """Dense (len(users), n_items) score matrix."""
        raise NotImplementedError

    def predict(self, users, items, chunk=256):
        users = np.asarray(users)
        items = np.asarray(items)
        out = np.empty(len(users))
        uniq = np.unique(users)
        for s in range(0, len(uniq), chunk):
            cu = uniq[s:s + chunk]
            sc = self.score(cu)
            m = np.isin(users, cu)
            out[m] = sc[np.searchsorted(cu, users[m]), items[m]]
        return np.clip(out, RATING_MIN, RATING_MAX)


class Popularity(Recommender):
    """Ranks by number of training ratings. Used only for top-N."""
    name = "Popularity"
    predicts_ratings = False

    def fit(self, train, n_users, n_items):
        self.counts = np.bincount(train["i"], minlength=n_items).astype(float)
        return self

    def score(self, users):
        return np.tile(self.counts, (len(users), 1))


class BiasBaseline(Recommender):
    """mu + damped item bias + damped user bias."""
    name = "BiasBaseline"

    def __init__(self, reg_i=10.0, reg_u=15.0):
        self.reg_i, self.reg_u = reg_i, reg_u

    def fit(self, train, n_users, n_items):
        u, i, r = train["u"].to_numpy(), train["i"].to_numpy(), train["rating"].to_numpy()
        self.mu = r.mean()
        n_i = np.bincount(i, minlength=n_items)
        self.bi = np.bincount(i, weights=r - self.mu, minlength=n_items) / (self.reg_i + n_i)
        n_u = np.bincount(u, minlength=n_users)
        self.bu = np.bincount(u, weights=r - self.mu - self.bi[i], minlength=n_users) / (self.reg_u + n_u)
        return self

    def pair(self, u, i):
        return self.mu + self.bu[u] + self.bi[i]

    def score(self, users):
        return self.mu + self.bu[users][:, None] + self.bi[None, :]


def _residual_matrices(train, base, n_users, n_items):
    u, i = train["u"].to_numpy(), train["i"].to_numpy()
    resid = train["rating"].to_numpy() - base.pair(u, i)
    R = sparse.csr_matrix((resid, (u, i)), shape=(n_users, n_items))
    B = sparse.csr_matrix((np.ones(len(u)), (u, i)), shape=(n_users, n_items))
    return R, B


class ItemKNN(Recommender):
    """Item-based CF on baseline residuals, shrunk cosine similarity, top-k neighbours."""
    name = "ItemKNN"

    def __init__(self, k=40, shrink=10.0, chunk=500):
        self.k, self.shrink, self.chunk = k, shrink, chunk

    def fit(self, train, n_users, n_items):
        self.base = BiasBaseline().fit(train, n_users, n_items)
        R, B = _residual_matrices(train, self.base, n_users, n_items)
        norms = np.sqrt(np.asarray(R.multiply(R).sum(axis=0)).ravel())
        inv = np.where(norms > 0, 1.0 / np.where(norms > 0, norms, 1), 0.0)
        Rn = (R @ sparse.diags(inv)).tocsc()
        Bc = B.tocsc()
        rows, cols, vals = [], [], []
        for s in range(0, n_items, self.chunk):
            e = min(s + self.chunk, n_items)
            sim = (Rn[:, s:e].T @ Rn).toarray()
            cnt = (Bc[:, s:e].T @ Bc).toarray()
            sim *= cnt / (cnt + self.shrink)
            sim[np.arange(e - s), np.arange(s, e)] = 0.0
            if n_items > self.k:
                top = np.argpartition(-np.abs(sim), self.k - 1, axis=1)[:, :self.k]
            else:
                top = np.tile(np.arange(n_items), (e - s, 1))
            r_idx = np.repeat(np.arange(s, e), top.shape[1])
            v = sim[np.arange(e - s)[:, None], top].ravel()
            keep = v != 0
            rows.append(r_idx[keep]); cols.append(top.ravel()[keep]); vals.append(v[keep])
        self.S = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                   shape=(n_items, n_items))
        self.ST = self.S.T.tocsr()
        self.absST = abs(self.S).T.tocsr()
        self.R, self.B = R.tocsr(), B.tocsr()
        return self

    def score(self, users):
        num = (self.R[users] @ self.ST).toarray()
        den = (self.B[users] @ self.absST).toarray()
        adj = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-9)
        return self.base.score(users) + adj


def _new_user_rows(base, ratings, n_items):
    """Fold-in for a brand-new user: {item_idx: rating} -> (residual row, mask row, user bias)."""
    idx = np.array(list(ratings.keys()), dtype=int)
    r = np.array(list(ratings.values()), dtype=float)
    ub = np.sum(r - base.mu - base.bi[idx]) / (base.reg_u + len(idx))
    resid = r - (base.mu + base.bi[idx] + ub)
    Rrow = sparse.csr_matrix((resid, (np.zeros(len(idx), dtype=int), idx)), shape=(1, n_items))
    Brow = sparse.csr_matrix((np.ones(len(idx)), (np.zeros(len(idx), dtype=int), idx)), shape=(1, n_items))
    return Rrow, Brow, ub


def _itemknn_score_new(self, ratings):
    n_items = self.S.shape[0]
    Rrow, Brow, ub = _new_user_rows(self.base, ratings, n_items)
    num = (Rrow @ self.ST).toarray()
    den = (Brow @ self.absST).toarray()
    adj = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-9)
    return (self.base.mu + ub + self.base.bi[None, :] + adj)[0]


ItemKNN.score_new = _itemknn_score_new


class UserKNN(Recommender):
    """User-based CF on baseline residuals: shrunk cosine between users, top-k neighbours."""
    name = "UserKNN"

    def __init__(self, k=40, shrink=10.0, chunk=500):
        self.k, self.shrink, self.chunk = k, shrink, chunk

    def fit(self, train, n_users, n_items):
        self.base = BiasBaseline().fit(train, n_users, n_items)
        R, B = _residual_matrices(train, self.base, n_users, n_items)
        norms = np.sqrt(np.asarray(R.multiply(R).sum(axis=1)).ravel())
        inv = np.where(norms > 0, 1.0 / np.where(norms > 0, norms, 1), 0.0)
        Rn = (sparse.diags(inv) @ R).tocsr()
        rows, cols, vals = [], [], []
        for s in range(0, n_users, self.chunk):
            e = min(s + self.chunk, n_users)
            sim = (Rn[s:e] @ Rn.T).toarray()
            cnt = (B[s:e] @ B.T).toarray()
            sim *= cnt / (cnt + self.shrink)
            sim[np.arange(e - s), np.arange(s, e)] = 0.0
            if n_users > self.k:
                top = np.argpartition(-np.abs(sim), self.k - 1, axis=1)[:, :self.k]
            else:
                top = np.tile(np.arange(n_users), (e - s, 1))
            v = sim[np.arange(e - s)[:, None], top].ravel()
            keep = v != 0
            rows.append(np.repeat(np.arange(s, e), top.shape[1])[keep]); cols.append(top.ravel()[keep]); vals.append(v[keep])
        self.S = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                   shape=(n_users, n_users))
        self.absS = abs(self.S).tocsr()
        self.R, self.B = R.tocsr(), B.tocsr()
        self.norms = norms
        return self

    def score_new(self, ratings):
        n_items = self.R.shape[1]
        Rrow, Brow, ub = _new_user_rows(self.base, ratings, n_items)
        nn = np.sqrt(Rrow.multiply(Rrow).sum())
        sim = (self.R @ Rrow.T).toarray().ravel() / np.maximum(self.norms * max(nn, 1e-9), 1e-9)
        cnt = (self.B @ Brow.T).toarray().ravel()
        sim = sim * cnt / (cnt + self.shrink)
        keep = np.argsort(-np.abs(sim))[:self.k]
        w = np.zeros_like(sim); w[keep] = sim[keep]
        num = w @ self.R
        den = np.abs(w) @ self.B
        num = np.asarray(num).ravel(); den = np.asarray(den).ravel()
        adj = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-9)
        return self.base.mu + ub + self.base.bi + adj

    def score(self, users):
        num = (self.S[users] @ self.R).toarray()
        den = (self.absS[users] @ self.B).toarray()
        adj = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-9)
        return self.base.score(users) + adj


class ContentGenre(Recommender):
    """Content baseline: user profile = baseline-residual-weighted genre vector;
    score = cosine(profile, movie genre vector). Works for brand-new items (no ratings needed)."""
    name = "ContentGenre"
    predicts_ratings = False

    def __init__(self, genre_matrix):
        self.G = np.asarray(genre_matrix, dtype=float)
        gn = np.linalg.norm(self.G, axis=1, keepdims=True)
        self.Gn = self.G / np.maximum(gn, 1e-9)

    def fit(self, train, n_users, n_items):
        self.base = BiasBaseline().fit(train, n_users, n_items)
        R, _ = _residual_matrices(train, self.base, n_users, n_items)
        P = R @ self.G
        self.P = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-9)
        return self

    def score(self, users):
        return self.P[users] @ self.Gn.T

    def score_new(self, ratings):
        idx = np.array(list(ratings.keys()), dtype=int)
        r = np.array(list(ratings.values()), dtype=float)
        w = r - r.mean() if len(r) > 1 and r.std() > 0 else r - 2.5
        p = w @ self.G[idx]
        n = np.linalg.norm(p)
        return (p / n if n > 0 else p) @ self.Gn.T


class SVDRecommender(Recommender):
    """Truncated SVD of the baseline-residual matrix (missing residual = 0)."""
    name = "SVD"

    def __init__(self, n_factors=20, seed=0):
        self.n_factors, self.seed = n_factors, seed

    def fit(self, train, n_users, n_items):
        self.base = BiasBaseline().fit(train, n_users, n_items)
        R, _ = _residual_matrices(train, self.base, n_users, n_items)
        k = min(self.n_factors, min(R.shape) - 1)
        svd = TruncatedSVD(n_components=k, random_state=self.seed)
        self.U = svd.fit_transform(R)
        self.Vt = svd.components_
        return self

    def score(self, users):
        return self.base.score(users) + self.U[users] @ self.Vt


class ImplicitSVD(Recommender):
    """Top-N model: truncated SVD of the binary 'user rated item' matrix (implicit feedback).
    Ranking by predicted rating favours obscure items; modelling who-rated-what ranks better."""
    name = "ImplicitSVD"
    predicts_ratings = False

    def __init__(self, n_factors=30, seed=0):
        self.n_factors, self.seed = n_factors, seed

    def fit(self, train, n_users, n_items):
        pos = train[train["rating"] >= 3.5]
        X = sparse.csr_matrix((np.ones(len(pos)), (pos["u"], pos["i"])), shape=(n_users, n_items))
        k = min(self.n_factors, min(X.shape) - 1)
        svd = TruncatedSVD(n_components=k, random_state=self.seed)
        self.U = svd.fit_transform(X)
        self.Vt = svd.components_
        return self

    def score(self, users):
        return self.U[users] @ self.Vt

    def score_new(self, ratings):
        idx = [i for i, r in ratings.items() if r >= 3.5]
        x = np.zeros(self.Vt.shape[1]); x[idx] = 1.0
        return (x @ self.Vt.T) @ self.Vt

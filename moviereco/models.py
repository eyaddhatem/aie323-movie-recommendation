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

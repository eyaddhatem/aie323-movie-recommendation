"""Core recommender code shared by the notebooks and the Streamlit app."""
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

def load(path="data"):
    r = pd.read_csv(f"{path}/ratings.csv"); m = pd.read_csv(f"{path}/movies.csv")
    m["year"] = m.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    m["genre_list"] = m.genres.apply(lambda g: [] if g == "(no genres listed)" else g.split("|"))
    return r, m

def split_per_user(r, test_frac=0.2, val_frac=0.1, seed=42):
    """Per-user random holdout: every user keeps train rows (>=20 ratings each in this dataset)."""
    rng = np.random.RandomState(seed); tr, va, te = [], [], []
    for _, g in r.groupby("userId"):
        idx = rng.permutation(len(g)); n_te = max(1, int(round(len(g)*test_frac))); n_va = max(1, int(round(len(g)*val_frac)))
        g = g.iloc[idx]; te.append(g.iloc[:n_te]); va.append(g.iloc[n_te:n_te+n_va]); tr.append(g.iloc[n_te+n_va:])
    return pd.concat(tr), pd.concat(va), pd.concat(te)

class Index:
    def __init__(self, users, items):
        self.u = {u:i for i,u in enumerate(sorted(users))}; self.i = {m:i for i,m in enumerate(sorted(items))}
        self.uinv = np.array(sorted(users)); self.iinv = np.array(sorted(items))

def matrix(df, ix):
    return sparse.csr_matrix((df.rating.values, (df.userId.map(ix.u).values, df.movieId.map(ix.i).values)),
                             shape=(len(ix.u), len(ix.i)))

class Popularity:
    def fit(self, tr, m=10):
        g = tr.groupby("movieId").rating.agg(["mean","count"]); mu = tr.rating.mean()
        self.score = (g["count"]*g["mean"] + m*mu)/(g["count"]+m); self.mu = mu; return self
    def predict(self, u, i): return self.score.get(i, self.mu)

class ItemCF:
    """Item-based CF: item-mean-centred cosine with co-rating shrinkage, top-k neighbours (sparse, built in chunks)."""
    def __init__(self, k=40, shrink=10, lam=0.0): self.k, self.shrink, self.lam = k, shrink, lam
    def fit(self, tr, ix):
        self.ix = ix; R = matrix(tr, ix).tocsr(); self.R = R
        cnt = np.asarray((R>0).sum(0)).ravel(); sm = np.asarray(R.sum(0)).ravel()
        self.gmean = tr.rating.mean(); self.mu_i = (sm + 5*self.gmean)/(cnt+5)
        C = R.copy().tocoo(); C.data = (C.data - self.mu_i[C.col]).astype(np.float32); C = C.tocsr()
        Cn = normalize(C.T.tocsr()).astype(np.float32).tocsr()   # items x users
        B = (R>0).T.astype(np.float32).tocsr(); n = Cn.shape[0]; rows=[];cols=[];vals=[]
        for a in range(0, n, 1000):
            S = (Cn[a:a+1000] @ Cn.T).toarray(); co = (B[a:a+1000] @ B.T).toarray()
            S = np.maximum(S*(co/(co+self.shrink)), 0)
            for r_ in range(S.shape[0]): S[r_, a+r_] = 0
            k = min(self.k, n-1); idx = np.argpartition(-S, k, axis=1)[:, :k]
            v = np.take_along_axis(S, idx, 1); mask = v>0
            rr = np.repeat(np.arange(a, a+S.shape[0]), k).reshape(-1,k)
            rows.append(rr[mask]); cols.append(idx[mask]); vals.append(v[mask])
        self.S = sparse.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))), shape=(n,n))  # row i = neighbours of item i
        self.St = self.S.T.tocsr(); return self
    def user_scores(self, ratings):
        """Score every item from rated items: sum_j sim(i,j)*(r_j-mu_j)/sum|sim|, over j among item i's neighbours."""
        n = len(self.ix.i); r = np.zeros(n); rated = np.zeros(n)
        for mid, rt in ratings.items():
            if mid in self.ix.i: j = self.ix.i[mid]; r[j] = rt - self.mu_i[j]; rated[j] = 1
        num = self.S @ r; den = self.S @ rated
        return np.where(den>0, self.mu_i + num/(den+self.lam+1e-9), np.nan), den
    def predict_user(self, u):
        row = self.R[self.ix.u[u]]; ratings = {self.ix.iinv[c]:d for c,d in zip(row.indices,row.data)}
        s,_ = self.user_scores(ratings); return np.where(np.isnan(s), self.mu_i, s)

class UserCF:
    """User-based CF: mean-centred cosine with shrinkage, top-k neighbours; lam damps predictions with little neighbour evidence."""
    def __init__(self, k=40, shrink=10, lam=0.0): self.k, self.shrink, self.lam = k, shrink, lam
    def fit(self, tr, ix):
        self.ix = ix; R = matrix(tr, ix).tocsr(); self.R = R
        cnt = np.asarray((R>0).sum(1)).ravel(); self.mu_u = np.asarray(R.sum(1)).ravel()/np.maximum(cnt,1)
        C = R.tocoo(); C.data = C.data - self.mu_u[C.row]; C = C.tocsr(); self.C = C
        Cn = normalize(C); self.Cn = Cn.tocsr(); S = (Cn@Cn.T).toarray(); co = ((R>0).astype(np.float32)@(R>0).T.astype(np.float32)).toarray()
        S = S*(co/(co+self.shrink)); np.fill_diagonal(S, 0); self.S = S
        self.Cd = C.toarray(); self.M = (R>0).toarray().astype(np.float32); return self
    def _score(self, s, mu):
        idx = np.argpartition(-s, self.k)[:self.k]; w = np.zeros_like(s); w[idx] = np.maximum(s[idx], 0)
        num = w @ self.Cd; den = w @ self.M
        return mu + np.where(den>0, num/(den+self.lam+1e-9), 0)
    def predict_user(self, u):
        a = self.ix.u[u]; return self._score(self.S[a], self.mu_u[a])
    def scores_from_ratings(self, ratings, exclude_user=None):
        """Fold in a user that is not in the matrix (movieId -> rating): same maths as a known user."""
        n = len(self.ix.i); v = np.zeros(n); mask = np.zeros(n, np.float32)
        for mid, rt in ratings.items():
            if mid in self.ix.i: j = self.ix.i[mid]; v[j] = rt; mask[j] = 1
        mu = v[mask>0].mean(); c = np.where(mask>0, v-mu, 0.0); nrm = np.linalg.norm(c)
        if nrm == 0: return np.full(n, mu)
        sim = (self.Cn @ (c/nrm)); co = self.M @ mask
        sim = sim*(co/(co+self.shrink))
        if exclude_user is not None: sim[self.ix.u[exclude_user]] = 0   # a known user must not be its own neighbour
        return self._score(sim, mu)

class Content:
    """Genre content baseline: TF-IDF-weighted genre vectors; user profile = rating-centred sum of liked movies' vectors."""
    def fit(self, tr, movies, ix):
        self.ix = ix; genres = sorted({g for l in movies.genre_list for g in l}); self.genres = genres
        mm = movies.set_index("movieId").reindex(ix.iinv)
        X = np.array([[g in l for g in genres] for l in mm.genre_list.apply(lambda x: x if isinstance(x,list) else [])], float)
        idf = np.log(len(X)/(1+X.sum(0))); self.X = normalize(X*idf); self.R = matrix(tr, ix).tocsr()
        self.mu_u = np.asarray(self.R.sum(1)).ravel()/np.maximum(np.asarray((self.R>0).sum(1)).ravel(),1); return self
    def profile(self, ratings):
        p = np.zeros(self.X.shape[1]); mu = np.mean(list(ratings.values()))
        for mid, rt in ratings.items():
            if mid in self.ix.i: p += (rt-mu)*self.X[self.ix.i[mid]]
        return p
    def predict_user(self, u):
        row = self.R[self.ix.u[u]]; ratings = {self.ix.iinv[c]:d for c,d in zip(row.indices,row.data)}
        return self.X @ self.profile(ratings)

# ----- evaluation -----
def rating_metrics(model_pred, te, ix, clip=(0.5,5)):
    """model_pred(u)-> score array over items on rating scale. Returns RMSE, MAE."""
    err = []
    for u, g in te.groupby("userId"):
        s = model_pred(u); p = np.clip(s[g.movieId.map(ix.i).values], *clip); err.append(p - g.rating.values)
    e = np.concatenate(err); return float(np.sqrt((e**2).mean())), float(np.abs(e).mean())

def ranking_metrics(score_fn, tr, te, ix, K=10, rel=4.0, min_count=10):
    """Hold-out ranking: for each user rank all unseen-in-train items; relevant = test items rated >= rel."""
    Rtr = matrix(tr, ix).tocsr(); P=[];Rc=[];N=[];rec_items=set(); users=0; lists=[]
    elig = np.asarray((Rtr>0).sum(0)).ravel() >= min_count   # candidate pool: items with enough train ratings (same for every model)
    for u, g in te.groupby("userId"):
        relv = set(g[g.rating>=rel].movieId.map(ix.i));
        if not relv: continue
        s = np.array(score_fn(u), float); s[np.isnan(s)] = -1e9; s[Rtr[ix.u[u]].indices] = -1e9; s[~elig] = -1e9
        top = np.argpartition(-s, K)[:K]; top = top[np.argsort(-s[top])]; hits = [t in relv for t in top]
        P.append(sum(hits)/K); Rc.append(sum(hits)/len(relv))
        dcg = sum(h/np.log2(i+2) for i,h in enumerate(hits)); idcg = sum(1/np.log2(i+2) for i in range(min(K,len(relv)))); N.append(dcg/idcg)
        rec_items.update(top.tolist()); lists.append(top); users+=1
    return dict(P=np.mean(P), R=np.mean(Rc), NDCG=np.mean(N), coverage=len(rec_items)/int(elig.sum()), users=users), lists

class SVDModel:
    """Biased truncated-SVD on the mean-centred train matrix (item+user bias baseline + low-rank residual)."""
    def __init__(self, n=30): self.n = n
    def fit(self, tr, ix):
        from scipy.sparse.linalg import svds
        self.ix = ix; R = matrix(tr, ix).tocsr(); self.R = R; mu = tr.rating.mean(); self.mu = mu
        cnt_i = np.asarray((R>0).sum(0)).ravel(); sum_i = np.asarray(R.sum(0)).ravel()
        self.bi = (sum_i - mu*cnt_i)/(cnt_i+10)
        C = R.tocoo(); d = C.data - mu - self.bi[C.col]
        cnt_u = np.bincount(C.row, minlength=R.shape[0]); su = np.bincount(C.row, weights=d, minlength=R.shape[0]); self.bu = su/(cnt_u+10)
        d = d - self.bu[C.row]; E = sparse.csr_matrix((d,(C.row,C.col)), shape=R.shape)
        U,s,Vt = svds(E.astype(np.float64), k=self.n); self.P = U*s; self.Q = Vt.T; return self
    def predict_user(self, u):
        a = self.ix.u[u]; return self.mu + self.bi + self.bu[a] + self.Q @ self.P[a]

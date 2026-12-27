"""Five detectors, one interface: fit(X) then score(X) -> 1-D anomaly score.
X is standardised, rows = 10-min samples; the first `nd` columns are operating drivers."""
import os
import numpy as np
N_JOBS = int(os.environ.get("OMP_NUM_THREADS", 4))      # stay inside the SLURM allocation

SEED = 0                                               # training seed; set by make()

def top3(R): return np.sort(np.abs(R), 1)[:, -3:].mean(1)

class PCA:
    def fit(s, X, nd):
        from sklearn.decomposition import PCA as P
        s.p = P(.9, svd_solver="full").fit(X); return s
    def score(s, X): return np.sqrt(((X - s.p.inverse_transform(s.p.transform(X))) ** 2).mean(1))

class IForest:
    def fit(s, X, nd):
        from sklearn.ensemble import IsolationForest as I
        s.m = I(n_estimators=200, max_samples=1024, random_state=SEED, n_jobs=N_JOBS).fit(X); return s
    def score(s, X): return np.concatenate([-s.m.score_samples(x) for x in np.array_split(X, len(X) // 200000 + 1)])

class LGBM:
    """Normal-behaviour model: every non-driver channel from the drivers."""
    def fit(s, X, nd):
        import lightgbm as L
        s.nd, h = nd, np.arange(len(X)) % 1440 < 1150; s.ms, s.sd = [], []      # blocked hold-out for residual scale
        for j in range(nd, X.shape[1]):
            m = L.LGBMRegressor(n_estimators=200, num_leaves=31, learning_rate=.05, subsample=.5, subsample_freq=1, verbose=-1, random_state=SEED, n_jobs=N_JOBS).fit(X[h, :nd], X[h, j])
            s.ms.append(m); s.sd.append((X[~h, j] - m.predict(X[~h, :nd])).std() + 1e-6)
        return s
    def score(s, X): return top3(np.stack([(X[:, s.nd + i] - m.predict(X[:, :s.nd])) / d for i, (m, d) in enumerate(zip(s.ms, s.sd))], 1))

class _Net:
    L = 1; masked = False; epochs = 8; watch = None    # watch: samples outside the fit; their loss is noted after each epoch and never used
    def _win(s, X):
        idx = np.maximum(np.arange(len(X))[:, None] - np.arange(s.L)[::-1], 0); return idx
    def fit(s, X, nd):
        import torch, torch.nn as nn
        torch.manual_seed(SEED); p = X.shape[1]; s.t = torch; h = min(64, max(8, p))
        if s.L > 1:
            s.n = nn.Sequential(nn.Conv1d(p, h, 3, padding=1), nn.ReLU(), nn.Conv1d(h, h // 2, 4, 4), nn.ReLU(), nn.Conv1d(h // 2, max(2, p // 4), 1),
                                nn.ReLU(), nn.ConvTranspose1d(max(2, p // 4), h, 4, 4), nn.ReLU(), nn.Conv1d(h, p, 3, padding=1))
        else:
            s.n = nn.Sequential(nn.Linear(2 * p, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, p))
        o = torch.optim.Adam(s.n.parameters(), 1e-3); X = torch.as_tensor(np.clip(X, -8, 8), dtype=torch.float32); I = s._win(X)
        n = min(len(X), 400_000); g = np.random.default_rng(SEED); s.log = []
        for _ in range(s.epochs):
            for b in np.array_split(g.permutation(len(X))[:n], n // 1024 + 1):
                if s.L > 1: x = X[I[b]].transpose(1, 2); l = ((s.n(x) - x) ** 2).mean()
                else:
                    x = X[b]; M = (torch.rand_like(x) < .5).float(); l = (((s.n(torch.cat([x * (1 - M), M], 1)) - x) ** 2) * M).sum() / M.sum()
                o.zero_grad(); l.backward(); o.step()
            if s.watch is not None: s.log.append(s._loss(s.watch))
        return s
    def _loss(s, X):
        """Loss on other samples with fixed masks, without touching the random state of the training."""
        t = s.t; X = t.as_tensor(np.clip(X, -8, 8), dtype=t.float32); I = s._win(X); g = t.Generator().manual_seed(2); a = c = 0.
        with t.no_grad():
            for b in np.array_split(np.arange(len(X)), len(X) // 20000 + 1):
                if s.L > 1: x = X[I[b]].transpose(1, 2); a += float(((s.n(x) - x) ** 2).sum()); c += x.numel()
                else: x = X[b]; M = (t.rand(x.shape, generator=g) < .5).float(); a += float((((s.n(t.cat([x * (1 - M), M], 1)) - x) ** 2) * M).sum()); c += float(M.sum())
        return a / c
    def score(s, X):
        t = s.t; X = t.as_tensor(np.clip(X, -30, 30), dtype=t.float32); I = s._win(X); out = []
        p = X.shape[1]; g = t.Generator().manual_seed(1); H = (t.rand(4, p, generator=g) < .5).float(); H = t.cat([H, 1 - H])
        with t.no_grad():
            for b in np.array_split(np.arange(len(X)), len(X) // 20000 + 1):
                if s.L > 1: x = X[I[b]].transpose(1, 2); r = (s.n(x) - x)[:, :, -1]
                else: x = X[b]; r = sum((s.n(t.cat([x * (1 - M), M.expand_as(x)], 1)) - x) * M for M in H) / 4
                out.append((r ** 2).mean(1).sqrt().numpy())
        return np.concatenate(out)

class ConvAE(_Net): L = 12
class MaskedAE(_Net): masked = True
DETECTORS = dict(pca=PCA, iforest=IForest, lgbm=LGBM, convae=ConvAE, maskedae=MaskedAE)

def make(name):
    """'convae' -> training seed 0, 'convae_s2' -> training seed 2."""
    global SEED
    name, _, e = name.partition("_e"); base, _, k = name.partition("_s"); SEED = int(k or 0); m = DETECTORS[base]()
    if e: m.epochs = int(e)                             # e.g. convae_e32: 32 epochs instead of 8
    return m

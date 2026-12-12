"""Stage 2 building blocks: daily demand curves, a VAE, a conditional WGAN-GP and evaluation metrics.

A sample is one zone-day: 24 Hellinger coordinates sqrt(hourly share) + 1 volume coordinate
log(day total / zone median day total). Features are standardised before training.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import linalg
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import NearestNeighbors
from torch import nn

from .data import Counts

torch.set_num_threads(2)
N_CLASSES = 3  # weekday, weekend, rare (holiday / snow)
CLASS_NAMES = ["weekday", "weekend", "rare"]


# ------------------------------------------------------------------ data
@dataclass
class Curves:
    X: np.ndarray  # (n, 25) raw features
    y: np.ndarray  # (n,) day type
    day: np.ndarray  # (n,) day index
    zone: np.ndarray  # (n,) zone id


def build_curves(c: Counts, min_median_daily: float = 150) -> Curves:
    daily = c.counts.sum(2)  # (zones, days)
    med = np.median(daily, axis=1)
    zones = np.where(med >= min_median_daily)[0]
    X, y, day, zone = [], [], [], []
    dt = c.day_type
    for zi in zones:
        for d in range(daily.shape[1]):
            tot = daily[zi, d]
            if tot < 10:
                continue
            share = c.counts[zi, d] / tot
            X.append(np.concatenate([np.sqrt(share), [np.log(tot / med[zi])]]))
            y.append(dt[d])
            day.append(d)
            zone.append(c.zone_ids[zi])
    return Curves(np.array(X, dtype=np.float32), np.array(y), np.array(day), np.array(zone))


def split_by_day(cur: Curves, seed: int, test_frac: float = 0.2):
    """Hold out whole days (stratified by day type) so the same day never leaks across splits."""
    rng = np.random.default_rng(seed)
    days = np.unique(cur.day)
    dtype = np.array([cur.y[cur.day == d][0] for d in days])
    test_days = []
    for t in range(N_CLASSES):
        dd = days[dtype == t]
        if t == 2:  # only a handful of rare days: hold out one, cycling through them across seeds
            test_days.append(dd[seed % len(dd)])
            continue
        n = max(1, int(round(test_frac * len(dd))))
        test_days.extend(rng.choice(dd, n, replace=False))
    te = np.isin(cur.day, test_days)
    return ~te, te


class Scaler:
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd

    def inverse(self, Z):
        return Z * self.sd + self.mu


def to_shares(X_raw: np.ndarray) -> np.ndarray:
    """Hellinger coordinates -> hourly shares that sum to 1 (for plotting)."""
    s = np.clip(X_raw[:, :24], 0, None) ** 2
    return s / s.sum(1, keepdims=True).clip(1e-9)


# ------------------------------------------------------------------ VAE
class VAE(nn.Module):
    def __init__(self, d_in=25, d_lat=6, h=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.mu = nn.Linear(h, d_lat)
        self.logvar = nn.Linear(h, d_lat)
        self.dec = nn.Sequential(nn.Linear(d_lat, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d_in))
        self.d_lat = d_lat

    def forward(self, x):
        hh = self.enc(x)
        mu, lv = self.mu(hh), self.logvar(hh).clamp(-8, 8)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return self.dec(z), mu, lv

    @torch.no_grad()
    def encode(self, x):
        return self.mu(self.enc(torch.as_tensor(x, dtype=torch.float32))).numpy()

    @torch.no_grad()
    def decode(self, z):
        return self.dec(torch.as_tensor(z, dtype=torch.float32)).numpy()

    @torch.no_grad()
    def sample(self, n, seed=0):
        g = torch.Generator().manual_seed(seed)
        return self.decode(torch.randn(n, self.d_lat, generator=g))


def train_vae(Xs: np.ndarray, beta=1.0, d_lat=6, epochs=60, seed=0, lr=2e-3, bs=256):
    torch.manual_seed(seed)
    m = VAE(Xs.shape[1], d_lat)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    X = torch.as_tensor(Xs, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), bs):
            xb = X[perm[i:i + bs]]
            rec, mu, lv = m(xb)
            rl = ((rec - xb) ** 2).sum(1).mean()
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            beta_t = beta * min(1.0, (ep + 1) / 10)  # KL warm-up
            loss = rl + beta_t * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        rec, mu, lv = m(X)
        # deterministic reconstruction for reporting
        rec_det = m.dec(mu)
        recon = float(((rec_det - X) ** 2).sum(1).mean())
        kl = float((-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean())
        active = int((mu.var(0) > 0.01).sum())
    return m, {"recon_mse": recon, "kl": kl, "active_units": active}


# ------------------------------------------------------------------ conditional WGAN-GP
class Gen(nn.Module):
    def __init__(self, d_noise=16, d_out=25, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_noise + N_CLASSES, h), nn.LeakyReLU(0.2), nn.Linear(h, h),
                                 nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, d_out))
        self.d_noise = d_noise

    def forward(self, z, y):
        return self.net(torch.cat([z, nn.functional.one_hot(y, N_CLASSES).float()], 1))

    @torch.no_grad()
    def sample(self, n, cls: int, seed=0):
        g = torch.Generator().manual_seed(seed)
        z = torch.randn(n, self.d_noise, generator=g)
        return self(z, torch.full((n,), cls, dtype=torch.long)).numpy()


class Critic(nn.Module):
    def __init__(self, d_in=25, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in + N_CLASSES, h), nn.LeakyReLU(0.2), nn.Linear(h, h),
                                 nn.LeakyReLU(0.2), nn.Linear(h, 1))

    def forward(self, x, y):
        return self.net(torch.cat([x, nn.functional.one_hot(y, N_CLASSES).float()], 1))


def train_cwgan(Xs, y, steps=3000, seed=0, n_critic=5, gp=10.0, bs=256, lr=1e-4, log_every=100):
    """Conditional WGAN-GP. Rare class is oversampled in each batch so the critic sees it."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    G, D = Gen(d_out=Xs.shape[1]), Critic(Xs.shape[1])
    oG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.9))
    oD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.9))
    X = torch.as_tensor(Xs, dtype=torch.float32)
    Y = torch.as_tensor(y, dtype=torch.long)
    w = np.ones(len(y))
    for t in range(N_CLASSES):  # balanced class sampling
        w[y == t] = 1.0 / max((y == t).sum(), 1)
    w /= w.sum()
    hist = []
    for step in range(steps):
        for _ in range(n_critic):
            idx = torch.as_tensor(rng.choice(len(X), bs, p=w))
            xr, yr = X[idx], Y[idx]
            z = torch.randn(bs, G.d_noise)
            xf = G(z, yr).detach()
            eps = torch.rand(bs, 1)
            xi = (eps * xr + (1 - eps) * xf).requires_grad_(True)
            grad = torch.autograd.grad(D(xi, yr).sum(), xi, create_graph=True)[0]
            pen = ((grad.norm(2, dim=1) - 1) ** 2).mean()
            w_dist = D(xr, yr).mean() - D(xf, yr).mean()
            lossD = -w_dist + gp * pen
            oD.zero_grad()
            lossD.backward()
            oD.step()
        idx = torch.as_tensor(rng.choice(len(X), bs, p=w))
        z = torch.randn(bs, G.d_noise)
        lossG = -D(G(z, Y[idx]), Y[idx]).mean()
        oG.zero_grad()
        lossG.backward()
        oG.step()
        if step % log_every == 0:
            hist.append((step, float(w_dist.detach())))
    G.eval()
    return G, hist


# ------------------------------------------------------------------ metrics
def frechet_distance(A: np.ndarray, B: np.ndarray) -> float:
    """Frechet distance between Gaussian fits of two samples (FID formula on raw features)."""
    mu1, mu2 = A.mean(0), B.mean(0)
    d = A.shape[1]
    s1 = np.cov(A, rowvar=False) + 1e-6 * np.eye(d)
    s2 = np.cov(B, rowvar=False) + 1e-6 * np.eye(d)
    # tr sqrt(s1 s2) = tr sqrt(r1 s2 r1) with r1 = s1^(1/2); the latter is symmetric PSD -> stable via eigh
    w1, v1 = linalg.eigh(s1)
    r1 = (v1 * np.sqrt(np.clip(w1, 0, None))) @ v1.T
    w = linalg.eigvalsh(r1 @ s2 @ r1)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(np.clip(w, 0, None)).sum())


def c2st_auc(real: np.ndarray, fake: np.ndarray, seed=0, n=2000) -> float:
    """Classifier two-sample test: AUC of a random forest telling real from synthetic (0.5 = ideal)."""
    rng = np.random.default_rng(seed)
    n = min(n, len(real), len(fake))
    r = real[rng.choice(len(real), n, replace=False)]
    f = fake[rng.choice(len(fake), n, replace=False)]
    X = np.vstack([r, f])
    y = np.r_[np.zeros(n), np.ones(n)]
    p = cross_val_predict(RandomForestClassifier(200, random_state=seed, n_jobs=2), X, y, cv=3,
                          method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def mode_collapse_report(real: np.ndarray, fake: np.ndarray, k=20, seed=0) -> dict:
    """NDB-style test (Richardson & Weiss, 2018) + coverage + diversity ratio.

    Bins = k-means cells of the real data. A collapsed generator leaves many cells empty
    (low coverage) and has many cells whose share differs significantly from the real share.
    """
    km = KMeans(k, n_init=10, random_state=seed).fit(real)
    pr = np.bincount(km.labels_, minlength=k) / len(real)
    pf = np.bincount(km.predict(fake), minlength=k) / len(fake)
    n1, n2 = len(real), len(fake)
    p = (pr * n1 + pf * n2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) + 1e-12
    ndb = int((np.abs(pr - pf) / se > 1.96).sum())
    rng = np.random.default_rng(seed)

    def mpd(A):
        A = A[rng.choice(len(A), min(1000, len(A)), replace=False)]
        d = np.linalg.norm(A[:, None] - A[None], axis=-1)
        return d[np.triu_indices(len(A), 1)].mean()

    return {"ndb_significant_bins": ndb, "bins": k, "coverage": float((pf >= 0.25 * pr).mean()),
            "diversity_ratio": float(mpd(fake) / mpd(real)),
            "max_bin_share_fake": float(pf.max()), "max_bin_share_real": float(pr.max())}


def dcr_privacy(train: np.ndarray, holdout: np.ndarray, fake: np.ndarray, seed: int = 0) -> dict:
    """Nearest-neighbour privacy check.

    ratio            : median distance synthetic->train / median distance holdout->train.
                       < 1 can mean copying OR just that samples sit in dense regions.
    memorisation_ratio: median distance synthetic->train / synthetic->holdout, with train subsampled to
                       the holdout size. ~1 = synthetic is no closer to records it was trained on than to
                       unseen records (no memorisation); << 1 = the generator copies training records.
    """
    rng = np.random.default_rng(seed)
    nn_ = NearestNeighbors(n_neighbors=1).fit(train)
    d_fake = nn_.kneighbors(fake)[0][:, 0]
    d_hold = nn_.kneighbors(holdout)[0][:, 0]
    q5 = np.quantile(d_hold, 0.05)
    sub = train[rng.choice(len(train), len(holdout), replace=False)]
    d_ft = NearestNeighbors(n_neighbors=1).fit(sub).kneighbors(fake)[0][:, 0]
    d_fh = NearestNeighbors(n_neighbors=1).fit(holdout).kneighbors(fake)[0][:, 0]
    return {"median_dcr_synthetic": float(np.median(d_fake)), "median_dcr_holdout": float(np.median(d_hold)),
            "ratio": float(np.median(d_fake) / np.median(d_hold)),
            "memorisation_ratio": float(np.median(d_ft) / np.median(d_fh)),
            "share_synthetic_below_holdout_p5": float((d_fake < q5).mean()),
            "exact_copies": int((d_fake < 1e-4).sum())}

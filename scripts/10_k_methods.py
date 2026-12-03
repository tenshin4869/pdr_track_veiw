"""Step 10: compare ways to tell how many seats one route's end points contain (k).

Every method works on the end points of one representative route, projected on their main
axis (the direction the one-seat spread sigma was measured in, scripts/09_kousei_sigma.py).
sigma = 0.5745 m (one-seat calibration, provisional). Labels are used only to score k.

Methods
- midpoint : current rule, k nearest to s_k = sqrt(sigma^2 + D^2 (k^2 - 1) / 12) (seats.midpoint_k)
- cover    : how many one-seat windows (95 % width of one seat) cover the central 90 % of points
- cloud_bic: place k one-seat clouds (width fixed to sigma, positions and shares free, EM);
             pick k by BIC
- cloud_mc : same clouds; add one more cloud only while the likelihood gain beats what an extra
             cloud gains by chance (simulated from the fitted k-cloud model, 95th percentile)

Usage: uv run python scripts/10_k_methods.py
Needs outputs/06_seats/seat_points.csv and outputs/06_seats/seat_count_final/routes_B.csv.
Outputs (git-ignored): outputs/10_k_methods/  synthetic.csv, real.csv, fig_*.png
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from seatcount.layout import configure_style
from seatcount.seats import midpoint_k

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "10_k_methods"


@dataclass(frozen=True)
class KConfig:
    # Provisional values; nothing is tuned on the experiment labels.
    sigma_m: float = 0.5745  # one-seat spread along the main axis (calibration 2026-11-06)
    max_k: int = 3  # user hypothesis 2026-11-06
    chance_q: float = 0.95  # cloud_mc: gain must beat this quantile of the chance gain
    n_sim: int = 200  # cloud_mc: simulated data sets per step
    cover_in: float = 0.90  # cover: central share of points to cover
    cover_win: float = 0.95  # cover: a window holds this share of one seat
    em_iter: int = 80


METHODS = ["midpoint", "cover", "cloud_bic", "cloud_mc", "grid_bic"]
LABEL = {
    "midpoint": "現行(s_k の中点)",
    "cover": "窓で覆う",
    "cloud_bic": "雲を置く+BIC",
    "cloud_mc": "雲を置く+偶然の上限",
    "grid_bic": "等間隔の雲+BIC",
}


def project(xy: np.ndarray) -> np.ndarray:
    """1-D coordinate along the main axis (largest spread), centred (draft: beyond §6)."""
    c = xy - xy.mean(0)
    _, v = np.linalg.eigh(np.cov(c.T))
    return c @ v[:, 1]


def fit_clouds(x: np.ndarray, k: int, sigma: float, n_iter: int):
    """EM for k clouds of fixed width sigma; x is (B, n). Returns loglik (B,), mu, w (B, k)."""
    x = np.atleast_2d(x)
    b, n = x.shape
    if k == 1:
        mu = x.mean(1, keepdims=True)
        w = np.ones((b, 1))
    else:
        mu = np.quantile(x, (np.arange(k) + 0.5) / k, axis=1).T  # (B, k)
        w = np.full((b, k), 1.0 / k)
        for _ in range(n_iter):
            lp = np.log(w)[:, None, :] - (x[:, :, None] - mu[:, None, :]) ** 2 / (2 * sigma**2)
            r = np.exp(lp - logsumexp(lp, axis=2, keepdims=True))
            nk = r.sum(1) + 1e-12
            w = nk / n
            mu = (r * x[:, :, None]).sum(1) / nk
    lp = np.log(w)[:, None, :] - (x[:, :, None] - mu[:, None, :]) ** 2 / (2 * sigma**2)
    ll = logsumexp(lp, axis=2).sum(1) - n * np.log(sigma * np.sqrt(2 * np.pi))
    return ll, mu, w


def fit_grid(x: np.ndarray, k: int, sigma: float, pitch: float, n_iter: int):
    """EM for k clouds of width sigma on an evenly spaced row (pitch); centre and shares free."""
    x = np.asarray(x, float)
    n = len(x)
    off = (np.arange(k) - (k - 1) / 2) * pitch
    c, w = x.mean(), np.full(k, 1.0 / k)
    for _ in range(n_iter if k > 1 else 1):
        lp = np.log(w)[None, :] - (x[:, None] - c - off[None, :]) ** 2 / (2 * sigma**2)
        r = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
        w = r.mean(0) + 1e-12
        c = (r * (x[:, None] - off[None, :])).sum() / n
    lp = np.log(w)[None, :] - (x[:, None] - c - off[None, :]) ** 2 / (2 * sigma**2)
    ll = logsumexp(lp, axis=1).sum() - n * np.log(sigma * np.sqrt(2 * np.pi))
    return ll, c + off, w


def k_grid_bic(x, cfg: KConfig, pitch: float) -> int:
    """Evenly spaced clouds (pitch D known), shares free; k by BIC (params: centre + k-1 shares)."""
    n = len(x)
    bic = [
        -2 * fit_grid(x, k, cfg.sigma_m, pitch, cfg.em_iter)[0] + k * np.log(n)
        for k in range(1, cfg.max_k + 1)
    ]
    return int(np.argmin(bic)) + 1


def k_cloud_bic(x, cfg: KConfig) -> int:
    n = len(x)
    bic = [
        -2 * fit_clouds(x, k, cfg.sigma_m, cfg.em_iter)[0][0] + (2 * k - 1) * np.log(n)
        for k in range(1, cfg.max_k + 1)
    ]
    return int(np.argmin(bic)) + 1


_CHANCE_CACHE: dict = {}


def _chance_gain_one(n: int, cfg: KConfig, seed: int) -> np.ndarray:
    """Gain of a 2nd cloud on data from ONE seat (n points); independent of position."""
    if n not in _CHANCE_CACHE:
        sim = np.random.default_rng(seed + n).normal(0, cfg.sigma_m, (cfg.n_sim, n))
        _CHANCE_CACHE[n] = (
            fit_clouds(sim, 2, cfg.sigma_m, cfg.em_iter)[0]
            - fit_clouds(sim, 1, cfg.sigma_m, cfg.em_iter)[0]
        )
    return _CHANCE_CACHE[n]


def k_cloud_mc(x, cfg: KConfig, seed: int, return_trace: bool = False):
    """Add a cloud while the gain beats chance (parametric simulation from the k-cloud fit)."""
    rng = np.random.default_rng(seed)
    n, k, trace = len(x), 1, []
    while k < cfg.max_k:
        ll_k, mu, w = fit_clouds(x, k, cfg.sigma_m, cfg.em_iter)
        gain = fit_clouds(x, k + 1, cfg.sigma_m, cfg.em_iter)[0][0] - ll_k[0]
        if k == 1:
            g_sim = _chance_gain_one(n, cfg, seed)  # depends only on n: cached
        else:
            comp = (rng.random((cfg.n_sim, n))[:, :, None] > np.cumsum(w[0])[None, None, :]).sum(2)
            sim = mu[0][np.minimum(comp, k - 1)] + rng.normal(0, cfg.sigma_m, (cfg.n_sim, n))
            g_sim = (
                fit_clouds(sim, k + 1, cfg.sigma_m, cfg.em_iter)[0]
                - fit_clouds(sim, k, cfg.sigma_m, cfg.em_iter)[0]
            )
        limit = np.quantile(g_sim, cfg.chance_q)
        trace.append(dict(k=k, gain=gain, limit=limit, g_sim=g_sim))
        if gain <= limit:
            break
        k += 1
    return (k, trace) if return_trace else k


def k_cover(x, cfg: KConfig) -> int:
    from scipy.stats import norm

    lo, hi = np.quantile(x, [(1 - cfg.cover_in) / 2, (1 + cfg.cover_in) / 2])
    win = 2 * norm.ppf((1 + cfg.cover_win) / 2) * cfg.sigma_m
    return int(min(cfg.max_k, max(1, np.ceil((hi - lo) / win))))


def all_k(x, cfg: KConfig, pitch: float, seed: int) -> dict:
    s = x.std(ddof=1)
    return dict(
        midpoint=midpoint_k(s, cfg.sigma_m, pitch, cfg.max_k),
        cover=k_cover(x, cfg),
        cloud_bic=k_cloud_bic(x, cfg),
        cloud_mc=k_cloud_mc(x, cfg, seed),
        grid_bic=k_grid_bic(x, cfg, pitch),
    )


def synthetic(cfg: KConfig, n_trials: int = 40, n_per_seat: int = 35, seed: int = 0):
    """Seats in a row at pitch D (in sigma units), one-seat spread = factor x sigma."""
    rng = np.random.default_rng(seed)
    uneven = {2: (0.75, 0.25), 3: (0.5, 0.3, 0.2)}  # people per seat are rarely equal
    rows = []
    for k_true in (1, 2, 3):
        for ratio in (1.0, 1.5, 2.0, 2.5) if k_true > 1 else (1.5,):
            for factor in (0.8, 1.0, 1.25):
                for shares in ("equal", "uneven") if k_true > 1 else ("equal",):
                    pitch = ratio * cfg.sigma_m
                    p = (
                        np.full(k_true, 1 / k_true)
                        if shares == "equal"
                        else np.array(uneven[k_true])
                    )
                    n_seat = np.round(p * n_per_seat * k_true).astype(int)
                    for t in range(n_trials):
                        c = (np.arange(k_true) - (k_true - 1) / 2) * pitch
                        x = np.concatenate(
                            [
                                rng.normal(ci, factor * cfg.sigma_m, m)
                                for ci, m in zip(c, n_seat, strict=False)
                            ]
                        )
                        ks = all_k(x, cfg, pitch, seed=int(rng.integers(1 << 31)))
                        rows.append(
                            dict(
                                k_true=k_true,
                                ratio=ratio,
                                factor=factor,
                                shares=shares,
                                trial=t,
                                **ks,
                            )
                        )
        print("synthetic k =", k_true, "done", flush=True)
    return pd.DataFrame(rows)


def real(cfg: KConfig, seed: int = 0):
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    rb = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_count_final" / "routes_B.csv")
    pitch = {"counter": 1.0 * 1.12, "table": 0.6 * 1.12}  # same provisional D as 06za (B)
    rows = []
    for _, r in rb.iterrows():
        g = pts[(pts.environment == r.environment) & (pts.route == r.route)]
        x = project(g[["px", "py"]].to_numpy())
        ks = all_k(x, cfg, pitch[r.seat_type], seed)
        rows.append(
            dict(
                environment=r.environment,
                route=r.route,
                seat_type=r.seat_type,
                n=len(x),
                s=x.std(ddof=1),
                k_true=r.k_true,
                true_seats=r.true_seats,
                **ks,
            )
        )
    return pd.DataFrame(rows)


def main():
    configure_style()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = KConfig()
    re = real(cfg)
    re.to_csv(OUT / "real.csv", index=False, encoding="utf-8-sig")
    print(re[["environment", "route", "n", "s", "k_true", *METHODS]].to_string())
    for m in METHODS:
        print(m, "real correct", int((re[m] == re.k_true).sum()), "/", len(re))
    if "--real" in sys.argv:
        return
    sy = synthetic(cfg, n_trials=30)
    sy.to_csv(OUT / "synthetic.csv", index=False)
    for m in METHODS:
        sy[m + "_ok"] = sy[m] == sy.k_true
    tab = sy.groupby(["shares", "factor", "k_true", "ratio"])[[m + "_ok" for m in METHODS]].mean()
    print(tab.round(2).to_string())


if __name__ == "__main__":
    main()

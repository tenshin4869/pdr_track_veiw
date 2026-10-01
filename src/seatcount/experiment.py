"""Helpers for experiment scripts: cached PDR over the dataset and evaluation metrics.

Evaluation functions use seat/route labels and ground truth; never call them from estimation code.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from seatcount.anchors import TurnConfig, align_points, detect_turns, trajectory_pins
from seatcount.io import build_inventory, load_recording
from seatcount.layout import SEATS
from seatcount.pdr import PDRConfig, has_valid_start, run_pdr

# Bump when PDR or the cached content changes, so stale caches are rebuilt automatically.
CACHE_VERSION = 2  # 2: median gyro bias, start-validity exclusion


def pdr_cache(data_dir: Path, cache_path: Path) -> dict:
    """Run PDR (confirmed Step 2 settings) on every recording once and cache what later steps need.

    Returns {"inventory": DataFrame of usable recordings, "excluded": DataFrame of recordings
    dropped by ``has_valid_start`` (turned in place before walking), "trials": {trial_id:
    dict(steps, signals, walk_start_s, walk_end_s, end_step_index, pre_walk_rotation_rad)}};
    ``signals`` keeps only t and heading_rad.
    """
    if cache_path.exists():
        with cache_path.open("rb") as f:
            cache = pickle.load(f)
        if cache.get("version") == CACHE_VERSION:
            return cache
    inv = build_inventory(data_dir)
    trials, valid = {}, []
    for r in inv.itertuples():
        res = run_pdr(load_recording(r.path), PDRConfig())
        trials[r.trial_id] = dict(
            steps=res.steps,
            signals=res.signals[["t", "heading_rad"]],
            walk_start_s=res.walk_start_s,
            walk_end_s=res.walk_end_s,
            end_step_index=res.end_step_index,
            pre_walk_rotation_rad=res.pre_walk_rotation_rad,
        )
        valid.append(has_valid_start(res))
    valid = pd.Series(valid, index=inv.index)
    cache = {
        "version": CACHE_VERSION,
        "inventory": inv[valid].reset_index(drop=True),
        "excluded": inv[~valid].reset_index(drop=True),
        "trials": trials,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(cache, f)
    return cache


def all_turns(cache: dict, cfg: TurnConfig | None = None) -> pd.DataFrame:
    """Turns of every trajectory (walking start to endpoint), with labels for evaluation."""
    out = []
    for r in cache["inventory"].itertuples():
        tr = cache["trials"][r.trial_id]
        t = detect_turns(tr["signals"], tr["steps"], tr["walk_start_s"], tr["walk_end_s"], cfg)
        out.append(
            t.assign(
                trial_id=r.trial_id,
                environment=r.environment,
                route=r.route,
                seat=r.seat,
                order=range(len(t)),
            )
        )
    return pd.concat(out, ignore_index=True)


def aligned_trajectories(
    cache: dict, turns: pd.DataFrame, anchors: pd.DataFrame, cfg, trial_ids
) -> pd.DataFrame:
    """Steps (up to the endpoint) of each trial, raw and aligned by its anchor pins."""
    out = []
    by_trial = dict(tuple(turns.groupby("trial_id")))
    for tid in trial_ids:
        tr = cache["trials"][tid]
        st = tr["steps"].iloc[: tr["end_step_index"] + 2]
        pins = trajectory_pins(by_trial[tid], anchors) if tid in by_trial else []
        al = align_points(st.t.to_numpy(), st[["x", "y"]].to_numpy(), pins, cfg)
        out.append(
            pd.DataFrame(
                {
                    "trial_id": tid,
                    "step": range(len(st)),
                    "t": st.t,
                    "x": st.x.to_numpy(),
                    "y": st.y.to_numpy(),
                    "ax": al[:, 0],
                    "ay": al[:, 1],
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def evaluate(
    turns: pd.DataFrame, anchors: pd.DataFrame, trajs: pd.DataFrame, inv: pd.DataFrame
) -> dict:
    """Label-free and label-based metrics for one environment's anchor result."""
    seq = (
        turns.sort_values(["trial_id", "t_mid"])
        .groupby("trial_id")
        .agg(
            route=("route", "first"), s=("anchor_id", lambda s: " ".join(a for a in s if a) or "-")
        )
    )
    modal = seq.groupby("route").s.agg(lambda s: s.value_counts().index[0])
    share = seq.groupby("route").s.agg(lambda s: s.value_counts().iloc[0] / len(s))
    ends = trajs.groupby("trial_id").tail(1).merge(inv[["trial_id", "seat"]], on="trial_id")

    def spread(cx, cy):
        return (
            ends.groupby("seat")[[cx, cy]]
            .apply(lambda g: np.hypot(g[cx] - g[cx].median(), g[cy] - g[cy].median()).median())
            .median()
        )

    seats = np.array([SEATS[s] for s in ends.seat])
    # Spread alone rewards collapsing different seats onto one point; also report how well the
    # endpoints still separate seats (leave-one-out nearest seat-centroid accuracy).
    y = ends.seat.to_numpy()
    return dict(
        # label-free
        n_anchors=len(anchors),
        coverage=float((turns.anchor_id != "").mean()),
        anchor_sd=float(anchors.sd.mean()) if len(anchors) else np.nan,
        # label-based (evaluation only)
        route_consistency=float(share.mean()),
        n_route_types=int(modal.nunique()),
        end_spread_raw=float(spread("x", "y")),
        end_spread_aligned=float(spread("ax", "ay")),
        end_err_raw=float(np.median(np.hypot(*(ends[["x", "y"]].to_numpy() - seats).T))),
        end_err_aligned=float(np.median(np.hypot(*(ends[["ax", "ay"]].to_numpy() - seats).T))),
        seat_acc_raw=loo_centroid_accuracy(ends[["x", "y"]].to_numpy(), y),
        seat_acc_aligned=loo_centroid_accuracy(ends[["ax", "ay"]].to_numpy(), y),
        modal_sequences=" | ".join(f"{r}:{s}" for r, s in modal.items()),
    )


def loo_centroid_accuracy(xy: np.ndarray, y: np.ndarray) -> float:
    """Leave-one-out nearest-centroid accuracy of points ``xy`` with class labels ``y``."""
    classes = np.unique(y)
    sums = np.array([xy[y == c].sum(0) for c in classes])
    counts = np.array([(y == c).sum() for c in classes])
    own = np.searchsorted(classes, y)
    d = np.empty((len(xy), len(classes)))
    for k in range(len(classes)):
        s = np.broadcast_to(sums[k], xy.shape).copy()
        n = np.full(len(xy), counts[k], dtype=float)
        mine = own == k
        s[mine] -= xy[mine]
        n[mine] -= 1
        with np.errstate(invalid="ignore", divide="ignore"):
            d[:, k] = np.hypot(*(xy - s / n[:, None]).T)
    d[np.isnan(d)] = np.inf
    return float((classes[d.argmin(1)] == y).mean())


ROUTE_MODES = ("route8", "route9", "half")


def select_routes(inv: pd.DataFrame, mode: str, seed: int = 0) -> pd.DataFrame:
    """Choose which seat-8 route(s) enter the analysis. Routes 8 and 9 are never both used in full.

    - "route8": seat 8 only via route 8;  "route9": seat 8 only via route 9.
    - "half": per environment, N = min(#route8, #route9) seat-8 trials in total, ceil(N/2) from
      route 8 and the rest from route 9, spread evenly over subjects (random order within each
      subject, fixed ``seed``).
    """
    if mode == "route8":
        return inv[inv.route != 9].reset_index(drop=True)
    if mode == "route9":
        return inv[inv.route != 8].reset_index(drop=True)
    if mode != "half":
        raise ValueError(f"unknown route mode: {mode} (choose from {ROUTE_MODES})")
    rng = np.random.default_rng(seed)
    keep = [inv[~inv.route.isin([8, 9])]]
    for _, g in inv[inv.route.isin([8, 9])].groupby("environment"):
        n = min((g.route == 8).sum(), (g.route == 9).sum())
        for route, k in ((8, -(-n // 2)), (9, n // 2)):
            r = g[g.route == route].copy()
            r["_rand"] = rng.random(len(r))
            r["_rank"] = r.sort_values("_rand").groupby("subject").cumcount()
            keep.append(r.sort_values(["_rank", "_rand"]).head(k).drop(columns=["_rand", "_rank"]))
    return pd.concat(keep).sort_values("trial_id").reset_index(drop=True)


def cache_for_mode(cache: dict, mode: str, seed: int = 0) -> dict:
    """Shallow copy of ``cache`` whose inventory is restricted by ``select_routes``."""
    return {**cache, "inventory": select_routes(cache["inventory"], mode, seed), "route_mode": mode}

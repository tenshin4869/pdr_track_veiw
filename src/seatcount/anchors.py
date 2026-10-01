"""Turn detection and anchor-point extraction (draft §6.3).

An anchor is a place where many trajectories turn in the same direction.
Heading is CCW-positive, so a heading change > 0 is a left turn (L), < 0 a right turn (R).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from sklearn.cluster import DBSCAN


@dataclass(frozen=True)
class TurnConfig:
    # Tentative values (draft §6.3 【要確認】); to be tuned.
    smooth_hz: float = 0.7  # low-pass on heading to remove step-synchronous body sway
    rate_thr_deg_s: float = 20.0  # turning while |heading rate| exceeds this
    merge_gap_s: float = 0.3  # merge same-direction turning runs separated by less than this
    min_turn_deg: float = 30.0  # minimum total heading change of one turn


@dataclass(frozen=True)
class AnchorConfig:
    # Tentative values (draft §6.3 【要確認】: clustering method and minimum trajectories).
    eps_m: float = 0.5  # DBSCAN neighbourhood radius
    min_samples: int = 10  # DBSCAN core-point threshold
    min_trajectories: int = 20  # a cluster becomes an anchor if this many trajectories turn there


def detect_turns(
    signals: pd.DataFrame,
    steps: pd.DataFrame,
    t_start: float,
    t_end: float,
    cfg: TurnConfig | None = None,
) -> pd.DataFrame:
    """Detect turns of one trajectory between ``t_start`` and ``t_end`` (draft §6.3).

    ``signals`` needs columns t, heading_rad; ``steps`` needs t, x, y (PDR output).
    Returns one row per turn: t_start, t_end, t_mid, x, y, dtheta_rad, direction ("L"/"R").
    The turn point (x, y) is where half of the turn's heading change has been reached.
    """
    cfg = cfg or TurnConfig()
    cols = ["t_start", "t_end", "t_mid", "x", "y", "dtheta_rad", "direction"]
    t = signals["t"].to_numpy()
    fs = (len(t) - 1) / (t[-1] - t[0])
    b, a = butter(2, cfg.smooth_hz / (fs / 2))
    h = filtfilt(b, a, signals["heading_rad"].to_numpy())
    rate = np.degrees(np.gradient(h, t))
    in_walk = (t >= t_start) & (t <= t_end)

    runs = []  # (start_idx, end_idx_exclusive, sign)
    for sign in (1, -1):
        mask = (sign * rate > cfg.rate_thr_deg_s) & in_walk
        d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
        for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
            if runs and runs[-1][2] == sign and t[s] - t[runs[-1][1] - 1] < cfg.merge_gap_s:
                runs[-1] = (runs[-1][0], e, sign)
            else:
                runs.append((s, e, sign))

    rows = []
    for s, e, sign in sorted(runs):
        dtheta = h[e - 1] - h[s]
        if abs(np.degrees(dtheta)) < cfg.min_turn_deg:
            continue
        half = h[s] + dtheta / 2
        i_mid = s + int(np.argmax(sign * (h[s:e] - half) >= 0))
        t_mid = t[i_mid]
        rows.append(
            dict(
                t_start=t[s],
                t_end=t[e - 1],
                t_mid=t_mid,
                x=np.interp(t_mid, steps["t"], steps["x"]),
                y=np.interp(t_mid, steps["t"], steps["y"]),
                dtheta_rad=dtheta,
                direction="L" if sign > 0 else "R",
            )
        )
    return pd.DataFrame(rows, columns=cols)


def extract_anchors(
    turns: pd.DataFrame, cfg: AnchorConfig | None = None
) -> tuple[pd.DataFrame, np.ndarray]:
    """Cluster turn points per direction and keep clusters as anchors (draft §6.3).

    ``turns`` needs columns trial_id, x, y, direction (turns of all trajectories).
    Returns (anchors, labels): anchors has anchor_id ("R1", "L2", ...), direction, x, y
    (cluster centroid), n_turns, n_trajectories; labels gives each turn's anchor_id or "".
    Anchors are numbered per direction by distance from the origin.
    """
    cfg = cfg or AnchorConfig()
    labels = np.full(len(turns), "", dtype=object)
    found = []
    for direction in ("R", "L"):
        idx = np.flatnonzero(turns["direction"].to_numpy() == direction)
        if len(idx) == 0:
            continue
        xy = turns[["x", "y"]].to_numpy()[idx]
        cl = DBSCAN(eps=cfg.eps_m, min_samples=cfg.min_samples).fit_predict(xy)
        for c in set(cl) - {-1}:
            members = idx[cl == c]
            n_traj = turns["trial_id"].iloc[members].nunique()
            if n_traj < cfg.min_trajectories:
                continue
            cx, cy = turns[["x", "y"]].to_numpy()[members].mean(0)
            found.append(
                dict(
                    direction=direction,
                    x=cx,
                    y=cy,
                    n_turns=len(members),
                    n_trajectories=n_traj,
                    members=members,
                )
            )
    anchors = pd.DataFrame(
        found, columns=["direction", "x", "y", "n_turns", "n_trajectories", "members"]
    )
    anchors["r"] = np.hypot(anchors.x, anchors.y)
    anchors = anchors.sort_values(["direction", "r"], ignore_index=True)
    anchors["anchor_id"] = anchors.direction + (anchors.groupby("direction").cumcount() + 1).astype(
        str
    )
    for a in anchors.itertuples():
        labels[a.members] = a.anchor_id
    anchors = anchors[["anchor_id", "direction", "x", "y", "n_turns", "n_trajectories"]]
    return anchors, labels

"""Anchor passage judgment and anchor sequences (draft §6.4).

A trajectory passes an anchor when it goes through the circle of radius r around the anchor
(position condition) and its mean heading over the distance d after leaving the circle differs
from that over d before entering it in the anchor's direction (angle condition). The two
conditions are scored in [0, 1] and multiplied (draft: score instead of all-or-nothing).
Positions are corrected step by step with only the anchors already passed (same idea as the
re-anchoring of Step 3), so later anchors never help to judge earlier ones.
The distance condition of the draft is not used yet (decided 2026-10-07).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from seatcount.anchors import AnchorConfig, align_points


@dataclass(frozen=True)
class PassageConfig:
    # Tentative values (draft §6.4 【要確認】 r, d, threshold); to be tuned.
    radius_m: float = 1.0  # r: circle around the anchor
    seg_m: float = 1.0  # d: path length before entering / after leaving for the mean heading
    min_seg_m: float = 0.3  # shorter before/after segments (path start/end) -> no angle
    pos_sigma_m: float = 0.5  # position score exp(-dmin^2 / 2 sigma^2), dmin = closest approach
    angle_mid_deg: float = 30.0  # angle score 0.5 at this turn in the anchor's direction
    angle_width_deg: float = 10.0  # logistic width of the angle score
    min_score: float = 0.25  # pass if position score x angle score >= this
    resample_m: float = 0.05  # path resampling step
    # Where the before/after windows are: "circle" = before entering / after leaving the circle
    # (draft wording); "closest" = ending / starting window_gap_m before / after the path's
    # closest approach to the anchor (same as "circle" with gap = r when the path goes through
    # the centre; robust when it grazes the circle, trial 2026-10-08).
    window: str = "circle"
    window_gap_m: float = 0.5
    # Region of an anchor: "circle" = radius r around the centre (draft); "spread" = ellipse of
    # the anchor's own turn points (covariance of its Step-3 members, columns cxx, cxy, cyy),
    # inside if the Mahalanobis distance < spread_k; position score exp(-m^2 / 2). Anchors from
    # DBSCAN chains can be elongated and wide (env 1 R2: sd 1.06 m), trial 2026-10-08.
    region: str = "circle"
    spread_k: float = 2.5
    # Step-3 style conditions, to find which condition fails (ablation 2026-10-09):
    # region "cluster" = the path comes within cluster_eps_m of a member turn point of the anchor
    # (the DBSCAN footprint), position score 1 inside; angle "detected" = a detected turn of the
    # anchor's direction during the pass (+- seg_m), angle score 1 / 0. Default angle "mean" =
    # mean heading before / after (draft).
    cluster_eps_m: float = 0.5
    angle: str = "mean"
    # Pin (correction landmark) of a pass: the trajectory's own detected turn of the anchor's
    # direction (Step-3 turn point, the definition the anchors were built from) if one lies in
    # the pass +- seg_m; else the half-turn point of the path. The path-geometry point alone was
    # ~0.4 m early on average (step headings lead the step positions), trial 2026-10-08.
    pin_on_detected_turn: bool = True


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _resample(steps: pd.DataFrame, step_m: float) -> pd.DataFrame:
    """Path every ``step_m`` m along the raw step polyline: s (walked), t, x, y."""
    xy = steps[["x", "y"]].to_numpy()
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    ss = np.arange(0.0, s[-1] + 1e-9, step_m)
    t = steps["t"].to_numpy()
    return pd.DataFrame(
        {
            "s": ss,
            "t": np.interp(ss, s, t),
            "x": np.interp(ss, s, xy[:, 0]),
            "y": np.interp(ss, s, xy[:, 1]),
        }
    )


def _chord_heading(p: np.ndarray, s: np.ndarray, lo: float, hi: float, min_len: float):
    """Direction of the path from distance lo to hi (= length-weighted mean heading)."""
    lo, hi = max(lo, s[0]), min(hi, s[-1])
    if hi - lo < min_len:
        return np.nan
    a = np.array([np.interp(lo, s, p[:, 0]), np.interp(lo, s, p[:, 1])])
    b = np.array([np.interp(hi, s, p[:, 0]), np.interp(hi, s, p[:, 1])])
    return float(np.arctan2(*(b - a)[::-1]))


def _passes(
    p,
    s,
    centre,
    start,
    direction,
    cfg: PassageConfig,
    s_floor: float = 0.0,
    icov=None,
    members=None,
    t=None,
    turns=None,
) -> list[dict]:
    """Every pass through the anchor region that enters at index >= start, with scores.
    ``icov``: inverse covariance of the anchor (region "spread"); ``members``: its member turn
    points (region "cluster"); else a circle of radius r. ``t``, ``turns``: for angle
    "detected"."""
    diff = p - centre
    if cfg.region == "cluster":
        m = np.hypot(*diff.T) / cfg.pos_sigma_m  # only to pick the closest point
        inside = cKDTree(members).query(p)[0] < cfg.cluster_eps_m
    elif icov is None:
        m = np.hypot(*diff.T) / cfg.pos_sigma_m  # in units of the position-score sigma
        inside = m * cfg.pos_sigma_m < cfg.radius_m
    else:
        m = np.sqrt(np.einsum("ij,jk,ik->i", diff, icov, diff))
        inside = m < cfg.spread_k
    inside[:start] = False
    d = np.diff(np.concatenate([[0], inside.astype(int), [0]]))
    out = []
    for i0, i1 in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
        dist = np.hypot(*(p[i0:i1] - centre).T)
        k = i0 + int(np.argmin(m[i0:i1]))
        # before-window: never back past the previous anchor's turn point (s_floor), so a nearby
        # earlier turn does not leak into theta_in; at least min_seg_m long (may reach inside)
        if cfg.window == "closest":  # windows at +-gap around the closest approach
            b_hi, a_lo = s[k] - cfg.window_gap_m, s[k] + cfg.window_gap_m
        else:  # "circle" (draft): before entering / after leaving the circle
            b_hi = s[i0]
            a_lo = s[i1 - 1] if i1 < len(p) else s[k]  # ends inside: after the closest approach
        lo = max(b_hi - cfg.seg_m, s_floor)
        th_in = _chord_heading(p, s, lo, max(b_hi, lo + cfg.min_seg_m), cfg.min_seg_m)
        th_out = _chord_heading(p, s, a_lo, a_lo + cfg.seg_m, cfg.min_seg_m)
        dtheta = float(_wrap(th_out - th_in)) if np.isfinite(th_in + th_out) else np.nan
        sgn = 1.0 if direction == "L" else -1.0
        s_pos = 1.0 if cfg.region == "cluster" else float(np.exp(-0.5 * m[k] ** 2))
        s_ang = (
            0.0
            if np.isnan(dtheta)
            else float(
                1
                / (
                    1
                    + np.exp(-(sgn * np.degrees(dtheta) - cfg.angle_mid_deg) / cfg.angle_width_deg)
                )
            )
        )
        if cfg.angle == "detected":
            n = int(round(cfg.seg_m / cfg.resample_m))
            lo_t, hi_t = t[max(i0 - n, 0)], t[min(i1 + n, len(t) - 1)]
            hit_t = (
                turns is not None
                and len(turns)
                and bool(
                    (
                        (turns.direction == direction)
                        & (turns.t_mid >= lo_t)
                        & (turns.t_mid <= hi_t)
                    ).any()
                )
            )
            s_ang = 1.0 if hit_t else 0.0
        # turn point (pin): where half of dtheta has been turned inside the circle, like the
        # Step-3 turn point; closest approach if the heading never gets there
        i_turn = k
        if np.isfinite(dtheta):
            seg = np.diff(p[max(i0 - 1, 0) : i1 + 1], axis=0)
            h = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
            rel = np.unwrap(np.concatenate([[0.0], _wrap(h - th_in)]))[1:]
            hit = np.flatnonzero(sgn * rel >= sgn * dtheta / 2)
            if len(hit):
                i_turn = max(i0 - 1, 0) + int(hit[0])
        out.append(
            dict(
                i_in=int(i0),
                i_out=int(i1),
                i_turn=int(i_turn),
                dmin=float(dist.min()),
                m_min=float(m[k]),
                dtheta_rad=dtheta,
                score_pos=s_pos,
                score_angle=s_ang,
                score=s_pos * s_ang,
            )
        )
    return out


def judge_passages(
    steps: pd.DataFrame,
    anchors: pd.DataFrame,
    cfg: PassageConfig | None = None,
    align_cfg: AnchorConfig | None = None,
    turns: pd.DataFrame | None = None,
    members: dict | None = None,
):
    """Anchor passages of one trajectory, in order (draft §6.4).

    ``steps``: t, x, y of the raw PDR steps from the walking start to the endpoint.
    ``anchors``: anchor_id, direction, x, y (+ cxx, cxy, cyy for region "spread").
    Repeatedly: correct the path with the anchors passed so far, find the earliest pass
    (entering after the previous one's exit) whose score >= cfg.min_score (the same anchor not
    twice in a row), pin it at its turn point.
    ``turns``: the trajectory's detected turns (t_mid, x, y, direction; anchors.detect_turns)
    for the pins (cfg.pin_on_detected_turn) and angle "detected". ``members``: anchor_id ->
    (n, 2) member turn points (aligned) for region "cluster".
    Returns (passages DataFrame, corrected resampled path with s, t, x, y, ax, ay).
    """
    cfg = cfg or PassageConfig()
    align_cfg = align_cfg or AnchorConfig()
    path = _resample(steps, cfg.resample_m)
    t, raw, s = path.t.to_numpy(), path[["x", "y"]].to_numpy(), path.s.to_numpy()
    centres = {a.anchor_id: np.array([a.x, a.y]) for a in anchors.itertuples()}
    icovs = {
        a.anchor_id: (
            np.linalg.inv(np.array([[a.cxx, a.cxy], [a.cxy, a.cyy]]))
            if cfg.region == "spread"
            else None
        )
        for a in anchors.itertuples()
    }
    dirs = dict(zip(anchors.anchor_id, anchors.direction, strict=True))
    pins: list[tuple[float, complex, complex]] = []
    rows, start, last, s_floor = [], 0, None, 0.0
    while True:
        p = align_points(t, raw, pins, align_cfg)
        cands = []
        for aid, c in centres.items():
            if aid == last:
                continue
            mem = None if members is None else members.get(aid)
            for e in _passes(p, s, c, start, dirs[aid], cfg, s_floor, icovs[aid], mem, t, turns):
                if e["score"] >= cfg.min_score:
                    cands.append(dict(anchor_id=aid, direction=dirs[aid], **e))
        if not cands:
            break
        best = min(cands, key=lambda e: (e["i_in"], -e["score"]))
        k = best["i_turn"]
        pin_t, pin_raw = float(t[k]), complex(*raw[k])
        if cfg.pin_on_detected_turn and turns is not None and len(turns):
            n = int(round(cfg.seg_m / cfg.resample_m))
            lo, hi = t[max(best["i_in"] - n, 0)], t[min(best["i_out"] + n, len(t) - 1)]
            near = turns[
                (turns.direction == best["direction"]) & (turns.t_mid >= lo) & (turns.t_mid <= hi)
            ]
            if len(near):
                tm = near.iloc[int(np.argmin(np.abs(near.t_mid.to_numpy() - pin_t)))]
                pin_t, pin_raw = float(tm.t_mid), complex(tm.x, tm.y)
                k = max(int(np.searchsorted(t, pin_t)) - 1, 0)
        rows.append(dict(best, t=pin_t, s=float(s[k])))
        pins.append((pin_t, pin_raw, complex(*centres[best["anchor_id"]])))
        start, last, s_floor = max(best["i_out"], k + 1), best["anchor_id"], float(s[k])
        if start >= len(p):
            break
    p = align_points(t, raw, pins, align_cfg)
    cols = [
        "anchor_id",
        "direction",
        "t",
        "s",
        "dmin",
        "m_min",
        "dtheta_rad",
        "score_pos",
        "score_angle",
        "score",
    ]
    return pd.DataFrame(rows, columns=cols), path.assign(ax=p[:, 0], ay=p[:, 1])


def anchor_shapes(turns: pd.DataFrame, anchors: pd.DataFrame) -> pd.DataFrame:
    """Add the covariance (cxx, cxy, cyy) of each anchor's member turn points (aligned ax, ay
    of the Step-3 result) for region "spread"."""
    rows = []
    for a in anchors.itertuples():
        m = turns[(turns.environment == a.environment) & (turns.anchor_id == a.anchor_id)]
        c = np.cov(m[["ax", "ay"]].to_numpy().T)
        rows.append(dict(cxx=c[0, 0], cxy=c[0, 1], cyy=c[1, 1]))
    return pd.concat([anchors.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

"""Turn detection and anchor-point extraction (draft §6.3).

An anchor is a place where many trajectories turn in the same direction.
Heading is CCW-positive, so a heading change > 0 is a left turn (L), < 0 a right turn (R).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture


@dataclass(frozen=True)
class TurnConfig:
    # Tentative values (draft §6.3 【要確認】); to be tuned.
    smooth_hz: float = 0.7  # low-pass on heading to remove step-synchronous body sway
    rate_thr_deg_s: float = 20.0  # turning while |heading rate| exceeds this
    merge_gap_s: float = 0.3  # merge same-direction turning runs separated by less than this
    min_turn_deg: float = 30.0  # minimum total heading change of one turn
    # Splitting a long turning run at the valleys of the heading rate: each valley (local extreme
    # of the rate in the turn direction) is one corner (e.g. route 8: three right corners round
    # the table detected as one -250 deg turn). See docs/notes/pipeline.md.
    split_at_valleys: bool = False  # pending decision (2026-10-01); see scripts/03m
    valley_smooth_hz: float = 1.0  # weaker smoothing, so neighbouring corners give separate valleys
    valley_prominence_deg_s: float = 10.0  # a valley must stand out this much from its neighbours


@dataclass(frozen=True)
class AnchorConfig:
    # Decided with the user on 2026-10-01 (route8 data): eps 0.5 / min_samples 15 + split.
    # See docs/notes/reanchoring.md and docs/notes/anchor_split.md.
    eps_m: float = 0.5  # DBSCAN neighbourhood radius
    min_samples: int = 15  # DBSCAN core-point threshold
    min_trajectories: int = 20  # a cluster becomes an anchor if this many trajectories turn there
    # Re-anchoring (extension of draft §6.3; see docs/notes/reanchoring.md).
    transform: str = "similarity"  # "translation" or "similarity" (rotation + scale + shift)
    max_iter: int = 10
    scale_range: tuple[float, float] = (0.9, 1.1)  # clamp of per-segment scale
    max_rot_deg: float = 20.0  # clamp of per-segment rotation
    # Splitting a DBSCAN cluster that contains several real corners (see split_cluster).
    split: bool = True
    # Thresholds validated by simulation (docs/notes/anchor_split.md): 0 % false splits on
    # one-peaked clusters (normal and heavy-tailed), 100 % detection at 2.4 m separation.
    split_min_delta_bic: float = 10.0  # BIC(1 peak) - BIC(2 peaks); >10 = very strong evidence
    # minimum separation of corners to distinguish (decided 2026-10-01)
    split_min_dist_m: float = 1.0
    # Sequential (context-based) extraction, see extract_anchors_sequential (decided 2026-10-01).
    # Tolerance on the walked distance d from the previous anchor grows with d, because PDR
    # distance error accumulates: tol = max(seq_tol_min_m, seq_tol_ratio * d). 15 % = spread of d
    # measured on single-corner anchors (9-15 %). A window needs min_samples turns (density).
    seq_tol_ratio: float = 0.15
    seq_tol_min_m: float = 0.3
    # only the first turn of each direction after the previous anchor is a candidate (condition 2:
    # later turns are compared from the anchor they come after, once it exists)
    seq_first_turn_only: bool = True
    # turns that START within this many of the trajectory's own steps before the endpoint happen
    # entirely in the last step: the seating motion (turning to face the table), not a corner of
    # the route, so they are not anchor candidates. Judged at the start, not the middle, so that
    # a large turn round the table right before the seat (e.g. to seat 7) is kept.
    seq_exclude_final_steps: float = 1.0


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
    cols = [
        "t_start",
        "t_end",
        "t_mid",
        "x",
        "y",
        "s",
        "dtheta_rad",
        "direction",
        "part",
        "n_parts",
        "remain",
        "remain_start",
        "step_len",
    ]
    # walked distance along the (uncorrected) PDR path, from the start point
    s_steps = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(steps["x"]), np.diff(steps["y"])))])
    # distance left to the end of the window (the endpoint) and this trajectory's typical step
    s_stop = float(np.interp(t_end, steps["t"], s_steps))
    ds = np.diff(s_steps)
    step_len = float(np.median(ds[ds > 0])) if (ds > 0).any() else np.nan
    t = signals["t"].to_numpy()
    fs = (len(t) - 1) / (t[-1] - t[0])
    b, a = butter(2, cfg.smooth_hz / (fs / 2))
    h = filtfilt(b, a, signals["heading_rad"].to_numpy())
    rate = np.degrees(np.gradient(h, t))
    bv, av = butter(2, cfg.valley_smooth_hz / (fs / 2))
    rate_v = np.degrees(np.gradient(filtfilt(bv, av, signals["heading_rad"].to_numpy()), t))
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
        if abs(np.degrees(h[e - 1] - h[s])) < cfg.min_turn_deg:
            continue
        parts = _split_run(s, e, sign, h, rate_v, fs, cfg) if cfg.split_at_valleys else [(s, e)]
        for k, (ps, pe) in enumerate(parts):
            dtheta = h[pe - 1] - h[ps]
            half = h[ps] + dtheta / 2
            i_mid = ps + int(np.argmax(sign * (h[ps:pe] - half) >= 0))
            t_mid = t[i_mid]
            rows.append(
                dict(
                    t_start=t[ps],
                    t_end=t[pe - 1],
                    t_mid=t_mid,
                    x=np.interp(t_mid, steps["t"], steps["x"]),
                    s=np.interp(t_mid, steps["t"], s_steps),
                    remain=s_stop - np.interp(t_mid, steps["t"], s_steps),
                    remain_start=s_stop - np.interp(t[ps], steps["t"], s_steps),
                    step_len=step_len,
                    y=np.interp(t_mid, steps["t"], steps["y"]),
                    dtheta_rad=dtheta,
                    direction="L" if sign > 0 else "R",
                    part=k,
                    n_parts=len(parts),
                )
            )
    return pd.DataFrame(rows, columns=cols)


def _split_run(
    s: int, e: int, sign: int, h: np.ndarray, rate_v: np.ndarray, fs: float, cfg: TurnConfig
) -> list[tuple[int, int]]:
    """Split one turning run [s, e) at the valleys of the heading rate (one valley = one corner).

    Valleys are local extremes of the rate in the turn direction with prominence
    >= cfg.valley_prominence_deg_s (no minimum spacing is needed: with 1 Hz smoothing valleys
    closer than ~0.5 s do not appear, and a 0-0.6 s spacing gave identical results); the cut
    between two valleys is where the rate comes back the most. Parts turning less than
    cfg.min_turn_deg are merged into a neighbour.
    """
    seg = sign * rate_v[s:e]
    pk, _ = find_peaks(seg, prominence=cfg.valley_prominence_deg_s)
    if len(pk) < 2:
        return [(s, e)]
    cuts = [s + pk[i] + int(np.argmin(seg[pk[i] : pk[i + 1]])) for i in range(len(pk) - 1)]
    bounds = [s, *cuts, e]
    parts = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

    def angle(p):
        return abs(np.degrees(h[p[1] - 1] - h[p[0]]))

    while len(parts) > 1 and min(angle(p) for p in parts) < cfg.min_turn_deg:
        i = int(np.argmin([angle(p) for p in parts]))
        j = i + 1 if i + 1 < len(parts) else i - 1
        lo, hi = min(i, j), max(i, j)
        parts[lo] = (parts[lo][0], parts[hi][1])
        del parts[hi]
    return parts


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


# --- Re-anchoring: iterative anchor extraction with anchor-based alignment ---------------
# Each trajectory is corrected piecewise: between consecutive "pins" (the start point and the
# turns assigned to anchors) a similarity transform maps the raw pin positions onto the anchor
# centres. A turn's aligned position uses only the pins BEFORE it, so an assignment never
# pulls its own turn onto the anchor (no self-reinforcement).


def _segment_factor(
    raw0: complex, raw1: complex, tgt0: complex, tgt1: complex, cfg: AnchorConfig
) -> complex:
    """Complex factor a (rotation + scale) mapping raw0->raw1 onto tgt0->tgt1, clamped."""
    if cfg.transform == "translation" or abs(raw1 - raw0) < 1e-6:
        return 1.0 + 0j
    if cfg.transform != "similarity":
        raise ValueError(f"unknown transform: {cfg.transform}")
    a = (tgt1 - tgt0) / (raw1 - raw0)
    scale = float(np.clip(abs(a), *cfg.scale_range))
    rot = float(np.clip(np.angle(a), -np.radians(cfg.max_rot_deg), np.radians(cfg.max_rot_deg)))
    return scale * np.exp(1j * rot)


def align_points(
    t: np.ndarray, xy: np.ndarray, pins: list[tuple[float, complex, complex]], cfg: AnchorConfig
) -> np.ndarray:
    """Map raw points (time ``t``, positions ``xy``) with piecewise similarity transforms.

    ``pins``: time-sorted (t_k, raw_k, target_k) as complex numbers, excluding the start point
    (origin -> origin is added here). A point at time t uses the segment of the last pin
    with t_k <= t; after the last pin the last segment's rotation/scale is continued.
    """
    p = [(-np.inf, 0j, 0j), *pins]
    factors = [
        _segment_factor(p[k][1], p[k + 1][1], p[k][2], p[k + 1][2], cfg) for k in range(len(p) - 1)
    ]
    z = xy[:, 0] + 1j * xy[:, 1]
    k = np.searchsorted([q[0] for q in p], t, side="right") - 1
    out = np.empty_like(z)
    for i, ki in enumerate(k):
        a = factors[ki] if ki < len(factors) else (factors[-1] if factors else 1.0)
        out[i] = p[ki][2] + (z[i] - p[ki][1]) * a
    return np.column_stack([out.real, out.imag])


def _prefix_aligned(
    turns: pd.DataFrame, assign: np.ndarray, centers: dict[str, complex], cfg: AnchorConfig
) -> np.ndarray:
    """Aligned position of every turn, using only the anchor pins earlier in its trajectory."""
    out = np.empty((len(turns), 2))
    for _, g in turns.groupby("trial_id", sort=False):
        pins: list[tuple[float, complex, complex]] = []
        for i in g.sort_values("t_mid").index:
            r = turns.loc[i]
            out[i] = align_points(np.array([r.t_mid]), np.array([[r.x, r.y]]), pins, cfg)[0]
            if assign[i]:
                pins.append((r.t_mid, complex(r.x, r.y), centers[assign[i]]))
    return out


def split_cluster(
    xy: np.ndarray, trial_ids: np.ndarray, cfg: AnchorConfig, dtheta: np.ndarray | None = None
) -> tuple[list[np.ndarray], list[dict]]:
    """Split one cluster of turn points that may contain several real corners.

    A single corner gives a one-peaked spread of turn points (PDR error, sd ~0.3-0.45 m); two
    corners merged by DBSCAN give two peaks along the cluster's main axis. The points are
    projected on the main axis (largest variance) and a 2-component 1-D Gaussian mixture is
    fitted. The cluster is split only if all hold:
      - BIC(1 component) - BIC(2 components) >= cfg.split_min_delta_bic (two peaks explain the
        data much better, after the penalty for extra parameters),
      - the 2-D part centres are >= cfg.split_min_dist_m apart,
      - each part has >= cfg.min_trajectories trajectories.
    Parts are split again recursively. Turn angles (``dtheta``) are only logged as evidence:
    neighbouring corners usually have the same angle, so angle cannot be a requirement.
    Returns (index arrays into ``xy``, log of every test).
    """
    whole = np.arange(len(xy))
    if len(set(trial_ids)) < 2 * cfg.min_trajectories:
        return [whole], []
    centred = xy - xy.mean(0)
    axis = np.linalg.eigh(np.cov(centred.T))[1][:, -1]
    proj = (centred @ axis)[:, None]
    gm = GaussianMixture(2, n_init=5, random_state=0).fit(proj)
    delta_bic = float(GaussianMixture(1).fit(proj).bic(proj) - gm.bic(proj))
    lab = gm.predict(proj)
    parts = [whole[lab == k] for k in range(2)]
    if min(len(q) for q in parts) == 0:
        return [whole], []
    m, sd = gm.means_.ravel(), np.sqrt(gm.covariances_.ravel())
    # Ashman D: logged for reference only (not a condition; see docs/notes/anchor_split.md §6)
    ashman = float(np.sqrt(2) * abs(m[0] - m[1]) / np.sqrt(sd[0] ** 2 + sd[1] ** 2))
    centres = [xy[q].mean(0) for q in parts]
    dist = float(np.hypot(*(centres[0] - centres[1])))
    n_traj = [len(set(trial_ids[q])) for q in parts]
    ok = (
        delta_bic >= cfg.split_min_delta_bic
        and dist >= cfg.split_min_dist_m
        and min(n_traj) >= cfg.min_trajectories
    )
    log = [
        dict(
            n=len(xy),
            centre=xy.mean(0).round(2).tolist(),
            delta_bic=delta_bic,
            ashman_d=ashman,
            dist_m=dist,
            parts_n_traj=n_traj,
            parts_centre=[c.round(2).tolist() for c in centres],
            parts_median_dtheta_deg=None
            if dtheta is None
            else [float(np.degrees(np.median(dtheta[q]))) for q in parts],
            split=ok,
        )
    ]
    if not ok:
        return [whole], log
    out = []
    for q in parts:
        sub, sub_log = split_cluster(
            xy[q], trial_ids[q], cfg, None if dtheta is None else dtheta[q]
        )
        out += [q[s] for s in sub]
        log += sub_log
    return out, log


def _cluster(turns: pd.DataFrame, xy: np.ndarray, cfg: AnchorConfig):
    """DBSCAN per direction on ``xy`` (+ optional split of merged corners); one turn per
    trajectory per anchor (closest to centre). The split log is in ``anchors.attrs["split_log"]``.
    """
    labels = np.full(len(turns), "", dtype=object)
    found, split_log = [], []
    tids = turns["trial_id"].to_numpy()
    dth = turns["dtheta_rad"].to_numpy() if "dtheta_rad" in turns else None
    for direction in ("R", "L"):
        idx = np.flatnonzero(turns["direction"].to_numpy() == direction)
        if len(idx) < cfg.min_samples:
            continue
        cl = DBSCAN(eps=cfg.eps_m, min_samples=cfg.min_samples).fit_predict(xy[idx])
        groups = []
        for c in set(cl) - {-1}:
            members = idx[cl == c]
            if cfg.split:
                parts, log = split_cluster(
                    xy[members], tids[members], cfg, None if dth is None else dth[members]
                )
                split_log += [dict(direction=direction, **e) for e in log]
                groups += [members[q] for q in parts]
            else:
                groups.append(members)
        for members in groups:
            centre = xy[members].mean(0)
            d = np.hypot(*(xy[members] - centre).T)
            keep = (
                pd.DataFrame({"tid": turns["trial_id"].to_numpy()[members], "d": d})
                .sort_values("d")
                .drop_duplicates("tid")
                .index
            )
            members = members[np.sort(keep)]
            if len(members) < cfg.min_trajectories:
                continue
            found.append(dict(direction=direction, members=members))
    for f in found:
        f["x"], f["y"] = xy[f["members"]].mean(0)
        f["sd"] = float(np.sqrt(xy[f["members"]].var(0).sum()))
    anchors = pd.DataFrame(found, columns=["direction", "members", "x", "y", "sd"])
    anchors["r"] = np.hypot(anchors.x, anchors.y)
    anchors = anchors.sort_values(["direction", "r"], ignore_index=True)
    anchors["anchor_id"] = anchors.direction + (anchors.groupby("direction").cumcount() + 1).astype(
        str
    )
    for a in anchors.itertuples():
        labels[a.members] = a.anchor_id
    anchors["n_trajectories"] = anchors.members.map(len)
    anchors = anchors[["anchor_id", "direction", "x", "y", "sd", "n_trajectories"]].copy()
    anchors.attrs["split_log"] = split_log
    return anchors, labels


def extract_anchors_reanchored(turns: pd.DataFrame, cfg: AnchorConfig | None = None):
    """Iterative anchor extraction with anchor-based alignment (re-anchoring).

    ``turns`` needs trial_id, t_mid, x, y, direction. Iterates: align every turn with the
    pins before it -> cluster aligned positions -> new anchors/pins, until the assignment
    stops changing or ``cfg.max_iter`` is reached.
    Returns (anchors, turns with columns ax, ay, anchor_id, n_iter).
    """
    cfg = cfg or AnchorConfig()
    turns = turns.reset_index(drop=True)
    assign = np.full(len(turns), "", dtype=object)
    centers: dict[str, complex] = {}
    prev = None
    n_iter = 0
    for _ in range(cfg.max_iter):
        n_iter += 1
        xy = _prefix_aligned(turns, assign, centers, cfg)
        anchors, assign = _cluster(turns, xy, cfg)
        centers = {a.anchor_id: complex(a.x, a.y) for a in anchors.itertuples()}
        partition = {frozenset(np.flatnonzero(assign == a)) for a in centers}
        if partition == prev:
            break
        prev = partition
    out = turns.assign(ax=xy[:, 0], ay=xy[:, 1], anchor_id=assign, n_iter=n_iter)
    return anchors, out


def trajectory_pins(turns_of_traj: pd.DataFrame, anchors: pd.DataFrame):
    """Pins (t, raw, anchor centre) of one trajectory's anchored turns, for ``align_points``."""
    c = {a.anchor_id: complex(a.x, a.y) for a in anchors.itertuples()}
    g = turns_of_traj[turns_of_traj.anchor_id != ""].sort_values("t_mid")
    return [(r.t_mid, complex(r.x, r.y), c[r.anchor_id]) for r in g.itertuples()]


# --- Sequential (context-based) extraction ----------------------------------------------------
# An anchor is a place where, after the same previous anchor (or the entrance), turns
#   (1) in the same direction,
#   (2) at a similar walked distance d from that anchor (|d - d_c| <= max(tol_min, ratio * d_c)),
#   (3) are dense: at least cfg.min_samples of them fall in that window.
# Which turns are candidates: long turns split at rate valleys (TurnConfig), turns starting
# within the last step before the endpoint are the seating motion and excluded, and only the
# first turn of each direction after the previous anchor is a candidate.
# Anchors are found from the entrance outwards; one pass, no iteration.

ENTRANCE = "入口"


def _distance_tolerance(d: np.ndarray, cfg: AnchorConfig) -> np.ndarray:
    return np.maximum(cfg.seq_tol_min_m, cfg.seq_tol_ratio * np.abs(d))


def density_profile(d: np.ndarray, cfg: AnchorConfig, step: float = 0.05):
    """Grid of walked distances and, at each, the number of turns within the tolerance window."""
    grid = np.arange(max(0.0, d.min() - 1.0), d.max() + 1.0 + step, step)
    tol = _distance_tolerance(grid, cfg)
    counts = np.array([(np.abs(d - c) <= w).sum() for c, w in zip(grid, tol, strict=True)])
    return grid, counts


def _first_peak(d: np.ndarray, cfg: AnchorConfig) -> tuple[float, np.ndarray] | None:
    """Centre and member mask of the nearest corner along the walked distance, or None.

    A density profile is built (number of turns in the tolerance window around each distance).
    Each peak that rises at least ``min_samples`` above the valleys around it (prominence) is
    one corner. A corner takes every turn of its hump: from the deepest valley before it to the
    deepest valley after it, or out to where the density drops to zero. So the tails of a large
    corner never become separate anchors.
    """
    if len(d) < cfg.min_samples:
        return None
    grid, counts = density_profile(d, cfg)
    peaks, _ = find_peaks(np.concatenate([[0], counts, [0]]), prominence=cfg.min_samples)
    peaks = peaks - 1  # undo the zero padding (lets peaks at the grid ends be found)
    if len(peaks) == 0:
        return None
    p = peaks[0]
    # left edge: where the density is zero before the peak
    zero_left = np.flatnonzero(counts[:p] == 0)
    lo = grid[zero_left[-1]] if len(zero_left) else -np.inf
    # right edge: the deepest valley before the next peak, or where the density is zero
    if len(peaks) > 1:
        q = peaks[1]
        hi = grid[p + int(np.argmin(counts[p : q + 1]))]
    else:
        zero_right = np.flatnonzero(counts[p:] == 0)
        hi = grid[p + zero_right[0]] if len(zero_right) else np.inf
    return float(grid[p]), (d > lo) & (d <= hi)


def extract_anchors_sequential(turns: pd.DataFrame, cfg: AnchorConfig | None = None):
    """Context-based anchor extraction: direction, distance from the previous anchor, density.

    ``turns`` needs trial_id, t_mid, x, y, s (walked distance), direction; optionally
    remain_start and step_len (for the seating-motion exclusion).
    For each context (the entrance, then every new anchor), the first turn of each direction
    after it is taken from every trajectory that passed it. Per direction, the nearest corner
    (density peak along the walked distance, see _first_peak) is found; the nearer of the two
    directions becomes an anchor and its trajectories continue from it as a new context.
    Repeated until no peak is prominent enough. Anchor positions are the mean of positions
    corrected with the anchors passed before (as in re-anchoring); position is not a condition.
    Returns (anchors, turns with ax, ay, anchor_id, context, d, n_iter=1).
    """
    cfg = cfg or AnchorConfig()
    turns = turns.sort_values(["trial_id", "t_mid"]).reset_index(drop=True)
    tids = turns["trial_id"].to_numpy()
    tm = turns["t_mid"].to_numpy()
    raw = turns["x"].to_numpy() + 1j * turns["y"].to_numpy()
    sw = turns["s"].to_numpy()
    dirs = turns["direction"].to_numpy()
    if "remain_start" in turns:
        limit = cfg.seq_exclude_final_steps * turns["step_len"]
        near_end = (turns["remain_start"] < limit).to_numpy()
    else:
        near_end = np.zeros(len(turns), dtype=bool)
    assign = np.full(len(turns), "", dtype=object)
    context = np.full(len(turns), "", dtype=object)
    dist_from_ctx = np.full(len(turns), np.nan)
    pins: dict[str, list] = {tid: [] for tid in np.unique(tids)}
    found = []

    def aligned(idx: np.ndarray) -> np.ndarray:
        out = np.empty((len(idx), 2))
        for k, i in enumerate(idx):
            before = [p for p in pins[tids[i]] if p[0] < tm[i]]
            xy = np.array([[raw[i].real, raw[i].imag]])
            out[k] = align_points(np.array([tm[i]]), xy, before, cfg)[0]
        return out

    queue = [("O", {tid: (-np.inf, 0.0) for tid in pins})]
    while queue:
        ctx, active = queue.pop(0)
        while len(active) >= cfg.min_samples:
            cand = np.array(
                [
                    i
                    for i in range(len(turns))
                    if tids[i] in active
                    and tm[i] > active[tids[i]][0]
                    and not assign[i]
                    and not near_end[i]
                ],
                dtype=int,
            )
            if cfg.seq_first_turn_only and len(cand):
                first = pd.DataFrame(
                    {"tid": tids[cand], "dir": dirs[cand], "t": tm[cand], "i": cand}
                )
                cand = first.sort_values("t").drop_duplicates(["tid", "dir"]).i.to_numpy()
            if len(cand) == 0:
                break
            d = sw[cand] - np.array([active[tids[i]][1] for i in cand])
            best = None
            for direction in ("R", "L"):
                sel = dirs[cand] == direction
                peak = _first_peak(d[sel], cfg)
                if peak is not None and (best is None or peak[0] < best[0]):
                    best = (peak[0], cand[sel][peak[1]], d[sel][peak[1]], direction)
            if best is None:
                break
            centre_d, m, dm, direction = best
            pos = aligned(m)
            aid = f"#{len(found)}"
            centre = pos.mean(0)
            found.append(
                dict(
                    tmp=aid,
                    direction=direction,
                    x=centre[0],
                    y=centre[1],
                    sd=float(np.sqrt(pos.var(0).sum())),
                    n_trajectories=len(m),
                    context=ctx,
                    d_median=float(np.median(dm)),
                    d_tolerance=float(_distance_tolerance(np.array([centre_d]), cfg)[0]),
                )
            )
            assign[m], context[m], dist_from_ctx[m] = aid, ctx, dm
            nxt = {}
            for i in m:
                pins[tids[i]].append((tm[i], raw[i], complex(*centre)))
                nxt[tids[i]] = (tm[i], sw[i])
                del active[tids[i]]
            queue.append((aid, nxt))

    cols = [
        "tmp",
        "direction",
        "x",
        "y",
        "sd",
        "n_trajectories",
        "context",
        "d_median",
        "d_tolerance",
    ]
    anchors = pd.DataFrame(found, columns=cols)
    anchors["r"] = np.hypot(anchors.x, anchors.y)
    anchors = anchors.sort_values(["direction", "r"], ignore_index=True)
    anchors["anchor_id"] = anchors.direction + (anchors.groupby("direction").cumcount() + 1).astype(
        str
    )
    rename = dict(zip(anchors.tmp, anchors.anchor_id, strict=True)) | {"O": ENTRANCE, "": ""}
    anchors["context"] = anchors.context.map(rename)
    xy = aligned(np.arange(len(turns)))
    out = turns.assign(
        ax=xy[:, 0],
        ay=xy[:, 1],
        anchor_id=[rename[a] for a in assign],
        context=[rename[c] for c in context],
        d=dist_from_ctx,
        n_iter=1,
    )
    cols = [
        "anchor_id",
        "direction",
        "x",
        "y",
        "sd",
        "n_trajectories",
        "context",
        "d_median",
        "d_tolerance",
    ]
    return anchors[cols], out

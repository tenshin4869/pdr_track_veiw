"""Turn detection and anchor-point extraction (draft §6.3).

An anchor is a place where many trajectories turn in the same direction.
Heading is CCW-positive, so a heading change > 0 is a left turn (L), < 0 a right turn (R).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.cluster import DBSCAN, HDBSCAN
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
    split_at_valleys: bool = True  # adopted 2026-10-01 (comparison: scripts/03m)
    valley_smooth_hz: float = 1.0  # weaker smoothing, so neighbouring corners give separate valleys
    valley_prominence_deg_s: float = 10.0  # a valley must stand out this much from its neighbours


@dataclass(frozen=True)
class AnchorConfig:
    # Decided with the user on 2026-10-01 (route8 data): eps 0.5 / min_samples 15 + split.
    # See docs/notes/reanchoring.md and docs/notes/anchor_split.md.
    eps_m: float = 0.5  # DBSCAN neighbourhood radius
    min_samples: int = 15  # DBSCAN core-point threshold
    min_trajectories: int = 20  # a cluster becomes an anchor if this many trajectories turn there
    # Clustering algorithm: "dbscan" (adopted) or "hdbscan" (no eps; min_cluster_size =
    # min_trajectories, min_samples as above). HDBSCAN was compared and rejected by the user on
    # 2026-12-03 (scripts/03w_hdbscan_compare.py); kept only to reproduce that comparison.
    cluster_method: str = "dbscan"
    hdbscan_selection: str = "eom"  # HDBSCAN cluster_selection_method: "eom" or "leaf"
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
    # Also test the split on the distance walked to the turn (adopted 2026-10-02; comparison:
    # scripts/03r). Same three conditions, the distance condition on the walked-distance
    # difference. None = off (position only); "start" = walked from the first step (no effect,
    # earlier path differences pile up); "prev_anchor" = walked since the trajectory's previous
    # anchored turn (previous iteration's assignment; from the first step if none).
    split_walked_from: str | None = "prev_anchor"
    # "position_first" (adopted): walked distance only for clusters position cannot split;
    # "max_bic": both tested, the larger BIC difference decides (rejected: overrode a good
    # position split in env 1).
    split_walked_rule: str = "position_first"
    # Option A (adopted provisionally 2026-10-02, to be revisited; see tasks/todo.md): only
    # clusters whose position parts are >= split_min_dist_m apart go to the walked test, so a
    # compact cluster (one place) is never split by path length (env 2: 136 turns, parts only
    # 0.73 m apart, walked BIC 26.7, saved only by the 20-trajectory condition).
    # Alternative B: require the walked parts' 2-D centres >= split_min_dist_m apart.
    split_walked_only_spread: bool = True
    # Position test: 1 = points projected on the main axis, 1-D mixture (adopted); 2 = 2-D
    # mixture with full covariance on the points themselves (trial 2026-10-02, scripts/03v:
    # the main axis can merge places that differ across it).
    split_position_dims: int = 1


def detect_turns(
    signals: pd.DataFrame,
    steps: pd.DataFrame,
    t_start: float,
    t_end: float,
    cfg: TurnConfig | None = None,
) -> pd.DataFrame:
    """Detect turns of one trajectory between ``t_start`` and ``t_end`` (draft §6.3).

    ``signals`` needs columns t, heading_rad; ``steps`` needs t, x, y (PDR output).
    Returns one row per turn: t_start, t_end, t_mid, x, y, dtheta_rad, direction ("L"/"R"),
    part, n_parts, s. The turn point (x, y) is where half of the turn's heading change has been
    reached; ``s`` is the distance walked (sum of step lengths) from the first step to it.
    """
    cfg = cfg or TurnConfig()
    cols = [
        "t_start",
        "t_end",
        "t_mid",
        "x",
        "y",
        "dtheta_rad",
        "direction",
        "part",
        "n_parts",
        "s",
    ]
    t = signals["t"].to_numpy()
    fs = (len(t) - 1) / (t[-1] - t[0])
    b, a = butter(2, cfg.smooth_hz / (fs / 2))
    h = filtfilt(b, a, signals["heading_rad"].to_numpy())
    rate = np.degrees(np.gradient(h, t))
    bv, av = butter(2, cfg.valley_smooth_hz / (fs / 2))
    rate_v = np.degrees(np.gradient(filtfilt(bv, av, signals["heading_rad"].to_numpy()), t))
    in_walk = (t >= t_start) & (t <= t_end)
    walked = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(steps["x"]), np.diff(steps["y"])))])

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
                    y=np.interp(t_mid, steps["t"], steps["y"]),
                    dtheta_rad=dtheta,
                    direction="L" if sign > 0 else "R",
                    part=k,
                    n_parts=len(parts),
                    s=np.interp(t_mid, steps["t"], walked),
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


def _two_peaks(values: np.ndarray):
    """Test of one vs two Gaussian peaks on 1-D values (n,) or 2-D points (n, 2), full
    covariance: (BIC(1) - BIC(2), labels, means, sds (1-D only, else None))."""
    v = values[:, None] if values.ndim == 1 else values
    gm = GaussianMixture(2, n_init=5, random_state=0).fit(v)
    delta_bic = float(GaussianMixture(1).fit(v).bic(v) - gm.bic(v))
    if values.ndim == 1:
        return delta_bic, gm.predict(v), gm.means_.ravel(), np.sqrt(gm.covariances_.ravel())
    return delta_bic, gm.predict(v), gm.means_, None


def split_cluster(
    xy: np.ndarray,
    trial_ids: np.ndarray,
    cfg: AnchorConfig,
    dtheta: np.ndarray | None = None,
    walked: np.ndarray | None = None,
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
    If ``walked`` (distance walked to each turn) is given, the same test is also made on it, with
    the distance condition on the difference of the two peaks' mean walked distance.
    cfg.split_walked_rule "position_first": walked distance is tested only when position cannot
    split; "max_bic": both are tested and the larger BIC difference decides.
    cfg.split_walked_only_spread: walked distance is tested only if the position parts are
    >= cfg.split_min_dist_m apart (spread out, failed on BIC or count), not for compact clusters.
    cfg.split_position_dims 2: the position test fits the mixture to the 2-D points instead of
    their projection on the main axis.
    Parts are split again recursively. Turn angles (``dtheta``) are only logged as evidence:
    neighbouring corners usually have the same angle, so angle cannot be a requirement.
    Returns (index arrays into ``xy``, log of every test).
    """
    whole = np.arange(len(xy))
    if len(set(trial_ids)) < 2 * cfg.min_trajectories:
        return [whole], []
    centred = xy - xy.mean(0)
    axis = np.linalg.eigh(np.cov(centred.T))[1][:, -1]
    tests = {"position": centred if cfg.split_position_dims == 2 else centred @ axis}
    if walked is not None:
        tests["walked"] = walked
    log, best = [], None
    for name, values in tests.items():
        delta_bic, lab, m, sd = _two_peaks(values)
        parts = [whole[lab == k] for k in range(2)]
        if min(len(q) for q in parts) == 0:
            continue
        # Ashman D: logged for reference only (not a condition; see docs/notes/anchor_split.md §6)
        ashman = (
            None
            if sd is None
            else float(np.sqrt(2) * abs(m[0] - m[1]) / np.sqrt(sd[0] ** 2 + sd[1] ** 2))
        )
        centres = [xy[q].mean(0) for q in parts]
        dist_xy = float(np.hypot(*(centres[0] - centres[1])))
        dist = dist_xy if name == "position" else float(abs(m[0] - m[1]))
        n_traj = [len(set(trial_ids[q])) for q in parts]
        ok = (
            delta_bic >= cfg.split_min_delta_bic
            and dist >= cfg.split_min_dist_m
            and min(n_traj) >= cfg.min_trajectories
        )
        log.append(
            dict(
                axis=name,
                n=len(xy),
                centre=xy.mean(0).round(2).tolist(),
                delta_bic=delta_bic,
                ashman_d=ashman,
                dist_m=dist,
                dist_xy_m=dist_xy,
                parts_n_traj=n_traj,
                parts_centre=[c.round(2).tolist() for c in centres],
                parts_median_dtheta_deg=None
                if dtheta is None
                else [float(np.degrees(np.median(dtheta[q]))) for q in parts],
                split=ok,
            )
        )
        if ok and (best is None or delta_bic > best[0]):
            best = (delta_bic, parts)
        if best is not None and cfg.split_walked_rule == "position_first":
            break  # position decided; walked distance is only tried when position cannot split
        if name == "position" and cfg.split_walked_only_spread and dist < cfg.split_min_dist_m:
            break  # compact cluster (one place): do not split it by walked distance
    if best is None:
        return [whole], log
    out = []
    for q in best[1]:
        sub, sub_log = split_cluster(
            xy[q],
            trial_ids[q],
            cfg,
            None if dtheta is None else dtheta[q],
            None if walked is None else walked[q],
        )
        out += [q[s] for s in sub]
        log += sub_log
    return out, log


def _walked_since_anchor(turns: pd.DataFrame, assign: np.ndarray) -> np.ndarray:
    """Distance walked from each trajectory's previous anchored turn (or its first step)."""
    out = turns["s"].to_numpy().copy()
    order = turns.assign(_a=assign).sort_values(["trial_id", "t_mid"])
    for _, g in order.groupby("trial_id", sort=False):
        last = 0.0
        for i, s, a in zip(g.index, g["s"], g["_a"], strict=True):
            out[i] = s - last
            if a:
                last = s
    return out


def _labels(xy: np.ndarray, cfg: AnchorConfig) -> np.ndarray:
    """Cluster labels of one direction's turn points (-1 = noise), draft §6.3."""
    if cfg.cluster_method == "hdbscan":
        return HDBSCAN(
            min_cluster_size=cfg.min_trajectories,
            min_samples=cfg.min_samples,
            cluster_selection_method=cfg.hdbscan_selection,
            copy=True,
        ).fit_predict(xy)
    return DBSCAN(eps=cfg.eps_m, min_samples=cfg.min_samples).fit_predict(xy)


def _cluster(
    turns: pd.DataFrame, xy: np.ndarray, cfg: AnchorConfig, walked: np.ndarray | None = None
):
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
        cl = _labels(xy[idx], cfg)
        groups = []
        for c in set(cl) - {-1}:
            members = idx[cl == c]
            if cfg.split:
                parts, log = split_cluster(
                    xy[members],
                    tids[members],
                    cfg,
                    None if dth is None else dth[members],
                    None if walked is None else walked[members],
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
    Returns (anchors, turns with columns ax, ay, anchor_id, n_iter, walked_split).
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
        walked = None
        if cfg.split_walked_from == "start":
            walked = turns["s"].to_numpy()
        elif cfg.split_walked_from == "prev_anchor":
            walked = _walked_since_anchor(turns, assign)
        anchors, assign = _cluster(turns, xy, cfg, walked)
        centers = {a.anchor_id: complex(a.x, a.y) for a in anchors.itertuples()}
        partition = {frozenset(np.flatnonzero(assign == a)) for a in centers}
        if partition == prev:
            break
        prev = partition
    out = turns.assign(
        ax=xy[:, 0],
        ay=xy[:, 1],
        anchor_id=assign,
        n_iter=n_iter,
        walked_split=np.nan if walked is None else walked,  # used by the last split test
    )
    return anchors, out


def trajectory_pins(turns_of_traj: pd.DataFrame, anchors: pd.DataFrame):
    """Pins (t, raw, anchor centre) of one trajectory's anchored turns, for ``align_points``."""
    c = {a.anchor_id: complex(a.x, a.y) for a in anchors.itertuples()}
    g = turns_of_traj[turns_of_traj.anchor_id != ""].sort_values("t_mid")
    return [(r.t_mid, complex(r.x, r.y), c[r.anchor_id]) for r in g.itertuples()]

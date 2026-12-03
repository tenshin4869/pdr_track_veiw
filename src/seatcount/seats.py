"""Seat counting by "blocks" (exploration; the draft has not fixed this step, see §6.1/§6.7).

Idea (user, 2026-10-09; modified after looking at the data):
1. Seat point of a trajectory: its endpoint corrected with the anchors it passed EXCEPT the
   last one (the last pin pulls every turn onto the anchor centre and erases where the
   person turned, i.e. which seat).
2. Per representative route: count the peaks of the seat points along their main axis
   (1-D Gaussian mixtures k = 1..max_k, BIC) -> a "1 x k block" of seat candidates.
3. Assemble: candidates of different routes closer than merge_dist_m are the same seat
   (candidates of the same route are never merged).
4. Count the assembled seats.

Revision A + D (2026-10-09): the seats of one route do not form separate peaks (per-seat
spread 0.3-0.6 m vs seat spacing 0.7-0.9 m), so k is taken from the spread instead
(spread_counts), and only routes ending at the same last anchor may share seats (assemble with
``last_anchor``; absolute endpoints are 1-1.5 m off and different seats can overlap).
"""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from seatcount.anchors import AnchorConfig, align_points


@dataclass(frozen=True)
class SeatConfig:
    # Tentative values, to be tuned (not in the draft).
    max_k: int = 4  # most seats one route may show
    min_delta_bic: float = 10.0  # BIC(k) - BIC(k+1) needed to add a peak (as for anchors)
    min_sep_m: float = 0.5  # neighbouring peaks at least this far apart (seats 0.7-0.9 m)
    min_members: int = 10  # each peak needs this many trajectories
    merge_dist_m: float = 0.5  # candidates of different routes closer than this = one seat
    # Spread model (A): var(route) = sigma^2 + pitch^2 (k^2 - 1) / 12, sigma = the smallest
    # route spread of the environment (taken as a one-seat route). The pitch cannot be told
    # apart from k by the spread alone, so a typical seat pitch is given as a prior: ~0.75 m
    # real x ~1.2 (PDR distances are long) = 0.9 m. Tentative; sensitivity in scripts/06b.
    seat_pitch_m: float = 0.9


def seat_point(steps: pd.DataFrame, pins: list, align_cfg: AnchorConfig | None = None):
    """Endpoint corrected with all pins but the last (time-sorted (t, raw, target) pins)."""
    last = steps.iloc[[-1]]
    return align_points(
        last.t.to_numpy(), last[["x", "y"]].to_numpy(), pins[:-1], align_cfg or AnchorConfig()
    )[0]


def count_peaks(xy: np.ndarray, cfg: SeatConfig | None = None, seed: int = 0) -> dict:
    """Number of seats k of one route and their positions (draft-free, see module doc).

    Points are projected on their main axis; a mixture with k + 1 peaks replaces k peaks only
    if BIC improves by >= min_delta_bic, all peaks are >= min_sep_m apart and each has
    >= min_members points. Returns k, the axis, the 2-D seat candidates and per-k BIC.
    """
    cfg = cfg or SeatConfig()
    centre = xy.mean(0)
    axis = np.linalg.eigh(np.cov((xy - centre).T))[1][:, -1]
    proj = ((xy - centre) @ axis)[:, None]
    fits = {
        k: GaussianMixture(k, n_init=5, random_state=seed).fit(proj)
        for k in range(1, min(cfg.max_k, len(xy) // cfg.min_members) + 1)
    }
    bic = {k: float(m.bic(proj)) for k, m in fits.items()}
    best = 1
    for k in sorted(fits)[1:]:
        lab = fits[k].predict(proj)
        means = np.sort(fits[k].means_.ravel())
        ok = (
            bic[best] - bic[k] >= cfg.min_delta_bic
            and np.diff(means).min() >= cfg.min_sep_m
            and np.bincount(lab, minlength=k).min() >= cfg.min_members
        )
        if not ok:
            break
        best = k
    lab = fits[best].predict(proj)
    order = np.argsort(fits[best].means_.ravel())
    seats = np.array([xy[lab == j].mean(0) for j in order])
    return dict(
        k=best, axis=axis, centre=centre, seats=seats, bic=bic, labels=np.argsort(order)[lab]
    )


def spread_counts(points: dict, cfg: SeatConfig | None = None, sigma: float | None = None) -> dict:
    """Number of seats k of each route from the spread of its seat points (revision A).

    ``points``: route -> (n, 2) seat points of one environment. sd = spread along the route's
    main axis; sigma = min sd over the routes; k = round(sqrt(1 + 12 (sd^2 - sigma^2) /
    pitch^2)), 1..max_k. Seat candidates: k points pitch apart on the main axis around the
    mean. ``sigma``: use this instead of the min over ``points`` (e.g. when ``points`` is only
    part of the environment). Returns route -> dict(k, k_raw, sd, sigma, axis, centre, seats).
    """
    cfg = cfg or SeatConfig()
    out = {}
    for r, xy in points.items():
        centre = xy.mean(0)
        axis = np.linalg.eigh(np.cov((xy - centre).T))[1][:, -1]
        out[r] = dict(axis=axis, centre=centre, sd=float(((xy - centre) @ axis).std(ddof=1)))
    if sigma is None:
        sigma = min(v["sd"] for v in out.values())
    for v in out.values():
        k_raw = float(np.sqrt(1 + 12 * (v["sd"] ** 2 - sigma**2) / cfg.seat_pitch_m**2))
        k = int(np.clip(np.floor(k_raw + 0.5), 1, cfg.max_k))
        offs = (np.arange(k) - (k - 1) / 2) * cfg.seat_pitch_m
        v |= dict(k=k, k_raw=k_raw, sigma=sigma, seats=v["centre"] + np.outer(offs, v["axis"]))
    return out


def assemble(
    blocks: dict,
    cfg: SeatConfig | None = None,
    last_anchor: dict | None = None,
    log: list | None = None,
) -> pd.DataFrame:
    """Merge seat candidates of different routes closer than merge_dist_m (closest first,
    never two candidates of the same route into one seat). ``blocks``: route -> (k, 2) array.
    ``last_anchor``: route -> its last anchor; if given, only routes with the same last anchor
    may share a seat (revision D). ``log``: if given, every pair of candidates of different
    routes is appended in the order it was examined, as dict(route_a, peak_a, route_b, peak_b,
    dist, result) with result "merged", "same_seat" (already one seat), "same_route" (would join
    two seats of one route) or "too_far".
    Returns one row per candidate with its seat id; seat position = mean of its candidates."""
    cfg = cfg or SeatConfig()
    cand = [(r, j, p) for r, ps in blocks.items() for j, p in enumerate(ps)]
    group = list(range(len(cand)))

    def find(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    pairs = sorted(
        (float(np.hypot(*(cand[a][2] - cand[b][2]))), a, b)
        for a in range(len(cand))
        for b in range(a + 1, len(cand))
        if cand[a][0] != cand[b][0]
        and (last_anchor is None or last_anchor[cand[a][0]] == last_anchor[cand[b][0]])
    )
    for dist, a, b in pairs:
        if dist > cfg.merge_dist_m:
            result = "too_far"
        else:
            ga, gb = find(a), find(b)
            routes_a = {cand[i][0] for i in range(len(cand)) if find(i) == ga}
            routes_b = {cand[i][0] for i in range(len(cand)) if find(i) == gb}
            if ga == gb:
                result = "same_seat"
            elif routes_a & routes_b:  # would put two seats of one route together
                result = "same_route"
            else:
                group[gb] = ga
                result = "merged"
        if log is not None:
            log.append(
                dict(
                    route_a=cand[a][0],
                    peak_a=cand[a][1],
                    route_b=cand[b][0],
                    peak_b=cand[b][1],
                    dist=dist,
                    result=result,
                )
            )
        elif result == "too_far":
            break
    roots = [find(i) for i in range(len(cand))]
    ids = {r: n for n, r in enumerate(dict.fromkeys(roots))}
    df = pd.DataFrame(
        dict(
            route=[c[0] for c in cand],
            peak=[c[1] for c in cand],
            x=[c[2][0] for c in cand],
            y=[c[2][1] for c in cand],
            seat_id=[ids[r] for r in roots],
        )
    )
    pos = df.groupby("seat_id")[["x", "y"]].transform("mean")
    return df.assign(seat_x=pos.x, seat_y=pos.y)


def assemble_hands(res: dict, share_dist_m, cfg: SeatConfig | None = None) -> pd.DataFrame:
    """Join blocks end to end like hands (user's idea, 2026-10-09): two blocks of different
    routes share ONE seat when an end candidate of each is within share_dist_m. For blocks
    of >= 2 seats the rest of each block must point away from the shared seat in opposite
    directions (left hand / right hand); a 1-seat block is both ends. Each end is shared at
    most once; two seats of one route are never joined. Full overlap is not handled yet.
    ``share_dist_m``: one distance for all, or route -> distance (e.g. by seat type,
    ``hand_share_distances``; a pair of routes uses the smaller of its two distances), or a
    function (route_a, route_b) -> distance (``pair_share_distance``).
    ``res``: route -> dict(seats=(k, 2) ordered along the axis) (spread_counts).
    Returns one row per candidate with its seat id (same format as ``assemble``)."""

    def share(ra, rb):
        if callable(share_dist_m):
            return share_dist_m(ra, rb)
        if isinstance(share_dist_m, dict):
            return min(share_dist_m[ra], share_dist_m[rb])
        return share_dist_m

    cand = [(r, j, v["seats"][j]) for r, v in res.items() for j in range(len(v["seats"]))]
    index = {(r, j): i for i, (r, j, _) in enumerate(cand)}
    group = list(range(len(cand)))

    def find(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    def inward(r, j):
        s = res[r]["seats"]
        if len(s) < 2:
            return None
        d = s[1] - s[0] if j == 0 else s[-2] - s[-1]
        return d / np.linalg.norm(d)

    ends = [(r, j) for r, v in res.items() for j in sorted({0, len(v["seats"]) - 1})]
    pairs = []
    for a in range(len(ends)):
        for b in range(a + 1, len(ends)):
            (ra, ja), (rb, jb) = ends[a], ends[b]
            if ra == rb:
                continue
            dist = float(np.hypot(*(res[ra]["seats"][ja] - res[rb]["seats"][jb])))
            if dist > share(ra, rb):
                continue
            ua, ub = inward(ra, ja), inward(rb, jb)
            if ua is not None and ub is not None and float(ua @ ub) >= 0:
                continue  # both blocks extend to the same side: not hand to hand
            pairs.append((dist, (ra, ja), (rb, jb)))
    used = set()
    for _, ea, eb in sorted(pairs):
        if ea in used or eb in used:
            continue
        ga, gb = find(index[ea]), find(index[eb])
        routes_a = {cand[i][0] for i in range(len(cand)) if find(i) == ga}
        routes_b = {cand[i][0] for i in range(len(cand)) if find(i) == gb}
        if ga == gb or routes_a & routes_b:
            continue
        group[gb] = ga
        used |= {ea, eb}
    roots = [find(i) for i in range(len(cand))]
    ids = {r: n for n, r in enumerate(dict.fromkeys(roots))}
    df = pd.DataFrame(
        dict(
            route=[c[0] for c in cand],
            peak=[c[1] for c in cand],
            x=[c[2][0] for c in cand],
            y=[c[2][1] for c in cand],
            seat_id=[ids[r] for r in roots],
        )
    )
    pos = df.groupby("seat_id")[["x", "y"]].transform("mean")
    return df.assign(seat_x=pos.x, seat_y=pos.y)


# --- Seat type (requirements S2-S4, docs/notes/seat_estimation_requirements.md) ---------------


@dataclass(frozen=True)
class SeatTypeConfig:
    # Unitless ratios and an angle, so the same values can be used in any store (principle P2).
    # Distances are measured with the two blocks' own size s1 + s2 (s = 1 sd along the line
    # joining the two blocks) as the ruler. Meaning and reasons: docs/notes/seat_type_thresholds.md.
    # Tentative (requirements D3), to be confirmed on stores with other layouts.
    crowd_ratio: float = 1.0  # < 1: the +-1 sd ranges overlap -> same place ("crowded");
    # changed from 0.5 on 2026-10-15 (0.5 had no geometric meaning and sat at the data's edge)
    row_ratio: float = 2.0  # < 2: the +-2 sd ranges (~95 % of points) touch -> neighbours
    row_angle_deg: float = 30.0  # neighbours are "in a row" if both blocks point along the link


def describe_blocks(points: dict) -> pd.DataFrame:
    """S2: per route, its block without using the seat pitch: representative point (mean),
    main axis, spread along it (s) and across it (w), number of points.
    ``points``: route -> (n, 2) seat points."""
    rows = []
    for r, xy in points.items():
        c = xy.mean(0)
        evals, evecs = np.linalg.eigh(np.cov((xy - c).T))
        u = evecs[:, -1]
        rows.append(
            dict(
                route=r,
                cx=c[0],
                cy=c[1],
                ux=u[0],
                uy=u[1],
                s=float(np.sqrt(evals[-1])),
                w=float(np.sqrt(evals[0])),
                n=len(xy),
            )
        )
    return pd.DataFrame(rows)


def _axis_angle(u, v) -> float:
    """Angle [deg] between two undirected directions (0-90)."""
    return float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(u, v)))))))


def spread_along(block, v) -> float:
    """sd of a block's points projected on the unit direction ``v``:
    sqrt(s^2 cos^2 + w^2 sin^2) of the angle to the main axis (s along it, w across)."""
    c = abs(float(np.dot(v, (block.ux, block.uy))))
    return float(np.sqrt(block.s**2 * c**2 + block.w**2 * (1.0 - c**2)))


def block_relations(blocks: pd.DataFrame, cfg: SeatTypeConfig | None = None) -> pd.DataFrame:
    """S3: relation of every pair of routes: "crowded" (ratio d/(s1+s2) < crowd_ratio),
    "row" (not crowded, ratio < row_ratio and the link between the two representative points
    is within row_angle_deg of both blocks' axes) or "separate".
    s1, s2 = sd of each block along the link (``spread_along``), so the ratio is the distance
    in the direction the two blocks face each other (changed from the main-axis sd on
    2026-10-23: the main-axis sd overstates the overlap of blocks lying across the link)."""
    cfg = cfg or SeatTypeConfig()
    b = blocks.reset_index(drop=True)
    rows = []
    for i in range(len(b)):
        for j in range(i + 1, len(b)):
            p, q = b.loc[i], b.loc[j]
            link = np.array([q.cx - p.cx, q.cy - p.cy])
            d = float(np.hypot(*link))
            link = link / max(d, 1e-9)
            ratio = d / (spread_along(p, link) + spread_along(q, link))
            angle = max(_axis_angle(link, (p.ux, p.uy)), _axis_angle(link, (q.ux, q.uy)))
            if ratio < cfg.crowd_ratio:
                rel = "crowded"
            elif ratio < cfg.row_ratio and angle < cfg.row_angle_deg:
                rel = "row"
            else:
                rel = "separate"
            rows.append(
                dict(
                    route_a=p.route,
                    route_b=q.route,
                    d=d,
                    ratio=ratio,
                    angle_deg=angle,
                    relation=rel,
                )
            )
    return pd.DataFrame(rows, columns=["route_a", "route_b", "d", "ratio", "angle_deg", "relation"])


def furniture_groups(blocks: pd.DataFrame, relations: pd.DataFrame) -> pd.DataFrame:
    """S4: furniture candidates = routes connected by "crowded" or "row" relations; seat type
    "table" if the group has a crowded relation, else "counter" (a single route is a row of
    seats: counter, requirements D4). Returns route -> group, seat_type."""
    routes = list(blocks.route)
    parent = {r: r for r in routes}

    def find(r):
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        return r

    linked = relations[relations.relation != "separate"]
    for a, b in zip(linked.route_a, linked.route_b, strict=True):
        parent[find(b)] = find(a)
    roots = {r: find(r) for r in routes}
    ids = {root: n for n, root in enumerate(dict.fromkeys(roots.values()))}
    crowded = relations[relations.relation == "crowded"]
    has_crowd = {roots[a] for a in crowded.route_a} | {roots[b] for b in crowded.route_b}
    return pd.DataFrame(
        dict(
            route=routes,
            group=[ids[roots[r]] for r in routes],
            seat_type=["table" if roots[r] in has_crowd else "counter" for r in routes],
        )
    )


# --- Seat count by seat type (requirements S5-S7) ---------------------------------------------


@dataclass(frozen=True)
class SeatCountConfig:
    # User decision (2026-10-16): seats may be shared at tables too, and the distance under which
    # two seat candidates of different routes are the same seat depends on the seat type and is
    # measured with the environment's own ruler: share distance = share_factor[type] x unit,
    # unit = sigma (PDR error of the environment, sigma-a) or the seat pitch of the type.
    # All values tentative (requirements D2/D5); sensitivity in scripts/06p_seat_count.py.
    pitch_m: dict = field(
        default_factory=lambda: {"counter": 0.9, "table": 0.9}
    )  # prior seat pitch per type (unchanged from SeatConfig.seat_pitch_m, not tuned)
    share_unit: str = "sigma"  # "sigma" or "pitch"
    share_factor: dict = field(
        default_factory=lambda: {"counter": 2.0, "table": 1.0}
    )  # counter: same seat ~1.7 sigma, neighbours >= 2.5 sigma in the data; table: no example
    max_k: int = 4


def share_distance(seat_type: str, sigma: float, cfg: SeatCountConfig | None = None) -> float:
    """Distance [m] under which two candidates of different routes are one seat (S7)."""
    cfg = cfg or SeatCountConfig()
    unit = {"sigma": sigma, "pitch": cfg.pitch_m[seat_type]}[cfg.share_unit]
    return cfg.share_factor[seat_type] * unit


def count_seats(
    points: dict, groups: pd.DataFrame, cfg: SeatCountConfig | None = None, log: list | None = None
) -> pd.DataFrame:
    """S5-S7: seats per furniture. ``points``: route -> (n, 2) seat points of ONE environment;
    ``groups``: route, group, seat_type (furniture_groups). sigma = smallest route spread of the
    environment (sigma-a); k of each route from its spread with the pitch of its seat type;
    candidates are merged only within one furniture, closest first, under the type's share
    distance, never two of one route (assemble): fully overlapping blocks share all their
    seats, partly overlapping ones one end seat, separate ones none.
    Returns one row per candidate: route, group, seat_type, k, peak, x, y, seat_id (unique in
    the environment), seat_x, seat_y. ``log``: if given, receives the examined pairs (assemble)
    with group, seat_type and share_m."""
    cfg = cfg or SeatCountConfig()
    res = spread_counts(points, SeatConfig(max_k=cfg.max_k))
    sigma = next(iter(res.values()))["sigma"]
    parts, next_id = [], 0
    for gid, m in groups.groupby("group"):
        t = m.seat_type.iloc[0]
        sub = {r: points[r] for r in m.route}
        base = SeatConfig(max_k=cfg.max_k, seat_pitch_m=cfg.pitch_m[t])
        r = spread_counts(sub, base, sigma=sigma)
        share = share_distance(t, sigma, cfg)
        steps = []
        out = assemble(
            {k: v["seats"] for k, v in r.items()}, replace(base, merge_dist_m=share), log=steps
        )
        if log is not None:
            log += [s | dict(group=gid, seat_type=t, share_m=share) for s in steps]
        out = out.assign(
            group=gid,
            seat_type=t,
            k=out.route.map({k: v["k"] for k, v in r.items()}),
            seat_id=out.seat_id + next_id,
        )
        next_id = int(out.seat_id.max()) + 1
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


@dataclass(frozen=True)
class HandShareConfig:
    # User decision (2026-10-16): keep the hand-to-hand joining of scripts/06e and change only
    # its share distance (was 1.0 m for all). Set from reasoning, not from the data
    # (docs/notes/hand_share_threshold.md): two end candidates that meet are either the same
    # seat (expected distance 0) or neighbouring seats (expected distance = pitch of the type),
    # seen through the same PDR error, so the boundary with the fewest errors is the midpoint:
    # share distance = share_ratio x pitch_m[type].
    share_ratio: float = 0.5  # midpoint between "same seat" and "neighbour seat"
    # Distance between neighbouring seats of each type in PDR coordinates (counter: along the
    # row; table: the smaller of side-by-side and across). Reference values set by the user
    # (2026-10-16, requirements D2): counter 1.0 m (kept wide), table 0.5 m.
    pitch_m: dict = field(default_factory=lambda: {"counter": 1.0, "table": 0.5})


def hand_share_distances(seat_types: dict, cfg: HandShareConfig | None = None) -> dict:
    """Share distance [m] of each route for ``assemble_hands``: share_ratio x pitch of its seat
    type. ``seat_types``: route -> "counter" / "table" (furniture_groups)."""
    cfg = cfg or HandShareConfig()
    return {r: cfg.share_ratio * cfg.pitch_m[t] for r, t in seat_types.items()}


def pair_share_distance(
    seat_types: dict,
    displacement: dict,
    overshoot_ratio: float,
    cfg: HandShareConfig | None = None,
):
    """Share distance of a PAIR of routes with a systematic offset (user, 2026-10-16):
    the same seat reached by two routes is seen shifted by b, because each route's seat points
    overshoot along the way walked since its last correction; b = overshoot_ratio x |D_a - D_b|,
    D = mean displacement of the route's seat points from the last pin used to correct them.
    The "same seat" case is then centred on b instead of 0, so the midpoint becomes
    share_ratio x (b + pitch), pitch = the smaller of the two types' pitches. With
    overshoot_ratio = 0 this equals ``hand_share_distances``. Returns f(route_a, route_b)."""
    cfg = cfg or HandShareConfig()

    def f(ra, rb):
        b = overshoot_ratio * float(np.hypot(*(np.asarray(displacement[ra]) - displacement[rb])))
        pitch = min(cfg.pitch_m[seat_types[ra]], cfg.pitch_m[seat_types[rb]])
        return cfg.share_ratio * (b + pitch)

    return f


# --- Seat count k by the midpoint thresholds (requirements S4, 2026-11-06) --------------------


def expected_spread(k, sigma: float, pitch: float):
    """Expected spread of a route with k seats, equal people per seat, seat pitch ``pitch``
    and one-seat spread ``sigma``: s_k = sqrt(sigma^2 + pitch^2 (k^2 - 1) / 12)."""
    k = np.asarray(k, dtype=float)
    return np.sqrt(sigma**2 + pitch**2 * (k**2 - 1) / 12)


def midpoint_k(s: float, sigma: float, pitch: float, max_k: int) -> int:
    """k in 1..max_k whose expected spread is nearest to the measured spread s, i.e. the
    boundary between k and k + 1 is (s_k + s_{k+1}) / 2 (requirements 2026-11-06)."""
    ks = np.arange(1, max_k + 1)
    return int(ks[np.argmin(np.abs(expected_spread(ks, sigma, pitch) - s))])


def block_candidates(centre, axis, k: int, pitch: float) -> np.ndarray:
    """k seat candidates on the main axis, ``pitch`` apart, centred on the block's mean
    (ordered along ``axis``), as used by ``assemble_hands``."""
    offs = (np.arange(k) - (k - 1) / 2) * pitch
    return np.asarray(centre) + np.outer(offs, axis)


# --- Seat count k by evenly spaced clouds (user decision 2026-11-19) -------------------------


def fit_grid_clouds(x, k: int, sigma: float, pitch: float, n_iter: int = 300, tol: float = 1e-9):
    """Fit k one-seat clouds N(c_j, sigma^2) on an evenly spaced row (c_j = c + offset_j,
    offsets ``pitch`` apart, centred) to the 1-D main-axis coordinates ``x`` by EM.

    Only the row position c and the shares w_j (people per seat) are free; the cloud width
    (one-seat calibration) and the pitch are given. Returns (log-likelihood, centres (k,),
    shares (k,)), centres ordered like the offsets. Beyond draft §6 (requirements S4).
    """
    from scipy.special import logsumexp

    x = np.asarray(x, dtype=float)
    n = len(x)
    off = (np.arange(k) - (k - 1) / 2) * pitch
    c, w = x.mean(), np.full(k, 1.0 / k)

    def loglik(c, w):
        lp = np.log(np.maximum(w, 1e-300))[None, :] - (x[:, None] - c - off) ** 2 / (2 * sigma**2)
        return lp, logsumexp(lp, axis=1).sum() - n * np.log(sigma * np.sqrt(2 * np.pi))

    lp, ll = loglik(c, w)
    for _ in range(n_iter if k > 1 else 0):
        r = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
        w = r.mean(0)
        c = float((r * (x[:, None] - off)).sum() / n)
        lp, ll_new = loglik(c, w)
        if ll_new - ll < tol:
            ll = ll_new
            break
        ll = ll_new
    return ll, c + off, w


def grid_k(x, sigma: float, pitch: float, max_k: int) -> dict:
    """Seat count of one route from its main-axis coordinates ``x``: the k in 1..max_k whose
    evenly spaced clouds (``fit_grid_clouds``) give the lowest BIC = -2 logL + k ln n
    (free values: row position + k - 1 shares). User decision 2026-11-19, replacing
    ``midpoint_k``; no equal-share assumption. Returns dict(k, centres, shares, bic)."""
    x = np.asarray(x, dtype=float)
    fits = [fit_grid_clouds(x, k, sigma, pitch) for k in range(1, max_k + 1)]
    bic = np.array([-2 * ll + k * np.log(len(x)) for k, (ll, _, _) in enumerate(fits, 1)])
    best = int(np.argmin(bic))
    _, centres, shares = fits[best]
    return dict(k=best + 1, centres=centres, shares=shares, bic=bic)

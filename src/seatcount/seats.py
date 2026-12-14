"""Seat count from the seat points of each representative route (beyond draft §6; adopted
2026-11-19, overview: docs/notes/research_overview.md §5).

1. Seat point of a trajectory: its endpoint corrected with the anchors it passed EXCEPT the
   last one (the last pin pulls every turn onto the anchor centre and erases which seat).
2. Block = the seat points of one representative route: mean, main axis, spread s.
3. Seat type: relations between blocks (crowded -> table, in a row -> counter).
4. Seats k of each block: evenly spaced one-seat clouds (width sigma, pitch of the seat type),
   k by BIC (``grid_k``).
5. Blocks of two routes facing each other share one end seat (``assemble_hands``);
   seats = sum k - shares.
Earlier trials (peak counting, k from the spread midpoint, per-type share distances) were
removed on 2026-12-03; they are in git history (commit f488316).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from seatcount.anchors import AnchorConfig, align_points


def seat_point(steps: pd.DataFrame, pins: list, align_cfg: AnchorConfig | None = None):
    """Endpoint corrected with all pins but the last (time-sorted (t, raw, target) pins)."""
    last = steps.iloc[[-1]]
    return align_points(
        last.t.to_numpy(), last[["x", "y"]].to_numpy(), pins[:-1], align_cfg or AnchorConfig()
    )[0]


def assemble_hands(res: dict, share_dist_m) -> pd.DataFrame:
    """Join blocks end to end like hands (user's idea, 2026-10-09): two blocks of different
    routes share ONE seat when an end candidate of each is within share_dist_m. For blocks
    of >= 2 seats the rest of each block must point away from the shared seat in opposite
    directions (left hand / right hand); a 1-seat block is both ends. Each end is shared at
    most once; two seats of one route are never joined. Full overlap is not handled yet.
    ``share_dist_m``: one distance for all, or route -> distance (a pair of routes uses the
    smaller of its two distances), or a function (route_a, route_b) -> distance (adopted:
    0.5 x the smaller seat pitch of the two routes' seat types, scripts/06za_seat_count.py).
    ``res``: route -> dict(seats=(k, 2) ordered along the axis) (``block_candidates``).
    Returns one row per candidate: route, peak, x, y, seat_id, seat_x, seat_y."""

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


# --- Seat type (blocks and their relations) ----------------------------------------------------


@dataclass(frozen=True)
class SeatTypeConfig:
    # Unitless ratios and an angle, so the same values can be used in any store (principle P2).
    # Distances are measured with the two blocks' own size s1 + s2 (s = 1 sd along the line
    # joining the two blocks) as the ruler. Meaning and reasons: docs/notes/seat_type_thresholds.md.
    # Tentative, to be confirmed on stores with other layouts.
    crowd_ratio: float = 1.0  # < 1: the +-1 sd ranges overlap -> same place ("crowded");
    # changed from 0.5 on 2026-10-15 (0.5 had no geometric meaning and sat at the data's edge)
    row_ratio: float = 2.0  # < 2: the +-2 sd ranges (~95 % of points) touch -> neighbours
    row_angle_deg: float = 30.0  # neighbours are "in a row" if both blocks point along the link


def describe_blocks(points: dict) -> pd.DataFrame:
    """Per route, its block without using the seat pitch: representative point (mean),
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
    """Relation of every pair of routes: "crowded" (ratio d/(s1+s2) < crowd_ratio),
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
    """Furniture candidates = routes connected by "crowded" or "row" relations; seat type
    "table" if the group has a crowded relation, else "counter" (a single route is a row of
    seats: counter). Returns route -> group, seat_type."""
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
    shares (k,)), centres ordered like the offsets. Beyond draft §6.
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
    (free values: row position + k - 1 shares). User decision 2026-11-19; no equal-share
    assumption. Returns dict(k, centres, shares, bic)."""
    x = np.asarray(x, dtype=float)
    fits = [fit_grid_clouds(x, k, sigma, pitch) for k in range(1, max_k + 1)]
    bic = np.array([-2 * ll + k * np.log(len(x)) for k, (ll, _, _) in enumerate(fits, 1)])
    best = int(np.argmin(bic))
    _, centres, shares = fits[best]
    return dict(k=best + 1, centres=centres, shares=shares, bic=bic)

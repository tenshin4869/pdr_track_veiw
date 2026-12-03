"""Step 6y: one-seat sd sigma by plan B (calibration + reasoning), and the seat count it gives.

sigma^2 = sigma_PDR^2 + sigma_stop^2 per representative route:
- sigma_PDR (calibration.pdr_sigma): from the walk not corrected by anchors, L = walked distance
  from the last pin used for the seat point (the second-to-last anchor; walk start if only one)
  to the endpoint, d = walked distance after the last turn; mean of sigma_PDR^2 over the route.
- sigma_stop (calibration.stop_sigma): the person stops anywhere in front of the seat ->
  uniform over one seat pitch: pitch / sqrt(12), pitch = seat-type pitch x 1.09 (PDR length).
Seat type from the seat-type step (furniture_groups). Then, as a check: k = the k whose
expected spread s_k = sqrt(sigma^2 + pitch^2 (k^2 - 1) / 12) is nearest to the route's main-axis
sd (midpoint thresholds); duplicates = same furniture, both k >= 2, nearest end seats
(c +- (k-1) pitch / 2 along the main axis) closer than sigma1 + sigma2; count = sum k - dups.
Labels (true seats with >= 10 trajectories) for evaluation only.
Usage: uv run python scripts/06y_sigma_b.py
Needs outputs/06_seats/seat_points.csv, outputs/05_classify/seq3/classification.csv,
  outputs/03_anchors/route8/turns.csv.
Output (git-ignored): outputs/06_seats/sigma_b/{routes.csv, trajectories.csv}
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from seatcount.calibration import pdr_sigma, stop_sigma
from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.seats import HandShareConfig, block_relations, describe_blocks, furniture_groups

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
OUT = ROOT / "outputs" / "06_seats" / "sigma_b"
PDR_STRETCH = 1.09  # PDR length / true length (calibration, scripts/07_pdr_error.py)
MAX_K = 4


def walk_lengths(pts: pd.DataFrame) -> pd.DataFrame:
    """L (from the last pin used) and d (after the last turn) of every seat point."""
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    turns = pd.read_csv(
        ROOT / "outputs" / "03_anchors" / "route8" / "turns.csv", keep_default_na=False
    )
    rows = []
    for tid in pts.trial_id:
        tr = cache["trials"][tid]
        steps = tr["steps"].iloc[: tr["end_step_index"] + 2]
        total = float(steps.length_m.sum())
        t_end = float(steps.t.iloc[-1])
        g = turns[(turns.trial_id == tid) & (turns.t_mid <= t_end)].sort_values("t_mid")
        pinned = g[g.anchor_id != ""]
        start = float(pinned.s.iloc[-2]) if len(pinned) > 1 else 0.0
        last_turn = float(g.s.iloc[-1]) if len(g) else 0.0
        rows.append(dict(trial_id=tid, L=total - start, d=total - last_turn))
    return pd.DataFrame(rows)


def end_seats(r: dict) -> list:
    """The two end seats of a route with k >= 2: centre +- (k - 1) pitch / 2 along the axis."""
    return [r["c"] + g * (r["k"] - 1) * r["pitch"] / 2 * r["u"] for g in (1, -1)]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    pts = pts.merge(walk_lengths(pts), on="trial_id")
    pts["sigma_pdr"] = pdr_sigma(pts.L, pts.d)
    pts.to_csv(OUT / "trajectories.csv", index=False, encoding="utf-8-sig")
    pitch_true = HandShareConfig().pitch_m  # counter 1.0 m, table 0.5 m (tentative)

    out = []
    for env, g in pts.groupby("environment"):
        routes = sorted(g.route.unique())
        b = describe_blocks({r: g[g.route == r][["px", "py"]].to_numpy() for r in routes})
        grp = furniture_groups(b, block_relations(b)).set_index("route")
        rows = {}
        for e in b.itertuples():
            m = g[g.route == e.route]
            typ = grp.seat_type[e.route]
            pitch = pitch_true[typ] * PDR_STRETCH
            s_pdr = float(np.sqrt((m.sigma_pdr**2).mean()))
            s_stop = float(stop_sigma(pitch))
            sigma = float(np.hypot(s_pdr, s_stop))
            ks = np.arange(1, MAX_K + 1)
            expect = np.sqrt(sigma**2 + pitch**2 * (ks**2 - 1) / 12)
            k = int(ks[np.argmin(np.abs(expect - e.s))])
            vc = m.seat.value_counts()
            rows[e.route] = dict(
                environment=env,
                route=e.route,
                seat_type=typ,
                group=grp.group[e.route],
                n=len(m),
                L_median=float(m.L.median()),
                d_median=float(m.d.median()),
                sigma_pdr=s_pdr,
                sigma_stop=s_stop,
                sigma=sigma,
                s=e.s,
                k=k,
                k_true=int((vc >= 10).sum()),
                seats_true=",".join(str(q) for q in sorted(vc.index[vc >= 10])),
                c=np.array([e.cx, e.cy]),
                u=np.array([e.ux, e.uy]),
                pitch=pitch,
            )
        dups = []
        for ra, rb in itertools.combinations(rows, 2):
            a, c = rows[ra], rows[rb]
            if a["group"] != c["group"] or a["k"] < 2 or c["k"] < 2:
                continue
            e_min = min(np.linalg.norm(p - q) for p in end_seats(a) for q in end_seats(c))
            ratio = e_min / (a["sigma"] + c["sigma"])
            dups.append((ra, rb, e_min, ratio, ratio < 1))
        n_dup = sum(x[4] for x in dups)
        total = sum(r["k"] for r in rows.values()) - n_dup
        print(f"--- environment {env}: seats = {total} (true 8), duplicates = {n_dup}")
        for ra, rb, e_min, ratio, dup in dups:
            print(
                f"  pair {ra} / {rb}: end distance {e_min:.2f} m, ratio {ratio:.2f}"
                f" -> {'dup' if dup else 'no'}"
            )
        for r in rows.values():
            out.append({k: v for k, v in r.items() if k not in ("c", "u")})
    d = pd.DataFrame(out)
    d.to_csv(OUT / "routes.csv", index=False, encoding="utf-8-sig")
    cols = [
        "environment",
        "route",
        "seat_type",
        "L_median",
        "d_median",
        "sigma_pdr",
        "sigma_stop",
        "sigma",
        "s",
        "k",
        "k_true",
    ]
    print(d[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()

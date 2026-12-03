"""Step 6u: share distance with the systematic offset b between routes (user, 2026-10-16).

The same seat reached by two routes is seen shifted, because each route's seat points
overshoot along the way walked since the last pin used to correct them. Label-free estimate:
b = eps x |D_a - D_b|, D = mean displacement of a route's seat points from that pin,
eps = 1 - 1/1.2 (the uncalibrated step model makes distances ~1.2 times too long,
docs/notes/pipeline.md). Share distance of the pair = (b + pitch) / 2 (seatcount.seats.
pair_share_distance); everything else as in scripts/06e.
Check (labels for evaluation only): the true offset of each (route, seat) = mean seat point -
true seat, against eps x D, and the one true shared seat (environment 1, seat 2).
Usage: uv run python scripts/06u_overshoot_share.py
Needs outputs/06_seats/seat_points.csv with lx, ly (scripts/06_seats.py).
Outputs (git-ignored): outputs/06_seats/overshoot/{check.png, summary.png, pairs.csv}
"""

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import SEATS, configure_style, draw_layout
from seatcount.seats import HandShareConfig, pair_share_distance

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "overshoot"
EPS = 1 - 1 / 1.2  # prior: PDR distances ~1.2 times too long (not fitted to this data)
ROUTE_COLS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#882255"]

_spec = importlib.util.spec_from_file_location("summ", ROOT / "scripts" / "06e_seat_summary.py")
summ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(summ)


def displacement(g: pd.DataFrame) -> dict:
    """Route -> mean displacement of its seat points from the last pin used (label-free)."""
    d = g.assign(dx=g.px - g.lx, dy=g.py - g.ly)
    return {r: m[["dx", "dy"]].mean().to_numpy() for r, m in d.groupby("route")}


def check_figure(pts: pd.DataFrame) -> pd.DataFrame:
    """Per (route, seat) with >= 10 trajectories: true offset vs eps x displacement."""
    rows = []
    for (env, r, s), m in pts.groupby(["environment", "route", "seat"]):
        if len(m) < 10:
            continue
        c = m[["px", "py"]].mean().to_numpy()
        dvec = (m[["px", "py"]].to_numpy() - m[["lx", "ly"]].to_numpy()).mean(0)
        rows.append(
            dict(
                environment=env,
                route=r,
                seat=s,
                cx=c[0],
                cy=c[1],
                dx=dvec[0],
                dy=dvec[1],
                ox=c[0] - SEATS[s][0],
                oy=c[1] - SEATS[s][1],
            )
        )
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(22, 9.5))
    for ax, env in zip(axes, (1, 2), strict=True):
        draw_layout(ax)
        m = d[d.environment == env]
        routes = sorted(m.route.unique())
        col = dict(zip(routes, ROUTE_COLS, strict=False))
        for e in m.itertuples():
            sx, sy = SEATS[e.seat]
            ax.annotate(
                "",
                (e.cx, e.cy),
                (sx, sy),
                arrowprops=dict(arrowstyle="->", color=col[e.route], lw=2.5),
            )
            ax.annotate(
                "",
                (sx + EPS * e.dx, sy + EPS * e.dy),
                (sx, sy),
                arrowprops=dict(arrowstyle="->", color=col[e.route], lw=1.5, ls="--"),
            )
        for r in routes:
            ax.plot([], [], c=col[r], lw=2.5, label=r)
        ax.plot([], [], c="k", lw=2.5, label="実際のずれ(席 → 席の点の中心、評価用)")
        ax.plot([], [], c="k", lw=1.5, ls="--", label=f"見積もり ε × 歩いた変位(ε = {EPS:.2f})")
        ax.legend(loc="upper left", fontsize=10)
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-1.5, 6.5)
        ax.set_title(
            f"環境{env}:同じ席でも経路ごとにずれて見える量", loc="left", fontsize=14, weight="bold"
        )
    fig.tight_layout()
    fig.savefig(OUT / "check.png", dpi=65, bbox_inches="tight")
    plt.close(fig)
    return d


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    d = check_figure(pts)
    # the one true shared seat: environment 1, seat 2 (L1 and L1 -> R1 -> L2)
    m = d[(d.environment == 1) & (d.seat == 2)].set_index("route")
    a, b = "L1", "L1 → R1 → L2"
    true_b = float(np.hypot(m.loc[a, "ox"] - m.loc[b, "ox"], m.loc[a, "oy"] - m.loc[b, "oy"]))
    disp = displacement(pts[pts.environment == 1])
    est_b = EPS * float(np.hypot(*(disp[a] - disp[b])))
    print(
        f"seat 2 (env1): true offset between the routes {true_b:.2f} m, estimated b {est_b:.2f} m"
    )
    est = EPS * np.hypot(d.dx, d.dy)
    print(
        f"|true offset| mean {np.hypot(d.ox, d.oy).mean():.2f} m; |eps x D| mean {est.mean():.2f} m"
    )
    # pair thresholds actually used
    share_cfg = HandShareConfig()
    rows = []
    for env in (1, 2):
        g = pts[pts.environment == env]
        types = summ.hands_types(g)
        dsp = displacement(g)
        f = pair_share_distance(types, dsp, EPS, share_cfg)
        rs = sorted(types)
        for i, ra in enumerate(rs):
            for rb in rs[i + 1 :]:
                rows.append(
                    dict(
                        environment=env,
                        route_a=ra,
                        route_b=rb,
                        type_a=types[ra],
                        type_b=types[rb],
                        b=EPS * float(np.hypot(*(dsp[ra] - dsp[rb]))),
                        share_m=f(ra, rb),
                    )
                )
    pairs = pd.DataFrame(rows)
    pairs.to_csv(OUT / "pairs.csv", index=False, encoding="utf-8-sig")
    print(pairs[pairs.type_a == pairs.type_b].round(2).to_string(index=False))
    summ.summary(
        lambda g: pair_share_distance(summ.hands_types(g), displacement(g), EPS, share_cfg),
        f"共有の距離 = (b + Δ) / 2、b = ε × 2 つの経路の歩いた変位の差(ε = {EPS:.2f} = 1 − 1/1.2)、"
        f"基準の Δ = カウンター {share_cfg.pitch_m['counter']:g} m・テーブル "
        f"{share_cfg.pitch_m['table']:g} m",
        OUT / "summary.png",
    )


if __name__ == "__main__":
    main()

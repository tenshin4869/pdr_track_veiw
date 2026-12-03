"""Step 6i: final walking direction at the end of each trajectory, per representative class.

Can the seat type (counter / table) be told from where people face when they stop?
Trajectories corrected with all anchors but the last (as for the seat points); the final
direction = chord of the last 1 m before the endpoint. Per environment: arrows at the endpoints
(colour = true seat, evaluation only) and the distribution of final directions per class.
Usage: uv run python scripts/06i_final_direction.py
Outputs (git-ignored): outputs/06_seats/direction/{env{e}_direction.png, directions.csv}
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.anchors import AnchorConfig, align_points
from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.layout import SEAT_COLORS, SEAT_FURNITURE, configure_style, draw_layout

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
SRC3 = ROOT / "outputs" / "03_anchors" / "route8"
OUT = ROOT / "outputs" / "06_seats" / "direction"
LAST_M = 1.0


def final_direction(xy: np.ndarray) -> tuple[float, np.ndarray]:
    """Heading [deg] of the chord over the last LAST_M of the path, and the endpoint."""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    lo = s[-1] - LAST_M
    a = np.array([np.interp(lo, s, xy[:, 0]), np.interp(lo, s, xy[:, 1])])
    v = xy[-1] - a
    return float(np.degrees(np.arctan2(v[1], v[0]))), xy[-1]


def circ_stats(deg: np.ndarray) -> tuple[float, float]:
    """Circular mean [deg] and resultant length R (1 = all the same direction, 0 = spread)."""
    z = np.exp(1j * np.radians(deg)).mean()
    return float(np.degrees(np.angle(z))), float(abs(z))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    turns = pd.read_csv(SRC3 / "turns.csv", keep_default_na=False)
    anchors = pd.read_csv(SRC3 / "anchors.csv")
    cls = pd.read_csv(
        ROOT / "outputs" / "05_classify" / "seq3" / "classification.csv", keep_default_na=False
    )
    cls = cls[cls.proposed != ""]
    by_tid = dict(tuple(turns[turns.anchor_id != ""].sort_values("t_mid").groupby("trial_id")))
    rows = []
    for r in cls.itertuples():
        a = anchors[anchors.environment == r.environment]
        centre = {x.anchor_id: complex(x.x, x.y) for x in a.itertuples()}
        pins = [
            (x.t_mid, complex(x.x, x.y), centre[x.anchor_id])
            for x in by_tid[r.trial_id].itertuples()
        ]
        tr = cache["trials"][r.trial_id]
        st = tr["steps"].iloc[: tr["end_step_index"] + 2]
        xy = align_points(st.t.to_numpy(), st[["x", "y"]].to_numpy(), pins[:-1], AnchorConfig())
        h, e = final_direction(xy)
        rows.append(
            dict(
                trial_id=r.trial_id,
                environment=r.environment,
                route=r.proposed,
                seat=r.seat,
                furniture=SEAT_FURNITURE[r.seat],
                heading_deg=h,
                ex=e[0],
                ey=e[1],
            )
        )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "directions.csv", index=False, encoding="utf-8-sig")

    for env in (1, 2):
        g = d[d.environment == env]
        routes = list(g.route.value_counts().index)
        fig = plt.figure(figsize=(24, 11))
        gs = fig.add_gridspec(2, 4, width_ratios=[2.4, 1, 1, 1])
        ax = fig.add_subplot(gs[:, 0])
        draw_layout(ax)
        for s, m in g.groupby("seat"):
            u = np.cos(np.radians(m.heading_deg)) * 0.45
            v = np.sin(np.radians(m.heading_deg)) * 0.45
            ax.quiver(
                m.ex - u,
                m.ey - v,
                u,
                v,
                angles="xy",
                scale_units="xy",
                scale=1,
                color=SEAT_COLORS[s],
                width=0.0035,
                alpha=0.75,
                label=f"席{s}({'カウンター' if SEAT_FURNITURE[s] == 'counter' else 'テーブル'})",
            )
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-1.5, 6.0)
        ax.set_title(
            f"環境{env}:止まる直前 {LAST_M:g} m の進む向き(矢印の先 = 終点)",
            loc="left",
            fontsize=14,
        )
        ax.legend(loc="upper left", fontsize=10)
        for j, route in enumerate(routes):
            m = g[g.route == route]
            mean, R = circ_stats(m.heading_deg.to_numpy())
            axp = fig.add_subplot(gs[j // 3, 1 + j % 3], projection="polar")
            bins = np.radians(np.arange(-180, 181, 20))
            seats = sorted(m.seat.unique())
            bottom = np.zeros(len(bins) - 1)
            for s in seats:
                hcount, _ = np.histogram(np.radians(m.heading_deg[m.seat == s]), bins=bins)
                axp.bar(
                    bins[:-1] + np.radians(10),
                    hcount,
                    width=np.radians(20),
                    bottom=bottom,
                    color=SEAT_COLORS[s],
                    alpha=0.85,
                )
                bottom += hcount
            axp.set_yticklabels([])
            fur = m.furniture.value_counts().index[0]
            axp.set_title(
                f"{route}\n席 {'・'.join(map(str, seats))}"
                f"({'カウンター' if fur == 'counter' else 'テーブル'})\n"
                f"平均 {mean:+.0f}°、そろい具合 R = {R:.2f}",
                fontsize=10,
            )
        fig.suptitle(
            f"環境{env}:最後の向きは席種(カウンター/テーブル)を表すか(R = 1 なら全員同じ向き)",
            fontsize=16,
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_direction.png", dpi=65, bbox_inches="tight")
        plt.close(fig)
    t = d.groupby(["environment", "route"]).apply(
        lambda m: pd.Series(
            dict(zip(("mean_deg", "R"), circ_stats(m.heading_deg.to_numpy()), strict=True))
            | dict(seats=sorted(m.seat.unique()), furniture=m.furniture.mode()[0])
        ),
        include_groups=False,
    )
    print(t.round(2).to_string())
    print(
        d.groupby(["environment", "seat"])
        .heading_deg.apply(lambda h: round(circ_stats(h.to_numpy())[0]))
        .unstack()
    )


if __name__ == "__main__":
    main()

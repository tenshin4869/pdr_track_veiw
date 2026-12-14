"""Step 6: seat points per representative route (input of the seat count), route8 mode.

Per trajectory classified to a representative route (scripts/05_classify.py): seat point =
endpoint corrected with the anchors it passed except the last one (seats.seat_point; the last
pin would pull every seat of the route onto one point). The seat count itself is
scripts/06za_seat_count.py.
Usage: uv run python scripts/06_seats.py
Outputs (git-ignored): outputs/06_seats/{seat_points.csv, env{e}_seat_points.png}
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.layout import configure_style, draw_layout
from seatcount.seats import seat_point

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
SRC3 = ROOT / "outputs" / "03_anchors" / "route8"
OUT = ROOT / "outputs" / "06_seats"
ROUTE_COLS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#882255", "#56B4E9"]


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

    pts = []
    for r in cls.itertuples():
        c = {
            a.anchor_id: complex(a.x, a.y)
            for a in anchors[anchors.environment == r.environment].itertuples()
        }
        g = by_tid[r.trial_id]
        pins = [(x.t_mid, complex(x.x, x.y), c[x.anchor_id]) for x in g.itertuples()]
        tr = cache["trials"][r.trial_id]
        p = seat_point(tr["steps"].iloc[: tr["end_step_index"] + 2], pins)
        last = pins[-2][2] if len(pins) > 1 else 0j  # last pin used for the seat point
        pts.append(
            dict(
                trial_id=r.trial_id,
                environment=r.environment,
                route=r.proposed,
                seat=r.seat,
                lx=last.real,
                ly=last.imag,
                px=p[0],
                py=p[1],
            )
        )
    pts = pd.DataFrame(pts)
    pts.to_csv(OUT / "seat_points.csv", index=False, encoding="utf-8-sig")

    for env, g in pts.groupby("environment"):
        routes = list(g.route.value_counts().index)
        fig, ax = plt.subplots(figsize=(11, 9))
        draw_layout(ax)
        for i, r in enumerate(routes):
            m = g[g.route == r]
            col = ROUTE_COLS[i % len(ROUTE_COLS)]
            ax.scatter(m.px, m.py, s=14, c=col, alpha=0.55, label=f"{r}(n={len(m)})")
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-1.5, 6.0)
        ax.set_aspect("equal")
        ax.legend(loc="upper left", fontsize=9)
        ax.set_title(
            f"環境{env}:席の点(最後のアンカーだけ補正しない終点)、色 = 代表系列"
            "。背景の家具は確認用",
            fontsize=12,
        )
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_seat_points.png", dpi=75)
        plt.close(fig)
    print(pts.groupby(["environment", "route"]).size().to_string())


if __name__ == "__main__":
    main()

"""Step 6g: trajectories of each representative class with the last anchor's correction removed.

Classification unchanged (scripts/05_classify.py --seq seq3). Per environment one figure:
rows = representative sequences, left = trajectories corrected with all their anchors (as so
far), right = corrected with all anchors but the last (the seat points of the seat counting).
Colour = true seat, x = endpoint (evaluation only).
Usage: uv run python scripts/06g_released_trajectories.py
Outputs (git-ignored): outputs/06_seats/released/env{e}_released.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from seatcount.anchors import AnchorConfig, align_points
from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.layout import SEAT_COLORS, SEATS, configure_style
from seatcount.plots import draw_trajs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
SRC3 = ROOT / "outputs" / "03_anchors" / "route8"
OUT = ROOT / "outputs" / "06_seats" / "released"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    inv = cache["inventory"]
    turns = pd.read_csv(SRC3 / "turns.csv", keep_default_na=False)
    anchors = pd.read_csv(SRC3 / "anchors.csv")
    cls = pd.read_csv(
        ROOT / "outputs" / "05_classify" / "seq3" / "classification.csv", keep_default_na=False
    )
    cls = cls[cls.proposed != ""]
    by_tid = dict(tuple(turns[turns.anchor_id != ""].sort_values("t_mid").groupby("trial_id")))
    cfg = AnchorConfig()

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
        t, xy = st.t.to_numpy(), st[["x", "y"]].to_numpy()
        full = align_points(t, xy, pins, cfg)
        rel = align_points(t, xy, pins[:-1], cfg)
        rows.append(
            pd.DataFrame(
                dict(
                    trial_id=r.trial_id,
                    environment=r.environment,
                    route=r.proposed,
                    fx=full[:, 0],
                    fy=full[:, 1],
                    rx=rel[:, 0],
                    ry=rel[:, 1],
                )
            )
        )
    trajs = pd.concat(rows, ignore_index=True)

    for env in (1, 2):
        e = trajs[trajs.environment == env]
        c = cls[cls.environment == env]
        routes = list(c.proposed.value_counts().index)
        a = anchors[anchors.environment == env]
        fig, axes = plt.subplots(len(routes), 2, figsize=(17, 6.3 * len(routes)), squeeze=False)
        for i, route in enumerate(routes):
            m = e[e.route == route]
            last = route.split(" → ")[-1]
            seats = c[c.proposed == route].seat.value_counts().sort_index()
            info = "  ".join(f"席{s}:{n}" for s, n in seats.items())
            for j, (xc, yc, what) in enumerate(
                (
                    ("fx", "fy", "今までの補正(すべてのアンカー)"),
                    ("rx", "ry", f"最後のアンカー({last})だけ補正なし"),
                )
            ):
                ax = axes[i, j]
                draw_trajs(ax, m, inv, xc, yc, f"{route}\n{what}", a)
                ax.text(
                    0.01,
                    0.01,
                    info,
                    transform=ax.transAxes,
                    fontsize=10,
                    va="bottom",
                    bbox=dict(fc="white", ec="#999", alpha=0.85),
                )
        for s in SEATS:
            axes[0, 0].plot([], [], c=SEAT_COLORS[s], lw=2, label=f"席{s}(正解)")
        axes[0, 0].legend(loc="upper left", fontsize=9, ncol=2)
        fig.suptitle(
            f"環境{env}:代表系列ごとの軌跡(左:今までの補正、右:最後のアンカーだけ補正なし)\n"
            "色 = 正解の席、× = 終点(分類は今までと同じ)",
            fontsize=16,
            y=1.01,
        )
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_released.png", dpi=65, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()

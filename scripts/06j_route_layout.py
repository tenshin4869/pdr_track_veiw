"""Step 6j: arrangement of the routes' representative points (seat-type idea, no data fitting).

Per representative route: representative point = mean of its seat points (endpoints corrected
with all anchors but the last) and its block direction (main axis). Lines between routes
closer than 2.5 m with their distance. Colour = true furniture (evaluation only).
Usage: uv run python scripts/06j_route_layout.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Output (git-ignored): outputs/06_seats/route_layout.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import SEAT_FURNITURE, configure_style, draw_layout

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats"
COL = {"counter": "#0072B2", "table": "#D55E00"}
NAME = {"counter": "カウンター", "table": "テーブル"}


def main() -> None:
    configure_style()
    pts = pd.read_csv(OUT / "seat_points.csv")
    fig, axes = plt.subplots(1, 2, figsize=(22, 9))
    for ax, env in zip(axes, (1, 2), strict=True):
        g = pts[pts.environment == env]
        draw_layout(ax)
        info = {}
        for r, m in g.groupby("route"):
            xy = m[["px", "py"]].to_numpy()
            c = xy.mean(0)
            w, v = np.linalg.eigh(np.cov((xy - c).T))
            fur = SEAT_FURNITURE[int(m.seat.mode()[0])]
            info[r] = (c, v[:, -1], np.sqrt(w[-1]), fur)
            ax.scatter(xy[:, 0], xy[:, 1], s=6, c=COL[fur], alpha=0.12)
        names = list(info)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ci, cj = info[names[i]][0], info[names[j]][0]
                d = float(np.hypot(*(ci - cj)))
                if d < 2.5:
                    ax.plot(*np.column_stack([ci, cj]), c="#555", ls=":", lw=1.5)
                    ax.text(
                        *(ci + cj) / 2,
                        f"{d:.2f} m",
                        fontsize=11,
                        color="#333",
                        bbox=dict(fc="white", ec="none", alpha=0.8),
                    )
        for r, (c, u, sd, fur) in info.items():
            ax.plot(*np.column_stack([c - u * sd, c + u * sd]), c=COL[fur], lw=4, alpha=0.8)
            ax.scatter(*c, s=260, c=COL[fur], edgecolors="k", zorder=6)
            ax.annotate(r, c, xytext=(10, -18), textcoords="offset points", fontsize=10, zorder=7)
        for f, c in COL.items():
            ax.scatter([], [], s=160, c=c, edgecolors="k", label=f"{NAME[f]}の経路の代表点(正解)")
        ax.plot([], [], c="#777", lw=4, label="ブロックの向き(±1 標準偏差)")
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-1.5, 6.0)
        ax.set_title(f"環境{env}:代表系列ごとの代表点(●)の並び", loc="left", fontsize=14)
        ax.legend(loc="upper left", fontsize=10)
    fig.suptitle(
        "代表点の並び:カウンターは間隔をあけて横一列、テーブルは狭い範囲に集まる",
        fontsize=16,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(OUT / "route_layout.png", dpi=70, bbox_inches="tight")


if __name__ == "__main__":
    main()

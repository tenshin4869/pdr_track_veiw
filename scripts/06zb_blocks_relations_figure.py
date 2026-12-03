"""Step 6zb: figure of S2 blocks and S3 relations / seat type on the real data (both envs).

Points coloured by representative route (not by the true seat). Ellipse = +-1 sd along the
main axis (s) and across it (w); lines = relations with ratio d / (s1 + s2) < 3 (crowded red,
row blue). Furniture boxes = estimated groups with their seat type. The room drawing and
seat numbers are for reference only.

Usage: uv run python scripts/06zb_blocks_relations_figure.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Output (git-ignored): outputs/06_seats/seat_count_final/blocks_relations.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse

from seatcount.layout import configure_style, draw_layout
from seatcount.seats import block_relations, describe_blocks, furniture_groups

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "seat_count_final"
ROUTE_COL = ["#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#CC79A7"]
REL = {"crowded": ("#c0392b", "密集"), "row": ("#1f5fae", "一列")}
TYPE_JA = {"counter": "カウンター", "table": "テーブル"}


def short(route: str) -> str:
    """Route name without the shared prefix L1 → R1 (labels only)."""
    return route.replace("L1 → R1 → ", "").replace(" → ", "→") + " 系"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6))
    for ax, (env, g) in zip(axes, pts.groupby("environment"), strict=True):
        b = describe_blocks({r: m[["px", "py"]].to_numpy() for r, m in g.groupby("route")})
        rel = block_relations(b)
        grp = furniture_groups(b, rel).set_index("route")
        bi = b.set_index("route")
        draw_layout(ax)
        for i, r in enumerate(bi.index):
            col = ROUTE_COL[i % len(ROUTE_COL)]
            m = g[g.route == r]
            p = bi.loc[r]
            ax.scatter(m.px, m.py, s=6, color=col, alpha=0.3, zorder=2)
            ang = np.degrees(np.arctan2(p.uy, p.ux))
            ax.add_patch(
                Ellipse((p.cx, p.cy), 2 * p.s, 2 * p.w, angle=ang, fill=False, ec=col, lw=2.2)
            )
            ax.plot(
                [p.cx - p.ux * p.s, p.cx + p.ux * p.s],
                [p.cy - p.uy * p.s, p.cy + p.uy * p.s],
                color=col,
                lw=3.5,
                zorder=4,
            )
            ax.scatter(p.cx, p.cy, s=110, color=col, edgecolors="k", zorder=6)
        crowded = []
        for _, e in rel.iterrows():
            if e.relation not in REL:
                continue
            p, q = bi.loc[e.route_a], bi.loc[e.route_b]
            col, ja = REL[e.relation]
            ax.plot([p.cx, q.cx], [p.cy, q.cy], color=col, lw=2.5, ls="--", zorder=5)
            if e.relation == "row":
                ax.text(
                    (p.cx + q.cx) / 2,
                    (p.cy + q.cy) / 2 + 0.15,
                    f"{ja} 比 {e.ratio:.2f}",
                    color=col,
                    fontsize=10,
                    ha="center",
                    zorder=7,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1),
                )
            else:
                crowded.append(f"{short(e.route_a)} と {short(e.route_b)}:比 {e.ratio:.2f}")
        if crowded:
            ax.text(
                8.4,
                -1.35,
                "密集(赤い破線)\n" + "\n".join(crowded),
                color=REL["crowded"][0],
                fontsize=9,
                ha="right",
                va="bottom",
                zorder=8,
                bbox=dict(fc="white", ec=REL["crowded"][0], pad=4),
            )
        for gid, m in grp.groupby("group"):
            c = bi.loc[list(m.index), ["cx", "cy"]].to_numpy()
            ax.text(
                c[:, 0].mean(),
                c[:, 1].max() + 0.9,
                f"家具 {gid + 1}:{TYPE_JA[m.seat_type.iloc[0]]}({len(m)} 系列)",
                fontsize=11,
                weight="bold",
                ha="center",
                zorder=8,
                bbox=dict(fc="white", ec="#333", pad=3),
            )
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-1.5, 6.4)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_title(f"環境{env}", fontsize=13)
    fig.suptitle(
        "S2 ブロック(色 = 代表系列、楕円 = ±1 標準偏差、太線 = 一番伸びた向き ±s)と "
        "S3 関係(破線、数字 = 比 d ÷ (s₁ + s₂))。背景の家具・席番号は確認用",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "blocks_relations.png", dpi=95)
    plt.close(fig)


if __name__ == "__main__":
    main()

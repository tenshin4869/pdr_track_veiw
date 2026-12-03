"""Step 6v: seat points of each representative route, their spread and representative point.

Seat point = endpoint corrected with all anchors but the last (scripts/06_seats.py).
Per route (seatcount.seats.describe_blocks): representative point = mean; spread = standard
deviation along the main axis (s, direction of largest spread) and across it (w).
Ellipses: +-1 sd (about 39 % of 2-D normal points inside) and +-2 sd (about 86 %).
Furniture drawn faintly for orientation only (evaluation layout).
Usage: uv run python scripts/06v_endpoint_spread.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Outputs (git-ignored): outputs/06_seats/spread/{env1.png, env2.png, spread.csv}
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse

from seatcount.layout import configure_style, draw_layout
from seatcount.seats import describe_blocks

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "spread"
ROUTE_COLS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#882255"]


def draw_block(ax, xy, b, col, label=True) -> None:
    """Points, +-1 sd / +-2 sd ellipses, representative point and the two sd arrows."""
    ax.scatter(xy[:, 0], xy[:, 1], s=14, c=col, alpha=0.5, zorder=4)
    ang = np.degrees(np.arctan2(b.uy, b.ux))
    for k, a in ((2, 0.12), (1, 0.3)):
        ax.add_patch(
            Ellipse(
                (b.cx, b.cy), 2 * k * b.s, 2 * k * b.w, angle=ang, fc=col, alpha=a, ec=col, lw=2
            )
        )
    ax.scatter(b.cx, b.cy, s=220, marker="X", c="k", ec="w", lw=1.5, zorder=8)
    if not label:
        return
    u = np.array([b.ux, b.uy])
    v = np.array([-u[1], u[0]])
    c = np.array([b.cx, b.cy])
    for d, val, name in ((u, b.s, "s"), (v, b.w, "w")):
        ax.annotate(
            "", c + d * val, c, arrowprops=dict(arrowstyle="->", lw=2.5, color="k"), zorder=9
        )
        ax.text(
            *(c + d * (val + 0.15)),
            name,
            fontsize=15,
            weight="bold",
            ha="center",
            va="center",
            zorder=10,
            bbox=dict(fc="w", ec="none", alpha=0.8),
        )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    rows = []
    for env, g in pts.groupby("environment"):
        routes = sorted(g.route.unique(), key=lambda r: (r.count("→"), r))
        xy = {r: g[g.route == r][["px", "py"]].to_numpy() for r in routes}
        b = describe_blocks(xy).set_index("route")
        rows.append(b.reset_index().assign(environment=env))
        col = dict(zip(routes, ROUTE_COLS, strict=False))
        fig, axes = plt.subplots(2, 3, figsize=(24, 15))
        ax = axes[0, 0]
        draw_layout(ax)
        for r in routes:
            draw_block(ax, xy[r], b.loc[r], col[r], label=False)
            ax.scatter([], [], c=col[r], s=60, label=f"{r}(n = {len(xy[r])})")
        ax.scatter([], [], s=150, marker="X", c="k", label="代表点(平均)")
        ax.legend(loc="upper left", fontsize=10)
        ax.set_title("全代表系列", loc="left", fontsize=15, weight="bold")
        for ax, r in zip(axes.flat[1:], routes, strict=True):
            draw_layout(ax)
            draw_block(ax, xy[r], b.loc[r], col[r])
            e = b.loc[r]
            n = int(e.n)
            ax.set_title(
                f"{r}(n = {n})\n代表点 ({e.cx:.2f}, {e.cy:.2f})、"
                f"主軸の標準偏差 s = {e.s:.2f} m、直交方向 w = {e.w:.2f} m",
                loc="left",
                fontsize=13,
                color=col[r],
                weight="bold",
            )
        for ax in axes.flat:
            ax.set_xlim(-0.5, 8.5)
            ax.set_ylim(-1.5, 6.5)
        fig.suptitle(
            f"環境{env}:代表系列ごとの席の点(終点、最後のアンカーだけ補正しない)と散らばり\n"
            "× = 代表点(平均)、濃い楕円 = ±1 標準偏差、薄い楕円 = ±2 標準偏差、"
            "s = 最も散らばる向き(主軸)の標準偏差、w = それと直交する向きの標準偏差",
            fontsize=16,
            y=1.04,
        )
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}.png", dpi=65, bbox_inches="tight")
        plt.close(fig)
    out = pd.concat(rows)[["environment", "route", "n", "cx", "cy", "s", "w"]]
    out.to_csv(OUT / "spread.csv", index=False, encoding="utf-8-sig")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

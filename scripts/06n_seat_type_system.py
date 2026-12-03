"""Step 6n: how the seat-type estimation works (requirements S2-S4), on a small made-up room.

Top: (1) seat points per representative route -> (2) blocks as tiles along their main axis ->
(3) relation of every pair (ratio, direction difference) -> (4) furniture and seat type.
Bottom: why the direction condition is needed (blocks in line vs side by side) and the
decision rules. The made-up room (a 2-route counter and a 3-route table) is for explanation
only; the functions are the real ones in seatcount.seats.
Usage: uv run python scripts/06n_seat_type_system.py
Output (git-ignored): outputs/06_seats/seat_type_system.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon

from seatcount.layout import configure_style
from seatcount.seats import SeatTypeConfig, block_relations, describe_blocks, furniture_groups

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats"
ROUTE_COL = ["#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#CC79A7"]
TYPE_COL = {"counter": "#0072B2", "table": "#D55E00"}
TYPE_JA = {"counter": "カウンター", "table": "テーブル"}
REL = {
    "crowded": ("#a3420a", "-", "密集"),
    "row": ("#0b5f99", "-", "一列"),
    "separate": ("#999999", ":", "別々"),
}


def toy_points(seed: int) -> dict:
    """A counter seen by 2 routes (each reaching 2 seats along x) and a table seen by 3 routes
    (each reaching the table's seats from a different side)."""
    rng = np.random.default_rng(seed)

    def cloud(c, ax_deg, half_len, n=80, noise=0.15):
        a = np.radians(ax_deg)
        u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        t = rng.uniform(-half_len, half_len, n) + rng.normal(0, noise, n)
        return np.asarray(c) + np.outer(t, u) + np.outer(rng.normal(0, noise * 0.7, n), v)

    return {
        "経路 1": cloud((1.3, 4.0), 0, 0.8),
        "経路 2": cloud((2.9, 4.0), 0, 0.8),
        "経路 3": cloud((4.9, 1.5), 10, 0.6),
        "経路 4": cloud((5.5, 1.6), 80, 0.6),
        "経路 5": cloud((5.15, 2.1), 135, 0.6),
    }


def tile(ax, c, u, s, col, h=0.13) -> None:
    """A block as a tile along its main axis u: light = +-2s, dark = +-1s."""
    u = np.asarray(u)
    v = np.array([-u[1], u[0]])
    for k, al in ((2, 0.22), (1, 0.8)):
        pts = [c + k * s * u * a + h * v * b for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        ax.add_patch(Polygon(pts, fc=col, alpha=al, ec="k" if k == 1 else col, lw=1, zorder=4))
    ax.scatter(*c, s=60, c="k", zorder=6)


def room_axes(ax, title) -> None:
    ax.set_xlim(0.2, 7)
    ax.set_ylim(0.3, 5.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, loc="left", fontsize=14, weight="bold")


def pipeline(axes, pts, cfg) -> None:
    b = describe_blocks(pts)
    rel = block_relations(b, cfg)
    grp = furniture_groups(b, rel)
    bi = b.set_index("route")
    col = dict(zip(pts, ROUTE_COL, strict=True))

    ax = axes[0]
    room_axes(ax, "① 席の点を代表系列ごとに分ける")
    for r, p in pts.items():
        ax.scatter(p[:, 0], p[:, 1], s=8, c=col[r], alpha=0.6, label=r)
    ax.legend(loc="upper right", fontsize=10, markerscale=2)
    ax.text(0.35, 0.5, "色 = 代表系列(歩いた道筋)", fontsize=11)

    ax = axes[1]
    room_axes(ax, "② 代表系列ごとにブロック(タイル)を作る")
    for r, p in bi.iterrows():
        tile(ax, np.array([p.cx, p.cy]), (p.ux, p.uy), p.s, col[r])
        ax.annotate(
            f"s = {p.s:.2f} m",
            (p.cx, p.cy),
            xytext=(-30, -28 if r != "経路 4" else 18),
            textcoords="offset points",
            fontsize=10,
        )
    ax.text(
        0.35,
        0.45,
        "● 代表点(平均)、タイルの向き = 点が最も伸びる方向\n濃い = ±1σ、薄い = ±2σ",
        fontsize=10,
    )

    ax = axes[2]
    crowded = rel[rel.relation == "crowded"]
    centre = bi.loc[list(set(crowded.route_a) | set(crowded.route_b)), ["cx", "cy"]].mean()
    centre = centre.to_numpy()
    room_axes(ax, "③ 全ての組の関係を測る")
    for _, e in rel.iterrows():
        p, q = bi.loc[e.route_a], bi.loc[e.route_b]
        c, ls, ja = REL[e.relation]
        if e.relation == "separate" and e.ratio > 2.6:
            continue
        ax.plot([p.cx, q.cx], [p.cy, q.cy], c=c, ls=ls, lw=3 if e.relation != "separate" else 1.5)
        mid = ((p.cx + q.cx) / 2, (p.cy + q.cy) / 2)
        off = np.array([0.0, 0.25])
        if e.relation == "crowded":  # push the label outwards from the crowded group
            v = np.array(mid) - centre
            off = v / max(np.hypot(*v), 1e-9) * 0.8
        ax.text(
            mid[0] + off[0],
            mid[1] + off[1],
            f"{ja}\n比 {e.ratio:.2f}・{e.angle_deg:.0f}°",
            fontsize=9 if e.relation == "crowded" else 10,
            color=c,
            ha="center",
            va="center",
            bbox=dict(fc="white", ec="none", alpha=0.85),
            zorder=7,
        )
    for r, p in bi.iterrows():
        ax.scatter(p.cx, p.cy, s=150, c=col[r], edgecolors="k", zorder=6)
    ax.text(0.35, 0.5, "比 = d ÷ (s₁ + s₂)、角度 = 向きの差", fontsize=11)

    ax = axes[3]
    room_axes(ax, "④ つながりで家具にまとめ、席種を決める")
    for gid, m in grp.groupby("group"):
        t = m.seat_type.iloc[0]
        for r in m.route:
            p = pts[r]
            ax.scatter(p[:, 0], p[:, 1], s=8, c=TYPE_COL[t], alpha=0.35)
        ps = bi.loc[list(m.route)]
        cxy = ps[["cx", "cy"]].mean().to_numpy()
        why = "密集の関係を含む" if t == "table" else "一列の関係だけ"
        ax.annotate(
            f"家具 {gid + 1}:{TYPE_JA[t]}\n({len(m)} 系列、{why})",
            cxy,
            xytext=(-210, -45) if t == "table" else (-40, -85),
            textcoords="offset points",
            fontsize=12,
            weight="bold",
            color=TYPE_COL[t],
            arrowprops=dict(arrowstyle="->", color="#555"),
        )


def angle_panel(ax, cfg) -> None:
    """Same ratio, different direction difference: in line -> row, side by side -> separate."""
    ax.set_xlim(-0.8, 7.2)
    ax.set_ylim(-0.9, 2.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        "⑤ 向きの差の条件:同じ比でも並び方で分ける", loc="left", fontsize=14, weight="bold"
    )
    rng = np.random.default_rng(3)
    cases = [
        ((0.0, 0.0), (1.2, 0.0), 0.0, "縦に連なる(端と端がつながる)"),
        ((4.4, 0.0), (4.5, 1.2), 4.0, "横に並ぶ(平行に隣り合う)"),
    ]
    for c1, c2, x0, txt in cases:
        pts = {
            k: np.asarray(c)
            + np.column_stack([rng.uniform(-0.6, 0.6, 60), rng.normal(0, 0.06, 60)])
            for k, c in (("a", c1), ("b", c2))
        }
        b = describe_blocks(pts)
        e = block_relations(b, cfg).iloc[0]
        for (_, p), col in zip(b.iterrows(), ("#0072B2", "#E69F00"), strict=True):
            tile(ax, np.array([p.cx, p.cy]), (p.ux, p.uy), p.s, col, h=0.1)
        p, q = b.iloc[0], b.iloc[1]
        ax.plot([p.cx, q.cx], [p.cy, q.cy], c="k", ls="--", lw=1.5, zorder=7)
        c, _, ja = REL[e.relation]
        ax.text(
            x0 + 0.75,
            -0.75,
            f"{txt}\n比 {e.ratio:.2f}・向きの差 {e.angle_deg:.0f}° → {ja}",
            ha="center",
            fontsize=12,
            color=c,
            weight="bold",
        )
    ax.text(
        -0.7,
        2.25,
        "点線 = 代表点どうしを結ぶ線。タイルの向きとこの線の角度の差が "
        f"{cfg.row_angle_deg:g}° 未満なら一列",
        fontsize=11,
    )


def rules_panel(ax, cfg) -> None:
    ax.axis("off")
    ax.set_title("⑥ 判定の手順(組ごと → 家具ごと)", loc="left", fontsize=14, weight="bold")
    steps = [
        (
            f"比 < {cfg.crowd_ratio:g}?\n(濃い部分どうしが重なる)",
            "はい → 密集",
            "#fbe3d3",
            "#a3420a",
        ),
        (
            f"比 < {cfg.row_ratio:g} かつ 向きの差 < {cfg.row_angle_deg:g}°?\n"
            "(薄い部分が接し、同じ向きに連なる)",
            "はい → 一列",
            "#dcecf8",
            "#0b5f99",
        ),
        ("どちらでもない", "→ 別々", "#eeeeee", "#444444"),
        (
            "密集・一列でつながる代表系列 = 1 つの家具",
            "密集を含む → テーブル\n一列だけ・1 系列だけ → カウンター",
            "#e8f4ec",
            "#1f7a4d",
        ),
    ]
    for i, (q, ans, bg, fg) in enumerate(steps):
        y = 0.84 - i * 0.235
        ax.add_patch(
            FancyBboxPatch(
                (0.0, y - 0.09),
                0.62,
                0.18,
                boxstyle="round,pad=0.01",
                fc=bg,
                ec=fg,
                lw=1.5,
                transform=ax.transAxes,
            )
        )
        ax.text(0.02, y, q, va="center", fontsize=12, transform=ax.transAxes)
        ax.text(
            0.66, y, ans, va="center", fontsize=13, weight="bold", color=fg, transform=ax.transAxes
        )
        if i < 2:
            ax.text(
                0.3,
                y - 0.115,
                "いいえ ↓",
                ha="center",
                va="center",
                fontsize=10,
                transform=ax.transAxes,
            )
    ax.plot([0, 1], [0.84 - 2.5 * 0.235] * 2, c="#bbb", lw=1, ls="--", transform=ax.transAxes)


def main() -> None:
    configure_style()
    cfg = SeatTypeConfig()
    fig = plt.figure(figsize=(26, 10.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.8], hspace=0.18, wspace=0.06)
    pipeline([fig.add_subplot(gs[0, j]) for j in range(4)], toy_points(0), cfg)
    angle_panel(fig.add_subplot(gs[1, :2]), cfg)
    rules_panel(fig.add_subplot(gs[1, 2:]), cfg)
    fig.suptitle(
        "席種の推定のしくみ(説明用に作った部屋:"
        "カウンター 1 つを 2 系列、テーブル 1 つを 3 系列が使う)",
        fontsize=17,
        x=0.01,
        ha="left",
        y=0.99,
    )
    fig.savefig(OUT / "seat_type_system.png", dpi=65, bbox_inches="tight")


if __name__ == "__main__":
    main()

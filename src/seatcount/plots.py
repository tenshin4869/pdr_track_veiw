"""Shared plotting for trajectory / anchor figures (evaluation and visualization only)."""

import pandas as pd

from seatcount.layout import SEAT_COLORS, draw_layout

DIR_COLORS = {"L": "#0072B2", "R": "#D55E00"}
XLIM, YLIM = (-1.5, 8.5), (-2.5, 5.5)


def draw_anchors(ax, anchors: pd.DataFrame) -> None:
    for a in anchors.itertuples():
        ax.scatter(
            a.x, a.y, s=280, marker="*", c=DIR_COLORS[a.direction], edgecolors="black", zorder=10
        )
        ax.annotate(
            f"{a.anchor_id} (n={a.n_trajectories})",
            (a.x, a.y),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            zorder=11,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1),
        )


def draw_turns(ax, turns, anchors, xcol, ycol, title) -> None:
    for d, name in (("L", "左折"), ("R", "右折")):
        t = turns[turns.direction == d]
        on = t.anchor_id != ""
        ax.scatter(t[xcol][on], t[ycol][on], s=8, c=DIR_COLORS[d], alpha=0.45, label=f"{name}地点")
        ax.scatter(
            t[xcol][~on],
            t[ycol][~on],
            s=8,
            facecolors="none",
            edgecolors=DIR_COLORS[d],
            alpha=0.35,
            lw=0.6,
            label=f"{name}地点（アンカー外）",
        )
    draw_anchors(ax, anchors)
    draw_layout(ax)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_title(title)


def draw_trajs(ax, trajs, inv, xcol, ycol, title, anchors=None, target=None) -> None:
    seat_of = inv.set_index("trial_id").seat
    alt = inv.set_index("trial_id").alternate_route
    for tid, g in trajs.groupby("trial_id"):
        s = seat_of[tid]
        ax.plot(
            g[xcol], g[ycol], c=SEAT_COLORS[s], lw=0.8, alpha=0.35, ls="--" if alt[tid] else "-"
        )
        ax.scatter(g[xcol].iloc[-1], g[ycol].iloc[-1], c=SEAT_COLORS[s], s=10, marker="x", zorder=3)
    if anchors is not None:
        draw_anchors(ax, anchors)
    draw_layout(ax, target)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_title(f"{title}（n={trajs.trial_id.nunique()}）")

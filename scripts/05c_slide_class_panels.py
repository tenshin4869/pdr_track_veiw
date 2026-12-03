"""Step 5c: slide version of the classification figure (draft §6.6), one image per class.

Redraws the panels of scripts/05_classify.py (proposed classification, seq3) one by one for
conference slides: darker trajectories, larger and bold text, larger anchor stars, legend
"席N" without "(正解)". Colours = true seat (labels used only for display).
Environment 1 = no floor guide (指示なし), environment 2 = floor guide (指示あり).

Usage: uv run python scripts/05c_slide_class_panels.py
Needs outputs/05_classify/seq3/{classification,representatives}.csv,
      outputs/03_anchors/route8/{anchors,aligned_trajectories}.csv
Outputs (git-ignored): outputs/05_classify/slides/env{e}_{i}_{name}.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from seatcount.layout import SEAT_COLORS, SEATS, configure_style, draw_layout
from seatcount.plots import DIR_COLORS, XLIM, YLIM

ROOT = Path(__file__).resolve().parents[1]
SRC5 = ROOT / "outputs" / "05_classify" / "seq3"
SRC3 = ROOT / "outputs" / "03_anchors" / "route8"
OUT = ROOT / "outputs" / "05_classify" / "slides"
ENV_JA = {1: "指示なし", 2: "指示あり"}

FS_TITLE, FS_AXIS, FS_TICK = 24, 20, 17
FS_SEAT, FS_FURN, FS_ANCHOR, FS_LEGEND, FS_INFO = 18, 17, 17, 18, 16
CHAIR_R = 0.23  # drawn radius [m] so the larger seat numbers fit (layout uses 0.16)


def draw_layout_big(ax) -> None:
    draw_layout(ax)
    for p in ax.patches:
        if isinstance(p, Circle):
            p.set_radius(CHAIR_R)
            p.set_linewidth(2.5)
    seat_labels = {str(s) for s in SEATS}
    for t in ax.texts:
        if t.get_text() in seat_labels:
            t.set_fontsize(FS_SEAT)
        else:
            t.set_fontsize(FS_FURN)
        t.set_fontweight("bold")


PT_PER_M = 59  # axes ~8.2 in wide for 10 m
TEXT_BOXES = [(4.9, 0.85, 6.1, 1.15), (3.0, 3.4, 4.6, 3.75)]  # "テーブル", "カウンター" [m]


def label_offset(x: float, y: float) -> tuple[int, int]:
    """Offset [pt] of an anchor label: first corner whose box covers no chair or furniture text."""
    w, h = 30 / PT_PER_M, 22 / PT_PER_M  # label box [m] (two bold characters at 17 pt)
    for dx, dy in ((12, 10), (-42, 10), (14, -26), (-42, -26)):
        x0, y0 = x + dx / PT_PER_M, y + dy / PT_PER_M
        x1, y1 = x0 + w, y0 + h
        hits_chair = any(
            np.hypot(sx - np.clip(sx, x0, x1), sy - np.clip(sy, y0, y1)) < CHAIR_R
            for sx, sy in SEATS.values()
        )
        hits_text = any(
            x0 < bx1 and bx0 < x1 and y0 < by1 and by0 < y1 for bx0, by0, bx1, by1 in TEXT_BOXES
        )
        if not (hits_chair or hits_text):
            return dx, dy
    return 12, 10


def draw_anchors_big(ax, anchors: pd.DataFrame) -> None:
    for a in anchors.itertuples():
        ax.scatter(
            a.x,
            a.y,
            s=900,
            marker="*",
            c=DIR_COLORS[a.direction],
            edgecolors="black",
            linewidths=1.5,
            zorder=10,
        )
        ax.annotate(
            a.anchor_id,
            (a.x, a.y),
            xytext=label_offset(a.x, a.y),
            textcoords="offset points",
            fontsize=FS_ANCHOR,
            fontweight="bold",
            zorder=11,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.5),
        )


def panel(env, head, mem, trajs, anchors, info, path) -> None:
    fig, ax = plt.subplots(figsize=(11, 8))
    seat_of = mem.set_index("trial_id").seat
    for tid, g in trajs[trajs.trial_id.isin(mem.trial_id)].groupby("trial_id"):
        c = SEAT_COLORS[seat_of[tid]]
        ax.plot(g.ax, g.ay, c=c, lw=1.8, alpha=0.75)
        ax.scatter(g.ax.iloc[-1], g.ay.iloc[-1], c=c, s=60, marker="x", lw=2, zorder=3)
    draw_anchors_big(ax, anchors)
    draw_layout_big(ax)
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_title(f"{head}(n={len(mem)})", fontsize=FS_TITLE, fontweight="bold", pad=12)
    ax.set_xlabel("x [m]", fontsize=FS_AXIS, fontweight="bold")
    ax.set_ylabel("y [m]", fontsize=FS_AXIS, fontweight="bold")
    ax.tick_params(labelsize=FS_TICK, width=1.5, length=6)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")
    for sp in ax.spines.values():
        sp.set_linewidth(1.5)
    ax.text(
        0.015,
        0.015,
        info,
        transform=ax.transAxes,
        fontsize=FS_INFO,
        fontweight="bold",
        va="bottom",
        bbox=dict(fc="white", ec="#666", alpha=0.9),
    )
    handles = [Line2D([], [], c=SEAT_COLORS[s], lw=5) for s in SEATS]
    leg = ax.legend(
        handles,
        [f"席{s}" for s in SEATS],
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=FS_LEGEND,
        frameon=False,
        handlelength=1.6,
    )
    for t in leg.get_texts():
        t.set_fontweight("bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_style()
    OUT.mkdir(parents=True, exist_ok=True)
    cls = pd.read_csv(SRC5 / "classification.csv", keep_default_na=False)
    reps = pd.read_csv(SRC5 / "representatives.csv")
    anchors = pd.read_csv(SRC3 / "anchors.csv")
    trajs = pd.read_csv(SRC3 / "aligned_trajectories.csv")
    for env, df in cls.groupby("environment"):
        rep_list = list(reps[(reps.environment == env) & reps.representative].seq)
        groups = [(f"全体の軌跡・{ENV_JA[env]}", df)]
        groups += [(f"代表系列 {r}", df[df.proposed == r]) for r in rep_list]
        groups.append(("どこにも分類されない(除外)", df[df.proposed == ""]))
        a = anchors[anchors.environment == env]
        for i, (head, mem) in enumerate(groups):
            c = mem.seat.value_counts().sort_index()
            info = "  ".join(f"席{s}:{n}" for s, n in c.items()) or "(なし)"
            if head.startswith("代表系列") and len(mem):
                info += f"\n純度 {mem.truth.value_counts(normalize=True).iloc[0]:.2f}"
            fname = (
                head.split("・")[0]
                .replace("代表系列 ", "")
                .replace(" → ", "-")
                .replace("(除外)", "")
            )
            path = OUT / f"env{env}_{ENV_JA[env]}_{i}_{fname}.png"
            panel(env, head, mem, trajs, a, info, path)
            print(path.name, len(mem))


if __name__ == "__main__":
    main()

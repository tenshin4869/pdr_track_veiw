"""Step 6zd: slide figure of one route: environment 1 (no floor guide), representative route
L1 -> R1 -> R3 -> R2 (true: one seat, seat 8; the seat count overestimates it as 3 seats).

Shows only that route: its trajectories (corrected with all anchors but the last, as the
seat point of draft §6 / scripts/06_seats.py, so each line ends at its seat point), the seat
points coloured by true seat (labels only for display), their spread (1-s ellipse of the
main / cross axis) against the one-seat spread sigma. No seat count result is drawn.

Usage: uv run python scripts/06zd_slide_overcount_example.py
Needs outputs/06_seats/seat_points.csv, outputs/03_anchors/route8/{turns,anchors}.csv,
      outputs/cache/pdr.pkl
Outputs (git-ignored): outputs/06_seats/slides/endpoints_env1_L1-R1-R3-R2{,_spread}.png
"""

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from seatcount.anchors import AnchorConfig, align_points
from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.layout import SEAT_COLORS, configure_style
from seatcount.seats import describe_blocks

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
SRC3 = ROOT / "outputs" / "03_anchors" / "route8"
OUT = ROOT / "outputs" / "06_seats" / "slides"
ENV, ROUTE = 1, "L1 → R1 → R3 → R2"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SC = load("06za_seat_count")
SL = load("05c_slide_class_panels")


def corrected_paths(trial_ids) -> dict:
    """Trajectory corrected with all anchor pins but the last (same as seats.seat_point)."""
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    turns = pd.read_csv(SRC3 / "turns.csv", keep_default_na=False)
    anchors = pd.read_csv(SRC3 / "anchors.csv")
    c = {a.anchor_id: complex(a.x, a.y) for a in anchors[anchors.environment == ENV].itertuples()}
    turns = turns[turns.anchor_id != ""].sort_values("t_mid")
    paths = {}
    for tid in trial_ids:
        g = turns[turns.trial_id == tid]
        pins = [(x.t_mid, complex(x.x, x.y), c[x.anchor_id]) for x in g.itertuples()]
        tr = cache["trials"][tid]
        st = tr["steps"].iloc[: tr["end_step_index"] + 2]
        xy = align_points(st.t.to_numpy(), st[["x", "y"]].to_numpy(), pins[:-1], AnchorConfig())
        paths[tid] = np.vstack([[0.0, 0.0], xy])
    return paths


def draw(g, paths, blk, sigma, spread: bool, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 8))
    for tid, s in zip(g.trial_id, g.seat, strict=True):
        p = paths[tid]
        ax.plot(p[:, 0], p[:, 1], color=SEAT_COLORS[s], lw=1.3, alpha=0.25, zorder=2)
    ax.scatter(
        g.px,
        g.py,
        s=110,
        c=[SEAT_COLORS[s] for s in g.seat],
        edgecolors="white",
        lw=1.2,
        zorder=10,
    )
    counts = g.seat.value_counts().sort_index()
    handles = [
        Line2D([], [], marker="o", ms=12, color=SEAT_COLORS[s], mec="white", lw=0)
        for s in counts.index
    ]
    labels = [f"終点(正解 席{s}:{n} 本)" for s, n in counts.items()]
    if spread:
        ang = np.degrees(np.arctan2(blk.uy, blk.ux))
        ax.add_patch(
            Ellipse(
                (blk.cx, blk.cy),
                2 * blk.s,
                2 * blk.w,
                angle=ang,
                fill=False,
                ec="black",
                lw=3,
                ls="--",
                zorder=11,
            )
        )
        ax.add_patch(
            Ellipse(
                (blk.cx, blk.cy),
                2 * sigma,
                2 * sigma,
                fill=False,
                ec="#0072B2",
                lw=3,
                ls=":",
                zorder=11,
            )
        )
        handles += [
            Line2D([], [], color="black", lw=3, ls="--"),
            Line2D([], [], color="#0072B2", lw=3, ls=":"),
        ]
        labels += [
            f"終点の広がり\n(主軸方向 s = {blk.s:.2f} m)",
            f"1 席分のばらつき\n(σ = {sigma:.2f} m)",
        ]
    SL.draw_layout_big(ax)
    ax.set_xlim(-0.8, 8.5)
    ax.set_ylim(-1.3, 4.0)
    ax.set_title(
        f"指示なし・代表系列 L1→R1→R3→R2(n={len(g)})",
        fontsize=SL.FS_TITLE,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("x [m]", fontsize=SL.FS_AXIS, fontweight="bold")
    ax.set_ylabel("y [m]", fontsize=SL.FS_AXIS, fontweight="bold")
    ax.tick_params(labelsize=SL.FS_TICK, width=1.5, length=6)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")
    for sp in ax.spines.values():
        sp.set_linewidth(1.5)
    leg = ax.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=17,
        frameon=False,
        labelspacing=1.0,
    )
    for t in leg.get_texts():
        t.set_fontweight("bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_style()
    OUT.mkdir(parents=True, exist_ok=True)
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    g = pts[(pts.environment == ENV) & (pts.route == ROUTE)]
    xy = g[["px", "py"]].to_numpy()
    blk = describe_blocks({ROUTE: xy}).iloc[0]
    paths = corrected_paths(g.trial_id)
    gap = max(np.hypot(*(paths[t][-1] - p)) for t, p in zip(g.trial_id, xy, strict=True))
    assert gap < 1e-6, f"path end differs from seat point by {gap}"
    sigma = SC.SETTINGS["G"].sigma_m
    draw(g, paths, blk, sigma, False, OUT / "endpoints_env1_L1-R1-R3-R2.png")
    draw(g, paths, blk, sigma, True, OUT / "endpoints_env1_L1-R1-R3-R2_spread.png")
    print("n", len(g), "s", round(blk.s, 3), "w", round(blk.w, 3))


if __name__ == "__main__":
    main()

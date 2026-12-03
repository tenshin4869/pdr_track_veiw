"""Step 6zc: slide figures of the seat count result (proposed: k by evenly spaced clouds).

Same style as scripts/05c_slide_class_panels.py (large bold text, one figure per image).
- topview_env{e}_<guide>.png : seat points per representative route, estimated seats
  (diamonds; one per seat after hand sharing, ring = seat shared by two routes), true seats
  = numbered chairs of the room (labels used only for display / evaluation)
- counts.png : seats per furniture type, truth vs estimate, both environments
Runs the estimation of scripts/06za_seat_count.py (setting G) via its run_env.
Environment 1 = no floor guide (指示なし), environment 2 = floor guide (指示あり).

Usage: uv run python scripts/06zc_slide_seat_results.py
Needs outputs/06_seats/seat_points.csv
Outputs (git-ignored): outputs/06_seats/slides/
"""

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from seatcount.layout import configure_style

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "slides"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SC = load("06za_seat_count")  # estimation (run_env, SETTINGS)
SL = load("05c_slide_class_panels")  # slide style (draw_layout_big, font sizes)
ENV_JA = {1: "指示なし", 2: "指示あり"}
TRUE_SEATS = {"counter": 4, "table": 4}  # experiment room: counter 1-4, table 5-8
ROUTE_COL = ["#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#CC79A7"]


def bold_ticks(ax) -> None:
    ax.tick_params(labelsize=SL.FS_TICK, width=1.5, length=6)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")
    for sp in ax.spines.values():
        sp.set_linewidth(1.5)


def topview(env, g, routes, out, path) -> None:
    fig, ax = plt.subplots(figsize=(13, 8))
    handles, labels = [], []
    for i, rr in enumerate(routes.itertuples()):
        col = ROUTE_COL[i % len(ROUTE_COL)]
        m = g[g.route == rr.route]
        ax.scatter(m.px, m.py, s=34, color=col, alpha=0.7, lw=0, zorder=2)
        c = out[out.route == rr.route].sort_values("peak")
        if len(c) > 1:
            ax.plot(c.x, c.y, "-", color=col, lw=8, alpha=0.5, zorder=3)
        ax.scatter(
            c.x, c.y, s=480, marker="D", color=col, alpha=0.9, edgecolors="black", lw=2, zorder=9
        )
        handles.append(Line2D([], [], color=col, marker="D", ms=14, mec="black", lw=0))
        labels.append(f"{rr.route.replace(' → ', '→')}\n  推定 {rr.k} 席(正解 {rr.k_true})")
    shared = out.groupby("seat_id").filter(lambda m: len(m) > 1).drop_duplicates("seat_id")
    ax.scatter(
        shared.seat_x,
        shared.seat_y,
        s=1500,
        facecolors="none",
        edgecolors="black",
        lw=3.5,
        zorder=10,
    )
    SL.draw_layout_big(ax)
    for t in list(ax.texts):  # no furniture names on this figure (user, 2026-11-25)
        if t.get_text() in {"カウンター", "未使用", "テーブル"}:
            t.remove()
    for t in ax.texts:  # seat numbers stay readable on top of the estimated seats
        if t.get_text() in {str(s) for s in range(1, 9)}:
            t.set_zorder(12)
            t.set_bbox(dict(fc="white", ec="black", lw=2, boxstyle="circle,pad=0.15", alpha=0.85))
    handles += [
        Line2D([], [], marker="o", ms=22, mfc="none", mec="black", mew=3.5, lw=0),
        Line2D([], [], marker="o", ms=16, mfc="white", mec="black", mew=2.5, lw=0),
    ]
    labels += ["2 系列で共有\n(1 席に統合)", "正解の席(番号)"]
    n_est = out.seat_id.nunique()
    ax.set_xlim(-1.5, 8.5)
    ax.set_ylim(-2.5, 6.0)
    ax.set_title(
        f"座席推定の結果・{ENV_JA[env]}:推定 {n_est} 席/正解 8 席",
        fontsize=SL.FS_TITLE,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("x [m]", fontsize=SL.FS_AXIS, fontweight="bold")
    ax.set_ylabel("y [m]", fontsize=SL.FS_AXIS, fontweight="bold")
    bold_ticks(ax)
    leg = ax.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=16,
        frameon=False,
        labelspacing=0.9,
        title="代表系列(◆ = 推定した席)",
        title_fontsize=16,
    )
    leg.get_title().set_fontweight("bold")
    for t in leg.get_texts():
        t.set_fontweight("bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def type_counts(routes: pd.DataFrame, out: pd.DataFrame) -> dict:
    """Seats per type = sum of k minus shares (a shared seat is counted for route_a's type)."""
    typ = dict(zip(routes.route, routes.seat_type, strict=True))
    est = {t: int(routes[routes.seat_type == t].k.sum()) for t in TRUE_SEATS}
    for _, m in out.groupby("seat_id"):
        if len(m) > 1:
            est[typ[m.route.iloc[0]]] -= len(m) - 1
    return est


def counts_figure(est: dict, path: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True)
    w = 0.38
    x = np.arange(3)
    for ax, env in zip(axs, (1, 2), strict=True):
        e = est[env]
        truth = [TRUE_SEATS["counter"], TRUE_SEATS["table"], sum(TRUE_SEATS.values())]
        pred = [e["counter"], e["table"], e["counter"] + e["table"]]
        for vals, dx, lab, col in (
            (truth, -w / 2, "正解", "#555555"),
            (pred, w / 2, "推定", "#009E73"),
        ):
            bars = ax.bar(x + dx, vals, w, label=lab, color=col, edgecolor="black", lw=1.5)
            for b_ in ax.bar_label(bars, padding=3, fontsize=20):
                b_.set_fontweight("bold")
        ax.set_xticks(x, ["カウンター", "テーブル", "店全体"])
        ax.set_title(ENV_JA[env], fontsize=SL.FS_TITLE, fontweight="bold", pad=10)
        ax.set_ylim(0, 11)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        bold_ticks(ax)
        ax.tick_params(axis="x", labelsize=SL.FS_AXIS)
    axs[0].set_ylabel("席数", fontsize=SL.FS_AXIS, fontweight="bold")
    h, lab = axs[0].get_legend_handles_labels()
    leg = fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=20)
    for t in leg.get_texts():
        t.set_fontweight("bold")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_style()
    OUT.mkdir(parents=True, exist_ok=True)
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    cfg = SC.SETTINGS["G"]
    est = {}
    for env, g in pts.groupby("environment"):
        routes, _shares, out, _res, _b, _missed = SC.run_env(g, cfg)
        topview(env, g, routes, out, OUT / f"topview_env{env}_{ENV_JA[env]}.png")
        est[env] = type_counts(routes, out)
        print(env, est[env], "total", out.seat_id.nunique())
    counts_figure(est, OUT / "counts.png")


if __name__ == "__main__":
    main()

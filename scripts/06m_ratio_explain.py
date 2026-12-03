"""Step 6m: what the ratio d / (s1 + s2) means, and where the thresholds sit (explanation).

Top: each block drawn as a horizontal tile (dark = +-1 sd, about 68 % of its points; light =
+-2 sd, about 95 %) and, for ratios 0.25 ... 3, how much of the tiles the two blocks share
and the resulting judgement (dark parts shared -> crowded, only light parts -> row candidate,
nothing -> separate). Bottom: the ratio of every real route pair (both environments) on one
axis, coloured by true furniture (evaluation only), with the thresholds.
Usage: uv run python scripts/06m_ratio_explain.py
Needs outputs/06_seats/seat_type/relations.csv, groups.csv (scripts/06l_seat_type.py).
Output (git-ignored): outputs/06_seats/ratio_explain.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

from seatcount.layout import configure_style
from seatcount.seats import SeatTypeConfig

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats"
COL = {"counter": "#0072B2", "table": "#D55E00", "mixed": "#888888"}
A_COL, B_COL = "#0072B2", "#E69F00"
SHARE_COL = "#7b3fa0"
JUDGE = {
    "crowded": ("密集", "#a3420a", "#fbe3d3"),
    "row": ("一列の候補", "#0b5f99", "#dcecf8"),
    "separate": ("別々", "#444444", "#eeeeee"),
}
CASES = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]


def tile(ax, cx, y, s, col, h=0.32) -> None:
    """One block as a tile: light = +-2 sd, dark = +-1 sd, black tick = representative point."""
    ax.add_patch(Rectangle((cx - 2 * s, y - h / 2), 4 * s, h, fc=col, alpha=0.25, ec=col, lw=1))
    ax.add_patch(Rectangle((cx - s, y - h / 2), 2 * s, h, fc=col, alpha=0.85, ec="k", lw=1))
    ax.plot([cx, cx], [y - h / 2 - 0.06, y + h / 2 + 0.06], c="k", lw=2.5)


def legend_panel(ax) -> None:
    """How one block becomes a tile."""
    rng = np.random.default_rng(1)
    p = rng.normal((0, 0), (1.0, 0.18), (400, 2))
    ax.scatter(p[:, 0], p[:, 1] + 0.75, s=5, c=A_COL, alpha=0.5)
    tile(ax, 0, 0, 1.0, A_COL, h=0.4)
    for x0, x1, yy, txt in (
        (-1, 1, -0.42, "濃い部分 = ±1σ(点の約 7 割)"),
        (-2, 2, -0.78, "薄い部分まで = ±2σ(点の約 95 %)"),
    ):
        ax.annotate("", (x0, yy), (x1, yy), arrowprops=dict(arrowstyle="<->", lw=1.5))
        ax.text(0, yy - 0.08, txt, ha="center", va="top", fontsize=12)
    ax.text(2.4, 0.75, "1 つの代表系列の席の点", va="center", fontsize=12, color=A_COL)
    ax.text(2.4, 0.0, "→ タイルで表す(縦線 = 代表点)", va="center", fontsize=12)
    ax.set_xlim(-2.6, 7.5)
    ax.set_ylim(-1.25, 1.25)
    ax.axis("off")
    ax.set_title("① ブロックをタイルで表す", loc="left", fontsize=15, weight="bold")


def rule_panel(ax, cfg: SeatTypeConfig) -> None:
    """The three judgements in words."""
    ax.axis("off")
    ax.set_title("② 判定のきまり", loc="left", fontsize=15, weight="bold")
    rows = [
        ("crowded", f"濃い部分どうしが重なる(比 < {cfg.crowd_ratio:g})", "→ テーブルの手がかり"),
        (
            "row",
            f"薄い部分だけ重なる({cfg.crowd_ratio:g} ≤ 比 < {cfg.row_ratio:g})",
            f"→ 向きの差 < {cfg.row_angle_deg:g}° なら一列(カウンターの手がかり)",
        ),
        ("separate", f"どこも重ならない(比 ≥ {cfg.row_ratio:g})", "→ 別の家具"),
    ]
    for i, (k, cond, mean) in enumerate(rows):
        ja, fg, bg = JUDGE[k]
        y = 0.8 - i * 0.32
        ax.add_patch(
            FancyBboxPatch(
                (0.0, y - 0.11),
                0.2,
                0.22,
                boxstyle="round,pad=0.01",
                fc=bg,
                ec=fg,
                lw=2,
                transform=ax.transAxes,
            )
        )
        ax.text(
            0.1,
            y,
            ja,
            ha="center",
            va="center",
            fontsize=15,
            weight="bold",
            color=fg,
            transform=ax.transAxes,
        )
        ax.text(0.23, y + 0.05, cond, va="center", fontsize=13, transform=ax.transAxes)
        ax.text(
            0.23, y - 0.06, mean, va="center", fontsize=12, color="#555", transform=ax.transAxes
        )


def cases_panel(ax, cfg: SeatTypeConfig) -> None:
    """Per ratio: the two tiles, the shared parts (purple) and the judgement."""
    s = 1.0
    n = len(CASES)
    for i, r in enumerate(CASES):
        y0 = (n - 1 - i) * 1.25
        d = 2 * r * s
        k = "crowded" if r < cfg.crowd_ratio else "row" if r < cfg.row_ratio else "separate"
        ja, fg, bg = JUDGE[k]
        ax.add_patch(Rectangle((-3.6, y0 - 0.55), 18.4, 1.1, fc=bg, ec="none", alpha=0.6))
        # shared x-ranges: light (+-2 sd) and dark (+-1 sd)
        for lo, hi, al in ((d - 2 * s, 2 * s, 0.18), (d - s, s, 0.55)):
            if hi > lo:
                ax.add_patch(
                    Rectangle((lo, y0 - 0.45), hi - lo, 0.9, fc=SHARE_COL, alpha=al, ec="none")
                )
        if np.isclose(d, 2 * s) or np.isclose(d, 4 * s):  # boundary: edges just touch
            x = s if np.isclose(d, 2 * s) else 2 * s
            ax.plot([x, x], [y0 - 0.5, y0 + 0.5], c=SHARE_COL, lw=3, ls="--")
        tile(ax, 0, y0 + 0.2, s, A_COL)
        tile(ax, d, y0 - 0.2, s, B_COL)
        ax.text(-3.4, y0, f"比 = {r:g}", va="center", fontsize=15, weight="bold")
        core = max(0.0, 1 - r) * 100
        outer = max(0.0, 1 - r / 2) * 100
        if np.isclose(r, cfg.crowd_ratio):
            note = "濃い部分の端どうしが接する(境目)"
        elif np.isclose(r, cfg.row_ratio):
            note = "薄い部分の端どうしが接する(境目)"
        else:
            note = f"濃い部分の共有 {core:.0f} %・薄い部分まで {outer:.0f} %"
        ax.text(8.6, y0 + 0.17, note, va="center", fontsize=12)
        ax.text(8.6, y0 - 0.22, f"→ {ja}", va="center", fontsize=15, weight="bold", color=fg)
    ax.set_xlim(-3.6, 14.8)
    ax.set_ylim(-0.7, (n - 1) * 1.25 + 0.7)
    ax.axis("off")
    ax.set_title(
        "③ 比を変えると、2 つのタイルがどれだけ共有するか(青 = ブロック 1、橙 = ブロック 2、"
        "紫 = 共有している範囲:濃い紫 = 濃い部分どうし、薄い紫 = 薄い部分まで)",
        loc="left",
        fontsize=14,
        weight="bold",
    )


def real_panel(ax, cfg: SeatTypeConfig) -> None:
    rel = pd.read_csv(OUT / "seat_type" / "relations.csv")
    grp = pd.read_csv(OUT / "seat_type" / "groups.csv")
    truth = {(e, r): t for e, r, t in zip(grp.environment, grp.route, grp.truth, strict=True)}
    a, b = cfg.crowd_ratio, cfg.row_ratio
    ax.axvspan(0, a, color=JUDGE["crowded"][2], alpha=0.8)
    ax.axvspan(a, b, color=JUDGE["row"][2], alpha=0.8)
    ax.axvspan(b, 5.2, color=JUDGE["separate"][2], alpha=0.6)
    for x, lab in ((a, f"a = {a:g}"), (b, f"b = {b:g}")):
        ax.axvline(x, color="k", lw=1.5)
        ax.text(x + 0.03, 0.95, lab, ha="left", fontsize=12, transform=ax.get_xaxis_transform())
    for x, k in ((a / 2, "crowded"), ((a + b) / 2, "row"), (3.5, "separate")):
        ja, fg, _ = JUDGE[k]
        ax.text(
            x,
            0.85,
            ja,
            ha="center",
            fontsize=13,
            color=fg,
            weight="bold",
            transform=ax.get_xaxis_transform(),
        )
    for _, e in rel.iterrows():
        ta, tb = truth[(e.environment, e.route_a)], truth[(e.environment, e.route_b)]
        kind = ta if ta == tb else "mixed"
        y = {"table": 0.3, "counter": 0.55, "mixed": 0.12}[kind] + (
            0.04 if e.environment == 2 else 0
        )
        ax.scatter(
            e.ratio,
            y,
            s=110,
            c=COL[kind],
            edgecolors="k",
            zorder=5,
            marker="o" if e.environment == 1 else "s",
        )
    for kind, lab in (
        ("table", "テーブルどうしの組"),
        ("counter", "カウンターどうしの組"),
        ("mixed", "違う家具の組"),
    ):
        ax.scatter([], [], s=100, c=COL[kind], edgecolors="k", label=lab)
    ax.scatter([], [], s=100, c="w", edgecolors="k", label="○ 環境1 / □ 環境2")
    ax.set_xlim(0, 5.2)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("比 d ÷ (s₁ + s₂)")
    ax.legend(loc="lower right", fontsize=11)
    ax.set_title(
        "④ 実データの全ての組の比(色 = 正解の家具、評価用):テーブルの組は密集、"
        "カウンターの組は一列の候補、違う家具の組は別々に入る",
        loc="left",
        fontsize=14,
        weight="bold",
    )


def main() -> None:
    configure_style()
    cfg = SeatTypeConfig()
    fig = plt.figure(figsize=(20, 21))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.55, 2.0, 0.75], hspace=0.22, wspace=0.05)
    legend_panel(fig.add_subplot(gs[0, 0]))
    rule_panel(fig.add_subplot(gs[0, 1]), cfg)
    cases_panel(fig.add_subplot(gs[1, :]), cfg)
    real_panel(fig.add_subplot(gs[2, :]), cfg)
    fig.subplots_adjust(top=0.97, bottom=0.04, left=0.03, right=0.98)
    fig.savefig(OUT / "ratio_explain.png", dpi=70, bbox_inches="tight")


if __name__ == "__main__":
    main()

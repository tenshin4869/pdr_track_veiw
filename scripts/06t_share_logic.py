"""Step 6t: share distance from reasoning (explanation, no data).

Under the hand-to-hand rule, the two end candidates that meet are either the SAME seat
(expected distance 0) or NEIGHBOURING seats (expected distance = the seat pitch of the type).
Both are seen through the same PDR error, so the boundary that misjudges the fewest pairs
(equal error, equal chance) is the midpoint: share distance = pitch / 2. Sigma only says how
often the decision fails. Schematic in units of the pitch; sigma/pitch is an example value.
Usage: uv run python scripts/06t_share_logic.py
Output (git-ignored): outputs/06_seats/hand_share/share_logic.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.stats import norm

from seatcount.layout import configure_style

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "hand_share"
A_COL, B_COL = "#0072B2", "#E69F00"


def block(ax, x0, n, y, col, label):
    for i in range(n):
        ax.add_patch(Rectangle((x0 + i - 0.42, y - 0.3), 0.84, 0.6, fc=col, alpha=0.8, ec="k"))
    ax.text(x0 - 0.7, y, label, ha="right", va="center", fontsize=12, color=col, weight="bold")


def cases_panel(ax) -> None:
    ax.set_title(
        "① 端と端が出会うとき、ありうるのは 2 通りだけ", loc="left", fontsize=14, weight="bold"
    )
    # same seat
    block(ax, 0, 2, 3.2, A_COL, "系列 A")
    block(ax, 1, 3, 2.4, B_COL, "系列 B")
    ax.annotate("", (1, 1.95), (1, 3.65), arrowprops=dict(arrowstyle="-", ls="--", lw=1.5))
    ax.text(4.3, 2.8, "(ア)同じ席を共有している\n端どうしの距離 ≈ 0", fontsize=13, va="center")
    # neighbours
    block(ax, 0, 2, 0.9, A_COL, "系列 A")
    block(ax, 2, 3, 0.1, B_COL, "系列 B")
    ax.annotate("", (1, -0.5), (2, -0.5), arrowprops=dict(arrowstyle="<->", lw=1.5))
    ax.text(1.5, -0.75, "Δ(席の間隔)", ha="center", va="top", fontsize=12)
    ax.text(5.3, 0.5, "(イ)隣り合う別の席\n端どうしの距離 ≈ Δ", fontsize=13, va="center")
    ax.set_xlim(-1.8, 8)
    ax.set_ylim(-1.4, 4.1)
    ax.set_aspect("equal")
    ax.axis("off")


def dist_panel(ax, ratio=0.6) -> None:
    sd = np.sqrt(2) * ratio  # difference of two errors, in units of the pitch
    x = np.linspace(-2, 3, 600)
    f0, f1 = norm.pdf(x, 0, sd), norm.pdf(x, 1, sd)
    ax.plot(x, f0, c="#1f7a4d", lw=2.5, label="(ア)同じ席:中心 0")
    ax.plot(x, f1, c="#a3342a", lw=2.5, label="(イ)隣の席:中心 Δ")
    ax.axvline(0.5, c="k", lw=2)
    ax.text(0.52, f0.max() * 1.02, "共有の距離 = Δ / 2", fontsize=13, weight="bold")
    ax.fill_between(x, f0, where=x > 0.5, color="#1f7a4d", alpha=0.25)
    ax.fill_between(x, f1, where=x < 0.5, color="#a3342a", alpha=0.25)
    err = norm.sf(0.5 / sd)
    ax.text(
        1.6,
        f0.max() * 0.55,
        f"塗った部分 = 判定を誤る割合\n例:σ = {ratio:g}Δ のとき 各 {err * 100:.0f} %\n"
        "(σ が Δ に比べて小さいほど減る)",
        fontsize=12,
    )
    ax.set_xticks([0, 0.5, 1], ["0", "Δ/2", "Δ"])
    ax.set_yticks([])
    ax.set_xlabel("端どうしの距離(列の方向)")
    ax.legend(loc="upper left", fontsize=11)
    ax.set_title(
        "② どちらも同じ PDR 誤差でぶれる → 誤りが最も少ない境目は真ん中 Δ/2",
        loc="left",
        fontsize=14,
        weight="bold",
    )


def type_panel(ax) -> None:
    ax.axis("off")
    ax.set_title(
        "③ 席種で値が変わる理由 = 隣の席までの距離 Δ が席種で違う",
        loc="left",
        fontsize=14,
        weight="bold",
    )
    rows = [
        (
            "カウンター",
            "隣の席は列に沿って 1 方向",
            "Δ_カウンター = 隣の席との間隔",
            "Δ_カウンター / 2",
        ),
        (
            "テーブル",
            "隣の席は 横(同じ辺)と 向かい(反対の辺)",
            "Δ_テーブル = 違う席どうしの最も近い距離\n(横の間隔と向かいの間隔の小さい方)",
            "Δ_テーブル / 2",
        ),
    ]
    for i, (t, near, d, th) in enumerate(rows):
        y = 0.72 - i * 0.42
        ax.text(0.0, y, t, fontsize=14, weight="bold", transform=ax.transAxes, va="center")
        ax.text(0.17, y + 0.08, near, fontsize=12, transform=ax.transAxes, va="center")
        ax.text(0.17, y - 0.06, d, fontsize=12, transform=ax.transAxes, va="center")
        ax.text(
            0.75,
            y,
            f"共有の距離 = {th}",
            fontsize=13,
            weight="bold",
            color="#0b5f99",
            transform=ax.transAxes,
            va="center",
        )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    fig = plt.figure(figsize=(22, 13))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.55], hspace=0.25, wspace=0.12)
    cases_panel(fig.add_subplot(gs[0, 0]))
    dist_panel(fig.add_subplot(gs[0, 1]))
    type_panel(fig.add_subplot(gs[1, :]))
    fig.suptitle("共有の距離を理屈から決める(データは使わない)", fontsize=17, x=0.01, ha="left")
    fig.savefig(OUT / "share_logic.png", dpi=65, bbox_inches="tight")


if __name__ == "__main__":
    main()

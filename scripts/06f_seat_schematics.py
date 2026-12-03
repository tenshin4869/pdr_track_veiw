"""Step 6f: schematics for the seat-counting explanation page (no data).

spread_schematic.png - one route with 1 / 2 / 3 seats: each seat's points spread by the PDR
  error (sigma); overlapping seats make one wider hill; k is read back from the width.
hands_schematic.png  - joining blocks: end seats shared hand to hand, same-side not joined,
  a 1 x 1 block attaches from any side (the failure case).
Usage: uv run python scripts/06f_seat_schematics.py
Outputs (git-ignored): outputs/06_seats/{spread_schematic.png, hands_schematic.png}
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from scipy.stats import norm

from seatcount.layout import configure_style

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats"
SIGMA, PITCH = 0.5, 0.9
SEAT_COLS = ["#0072B2", "#E69F00", "#009E73"]


def spread_schematic() -> None:
    xs = np.linspace(-2.6, 2.6, 500)
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.6), sharey=True)
    for ax, k in zip(axes, (1, 2, 3), strict=True):
        centres = (np.arange(k) - (k - 1) / 2) * PITCH
        total = np.zeros_like(xs)
        for j, c in enumerate(centres):
            y = norm.pdf(xs, c, SIGMA) / k
            total += y
            ax.fill_between(xs, y, color=SEAT_COLS[j], alpha=0.25)
            ax.plot(xs, y, c=SEAT_COLS[j], lw=1.5)
            ax.axvline(c, color=SEAT_COLS[j], ls=":", lw=1.2)
            ax.text(c, -0.07, f"席{j + 1}", ha="center", color=SEAT_COLS[j], fontsize=12)
        ax.plot(xs, total, c="k", lw=2.6, label="経路全体の点の分布")
        sd = np.sqrt(SIGMA**2 + PITCH**2 * (k**2 - 1) / 12)
        ax.annotate(
            "", xy=(sd, 0.03), xytext=(-sd, 0.03), arrowprops=dict(arrowstyle="<->", lw=1.8)
        )
        ax.text(0, 0.045, f"広がり(標準偏差)= {sd:.2f} m", ha="center", fontsize=12)
        ax.set_title(f"{k} 席の経路", loc="left", fontsize=15)
        ax.set_ylim(-0.1, 0.9)
        ax.set_yticks([])
        ax.set_xlabel("主軸に沿った位置 [m]")
        ax.legend(loc="upper right", fontsize=10)
    fig.suptitle(
        f"1 席分の広がり σ = {SIGMA} m、席の間隔 Δ = {PITCH} m のとき:"
        "席が増えるほど山は 1 つのまま横に広がる\n"
        "逆に、広がりから席数を求める:k = √(1 + 12 ×(広がり² − σ²)÷ Δ²)",
        fontsize=15,
        y=1.04,
    )
    fig.tight_layout()
    fig.savefig(OUT / "spread_schematic.png", dpi=80, bbox_inches="tight")
    plt.close(fig)


def block(ax, x0, y, k, color, label, pitch=0.9):
    xs = x0 + np.arange(k) * pitch
    ax.add_patch(
        FancyBboxPatch(
            (xs[0] - 0.35, y - 0.22),
            (k - 1) * pitch + 0.7,
            0.44,
            boxstyle="round,pad=0.02",
            fc=color,
            alpha=0.3,
            ec=color,
            lw=2,
        )
    )
    for j, x in enumerate(xs):
        end = j in (0, k - 1)
        ax.scatter(
            x,
            y,
            s=150 if end else 70,
            marker="D" if end else "o",
            c=color,
            edgecolors="k",
            zorder=5,
        )
    ax.text(xs[0] - 0.4, y + 0.32, label, fontsize=12, color=color, weight="bold")
    return xs


def hands_schematic() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(21, 5.4))
    a, b = "#0072B2", "#009E73"
    # 1: hand to hand
    ax = axes[0]
    block(ax, 0.0, 0.0, 2, b, "経路 B(1×2)")
    block(ax, 0.95, -0.5, 3, a, "")
    ax.text(1.6, -1.0, "経路 A(1×3)", fontsize=12, color=a, weight="bold")
    ax.add_patch(plt.Circle((0.93, -0.25), 0.42, fill=False, ec="#1f7a4d", lw=2.5, ls="--"))
    ax.text(
        0.2, -1.3, "B の右端と A の左端が近い → 同じ 1 席として共有", fontsize=12, color="#1f7a4d"
    )
    ax.text(0.0, -1.75, "2 + 3 − 1 = 4 席", fontsize=15, weight="bold")
    ax.set_title("① 左手と右手:端の 1 席を共有する", loc="left", fontsize=14, color="#1f7a4d")
    # 2: same side
    ax = axes[1]
    block(ax, 0.0, 0.0, 2, b, "経路 B(1×2)")
    block(ax, 0.05, -0.6, 2, a, "経路 A(1×2)")
    ax.text(0.0, -1.75, "同じ向きに重なる → 共有しない(2 + 2 = 4 席)", fontsize=13)
    ax.set_title("② 同じ向きに伸びる組は共有しない", loc="left", fontsize=14, color="#7b3fa0")
    # 3: 1x1 failure
    ax = axes[2]
    block(ax, 0.0, 0.0, 2, a, "席8 のブロック(1×2、本当は 1 席)")
    block(ax, 0.1, -0.5, 1, b, "席7 のブロック(1×1)")
    ax.text(
        0.0,
        -1.3,
        "1×1 は両端が同じ点なので、どの向きからでも付く\n→ 終点が近ければ別の席でも共有してしまう",
        fontsize=12,
        color="#a3342a",
    )
    ax.set_title("③ 失敗例:1×1 のブロックが横から付く", loc="left", fontsize=14, color="#a3342a")
    for ax in axes:
        ax.set_xlim(-0.8, 3.9)
        ax.set_ylim(-2.0, 0.7)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle(
        "組み立て:ブロックの端(◆)どうしが、しきい値より近いときに 1 席を共有する",
        fontsize=15,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUT / "hands_schematic.png", dpi=80, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    spread_schematic()
    hands_schematic()


if __name__ == "__main__":
    main()

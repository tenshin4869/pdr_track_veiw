"""Experiment-room layout (ground truth).

Used ONLY for evaluation and visualization. Never pass these values to estimation code.
Coordinates in metres; origin = walking start point, +x right, +y up.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

# Target seats 1-8 (seat 1-4: counter, 5-8: table).
SEATS: dict[int, tuple[float, float]] = {
    1: (2.43, 3.00),
    2: (3.33, 3.00),
    3: (4.23, 3.00),
    4: (5.13, 3.00),
    5: (5.10, 1.50),
    6: (5.80, 1.50),
    7: (5.10, 0.50),
    8: (5.80, 0.50),
}
SEAT_FURNITURE: dict[int, str] = {s: "counter" for s in (1, 2, 3, 4)} | {
    s: "table" for s in (5, 6, 7, 8)
}

# Furniture rectangles (lower-left x, y, width, height). Depths are schematic, not surveyed.
COUNTER = (2.00, 3.30, 3.60, 0.55)
TARGET_TABLE = (4.85, 0.70, 1.30, 0.60)
UNUSED_TABLE = (2.55, 0.70, 1.30, 0.60)
LEFT_STRUCTURE = (0.04, 0.60, 0.32, 3.25)
UNUSED_CHAIRS = [(2.88, 1.50), (3.52, 1.50), (2.88, 0.50), (3.52, 0.50)]
CHAIR_RADIUS = 0.16

# Okabe-Ito based palette, one colour per seat.
SEAT_COLORS = {
    1: "#0072B2",
    2: "#E69F00",
    3: "#009E73",
    4: "#CC79A7",
    5: "#56B4E9",
    6: "#D55E00",
    7: "#666666",
    8: "#882255",
}


def configure_style() -> None:
    """Use a Japanese-capable font so Japanese labels render on Windows."""
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False


def draw_layout(ax, target_seat: int | None = None) -> None:
    """Draw furniture, chairs and seat numbers on ``ax`` (equal aspect, metres)."""
    for x, y, w, h in (COUNTER, UNUSED_TABLE, TARGET_TABLE, LEFT_STRUCTURE):
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="black", lw=2.0, zorder=6))
    # Unused table: grey hatch so it is visually distinct from the target table.
    x, y, w, h = UNUSED_TABLE
    ax.add_patch(
        Rectangle((x, y), w, h, facecolor="#eeeeee", edgecolor="none", hatch="//", zorder=5)
    )
    ax.text(3.8, 3.575, "カウンター", ha="center", va="center", fontsize=10, zorder=8)
    ax.text(
        3.2,
        1.0,
        "未使用",
        ha="center",
        va="center",
        fontsize=9,
        zorder=8,
        bbox=dict(facecolor="white", edgecolor="none", pad=1),
    )
    ax.text(5.5, 1.0, "テーブル", ha="center", va="center", fontsize=9, zorder=8)
    for cx, cy in UNUSED_CHAIRS:
        ax.add_patch(
            Circle((cx, cy), CHAIR_RADIUS, fill=False, edgecolor="#888888", lw=1.5, zorder=7)
        )
    for seat, (cx, cy) in SEATS.items():
        ax.add_patch(
            Circle((cx, cy), CHAIR_RADIUS, facecolor="white", edgecolor="black", lw=2.0, zorder=7)
        )
        ax.text(
            cx, cy, str(seat), ha="center", va="center", fontweight="bold", fontsize=9, zorder=8
        )
        if target_seat == seat:
            ax.add_patch(
                Circle((cx, cy), 0.23, fill=False, edgecolor=SEAT_COLORS[seat], lw=2, zorder=8)
            )
    ax.scatter([0], [0], c="black", marker="+", s=100, zorder=9)
    ax.annotate("原点 (0, 0)", (0, 0), xytext=(6, -16), textcoords="offset points", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")

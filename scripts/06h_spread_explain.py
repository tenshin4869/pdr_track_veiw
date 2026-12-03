"""Step 6h: how the number of seats k is computed from the spread, step by step (env 2).

Rows: the narrowest route (gives sigma), seats 2-4, seats 5-6, seat 8. Columns: (1) seat
points and their main axis, (2) positions along the main axis with the spread (sd),
(3) the computation k = sqrt(1 + 12 (sd^2 - sigma^2) / pitch^2). Labels: colours only.
Usage: uv run python scripts/06h_spread_explain.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Output (git-ignored): outputs/06_seats/spread_explain.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import SEAT_COLORS, configure_style, draw_layout
from seatcount.seats import SeatConfig, spread_counts

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats"
ENV = 2


def main() -> None:
    configure_style()
    cfg = SeatConfig()
    pts = pd.read_csv(OUT / "seat_points.csv")
    g = pts[pts.environment == ENV]
    routes = list(g.route.value_counts().index)
    res = spread_counts({r: g[g.route == r][["px", "py"]].to_numpy() for r in routes}, cfg)
    sigma = res[routes[0]]["sigma"]
    ref = min(routes, key=lambda r: res[r]["sd"])
    order = [ref] + [r for r in ("L1 → R1 → L2", "L1 → R1 → R2", "L1 → R1 → R4 → R3") if r != ref]
    fig, axes = plt.subplots(
        len(order), 3, figsize=(26, 6.2 * len(order)), gridspec_kw={"width_ratios": [1.1, 1.2, 1]}
    )
    for i, r in enumerate(order):
        m = g[g.route == r]
        xy = m[["px", "py"]].to_numpy()
        v = res[r]
        c, u = v["centre"], v["axis"]
        q = (xy - c) @ u
        sd = v["sd"]
        seats = sorted(m.seat.unique())
        true_k = int((m.seat.value_counts() >= 10).sum())
        # (1) points and main axis
        ax = axes[i, 0]
        draw_layout(ax)
        for s in seats:
            mm = (m.seat == s).to_numpy()
            ax.scatter(xy[mm, 0], xy[mm, 1], s=16, c=SEAT_COLORS[s], alpha=0.7, label=f"席{s}")
        ax.plot(*np.column_stack([c - 2.5 * u, c + 2.5 * u]), "k-", lw=2, label="主軸")
        for k in np.random.default_rng(0).choice(len(xy), size=min(15, len(xy)), replace=False):
            foot = c + q[k] * u
            ax.plot([xy[k, 0], foot[0]], [xy[k, 1], foot[1]], c="#777", lw=0.6)
        ax.set_xlim(c[0] - 3.0, c[0] + 3.0)
        ax.set_ylim(c[1] - 2.3, c[1] + 2.3)
        for t in ax.texts:  # layout labels outside the zoom must not widen the figure
            t.set_clip_on(True)
        ax.set_title(
            f"{r}(正解 {true_k} 席)\n① 席の点(最後のアンカーだけ補正しない終点)と主軸",
            loc="left",
            fontsize=12,
        )
        ax.legend(loc="upper left", fontsize=9)
        # (2) along the axis
        ax = axes[i, 1]
        bins = np.linspace(-2.5, 2.5, 41)
        ax.hist(
            [q[(m.seat == s).to_numpy()] for s in seats],
            bins=bins,
            stacked=True,
            color=[SEAT_COLORS[s] for s in seats],
            label=[f"席{s}" for s in seats],
        )
        top = ax.get_ylim()[1]
        ax.axvline(0, c="k", lw=1)
        ax.annotate(
            "", xy=(sd, top * 0.9), xytext=(-sd, top * 0.9), arrowprops=dict(arrowstyle="<->", lw=2)
        )
        ax.text(0, top * 0.94, f"広がり(標準偏差)= {sd:.2f} m", ha="center", fontsize=13)
        ax.set_xlabel("主軸の上の位置 [m](0 = 点の平均)")
        ax.set_ylabel("点の数")
        ax.set_title("② 主軸に並べた位置と、その広がり", loc="left", fontsize=12)
        ax.legend(loc="upper right", fontsize=9)
        # (3) computation
        ax = axes[i, 2]
        ax.axis("off")
        d = cfg.seat_pitch_m
        inner = 12 * (sd**2 - sigma**2) / d**2
        ok = v["k"] == true_k
        lines = [
            ("③ 計算", 15, "bold", "k"),
            (f"広がり² = {sd:.2f}² = {sd**2:.3f}", 13, "normal", "k"),
            (f"σ² = {sigma:.2f}² = {sigma**2:.3f}(1 席ぶんの広がり)", 13, "normal", "k"),
            (
                f"席の並びによる広がり² = {sd**2:.3f} − {sigma**2:.3f} = {sd**2 - sigma**2:.3f}",
                13,
                "normal",
                "k",
            ),
            (f"12 × {sd**2 - sigma**2:.3f} ÷ {d}² = {inner:.2f}", 13, "normal", "k"),
            (f"k = √(1 + {inner:.2f}) = {np.sqrt(1 + inner):.2f}", 13, "normal", "k"),
            (
                f"四捨五入 → {v['k']} 席(正解 {true_k} 席)",
                15,
                "bold",
                "#1f7a4d" if ok else "#a3342a",
            ),
        ]
        if r == ref:
            lines.insert(1, ("この環境でいちばん広がりが小さい経路", 12, "normal", "#555"))
            lines.insert(2, (f"→ 1 席とみなし、σ = {sigma:.2f} m とする", 12, "bold", "#0b5f99"))
        for n, (txt, fs, w, col) in enumerate(lines):
            ax.text(
                0.0, 0.95 - n * 0.11, txt, fontsize=fs, weight=w, color=col, transform=ax.transAxes
            )
    fig.suptitle(
        f"環境{ENV}:広がりから席数 k を求める手順"
        f"(席の間隔 Δ = {cfg.seat_pitch_m} m は仮の値、色 = 正解の席)",
        fontsize=17,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(OUT / "spread_explain.png", dpi=65, bbox_inches="tight")


if __name__ == "__main__":
    main()

"""Step 10b: step-by-step figures of the seat count per route by evenly spaced clouds.

Uses one real route (environment 1, table, L1 -> R1 -> R2; true seats 5 and 6, labels only
colour the points) and the library functions seats.describe_blocks / fit_grid_clouds / grid_k.
step1_points.png : seat points of the route in the room, main axis
step2_axis.png   : the points on the main axis (1-D) and the one-seat cloud
step3_combs.png  : evenly spaced clouds k = 1, 2, 3 fitted (position and shares free)
step4_bic.png    : fit (log-likelihood), penalty k ln n and BIC per k
step5_result.png : chosen k, its shares and seat candidates in the room

Usage: uv run python scripts/10b_grid_steps_figure.py
Outputs (git-ignored): outputs/10_k_methods/steps/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from seatcount.layout import configure_style, draw_layout
from seatcount.seats import block_candidates, describe_blocks, fit_grid_clouds, grid_k

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "10_k_methods" / "steps"
SIGMA = 0.5745  # one-seat spread, calibration 2026-11-06 (provisional)
PITCH = 0.6 * 1.12  # table pitch: real 0.6 m (provisional) x PDR stretch 1.12
MAX_K = 3
ENV, ROUTE = 1, "L1 → R1 → R2"
SEAT_COL = {5: "#0072B2", 6: "#E69F00"}
OTHER = "#999999"
CLOUD_COL = ["#009E73", "#CC79A7", "#56B4E9"]


def main():
    configure_style()
    OUT.mkdir(parents=True, exist_ok=True)
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    g = pts[(pts.environment == ENV) & (pts.route == ROUTE)]
    xy = g[["px", "py"]].to_numpy()
    seat = g.seat.to_numpy()
    blk = describe_blocks({ROUTE: xy}).iloc[0]
    c, u = np.array([blk.cx, blk.cy]), np.array([blk.ux, blk.uy])
    x = (xy - c) @ u
    n = len(x)
    cols = [SEAT_COL.get(s, OTHER) for s in seat]

    # step 1: room
    fig, ax = plt.subplots(figsize=(7, 6))
    draw_layout(ax)
    ax.scatter(xy[:, 0], xy[:, 1], c=cols, s=18, zorder=8, edgecolor="white", lw=0.4)
    ax.plot(*np.array([c - 2 * u, c + 2 * u]).T, color="black", lw=2, zorder=9)
    ax.annotate(
        "主軸(いちばん伸びている向き)",
        c + 2 * u,
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=10,
        zorder=10,
    )
    ax.scatter(*c, marker="+", s=200, color="black", zorder=10)
    ax.set_xlim(c[0] - 3, c[0] + 3)
    ax.set_ylim(c[1] - 3, c[1] + 3)
    ax.set_title(
        f"環境{ENV} テーブル {ROUTE}:席の点 {n} 本(青 = 席5、橙 = 席6、灰 = 他)", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(OUT / "step1_points.png", dpi=150)
    plt.close(fig)

    bins = np.arange(-2.6, 2.61, 0.2)
    grid = np.linspace(-2.6, 2.6, 500)
    scale = n * 0.2

    def hist(ax):
        order = [5, 6]
        data = [x[seat == s] for s in order] + [x[~np.isin(seat, order)]]
        ax.hist(data, bins=bins, stacked=True, color=[SEAT_COL[5], SEAT_COL[6], OTHER], alpha=0.45)
        ax.set_xlabel("主軸の上の位置 [m](中心 = 0)")
        ax.set_ylabel("終点の数")

    # step 2: 1-D with one-seat cloud
    fig, ax = plt.subplots(figsize=(8, 3.8))
    hist(ax)
    ax.plot(grid, scale * norm.pdf(grid, 1.3, SIGMA), color="black", lw=2)
    ax.annotate(
        "",
        (1.3 - SIGMA, scale * 0.3),
        (1.3 + SIGMA, scale * 0.3),
        arrowprops=dict(arrowstyle="<->"),
    )
    ax.text(1.3, scale * 0.33, f"1 席分の雲\n±σ = ±{SIGMA:.2f} m", ha="center", fontsize=9)
    ax.set_title("主軸の上に並べた終点と、1 席分の雲(校正実験の大きさ、見本の位置)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "step2_axis.png", dpi=150)
    plt.close(fig)

    # step 3: combs
    res = grid_k(x, SIGMA, PITCH, MAX_K)
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    fits = []
    for k, ax in zip(range(1, MAX_K + 1), axs, strict=True):
        ll, centres, shares = fit_grid_clouds(x, k, SIGMA, PITCH)
        fits.append((ll, centres, shares))
        hist(ax)
        tot = np.zeros_like(grid)
        for j in range(k):
            y = scale * shares[j] * norm.pdf(grid, centres[j], SIGMA)
            tot += y
            ax.plot(grid, y, color=CLOUD_COL[j], lw=1.5, ls="--")
            ax.text(
                centres[j], -0.9, f"{shares[j]:.0%}", ha="center", color=CLOUD_COL[j], fontsize=9
            )
        ax.plot(grid, tot, color="black", lw=2.2)
        for j in range(k - 1):
            ax.annotate(
                "",
                (centres[j], scale * 0.05),
                (centres[j + 1], scale * 0.05),
                arrowprops=dict(arrowstyle="<->", color="#555"),
            )
        ax.set_title(f"k = {k}:雲を {k} 個、間隔 Δ = {PITCH:.2f} m で並べる", fontsize=10)
        ax.set_ylim(-1.5, None)
    fig.tight_layout()
    fig.savefig(OUT / "step3_combs.png", dpi=150)
    plt.close(fig)

    # step 4: BIC
    ks = np.arange(1, MAX_K + 1)
    ll = np.array([f[0] for f in fits])
    fit_term = -2 * ll
    pen = ks * np.log(n)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, vals, ttl, col in [
        (
            axs[0],
            fit_term - fit_term[0],
            "合わなさ −2 log L(k = 1 との差)\n小さいほどよく合う",
            "#0072B2",
        ),
        (axs[1], pen, f"雲を増やす罰 k × ln n(n = {n})", "#E69F00"),
        (
            axs[2],
            res["bic"] - res["bic"][0],
            "BIC = 合わなさ + 罰(k = 1 との差)\n最も小さい k を選ぶ",
            "#009E73",
        ),
    ]:
        bars = ax.bar(ks, vals, color=col, width=0.6)
        for b_, v in zip(bars, vals, strict=True):
            ax.text(
                b_.get_x() + 0.3,
                v,
                f"{v:+.1f}" if ax is not axs[1] else f"{v:.1f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=9,
            )
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(ks, [f"k = {k}" for k in ks])
        ax.set_title(ttl, fontsize=10)
        ax.margins(y=0.25)
    best = res["k"] - 1
    axs[2].patches[best].set_edgecolor("black")
    axs[2].patches[best].set_linewidth(2.5)
    fig.tight_layout()
    fig.savefig(OUT / "step4_bic.png", dpi=150)
    plt.close(fig)

    # step 5: result in the room
    cand = block_candidates(c, u, res["k"], PITCH)
    fig, ax = plt.subplots(figsize=(7, 6))
    draw_layout(ax)
    ax.scatter(xy[:, 0], xy[:, 1], c=cols, s=14, zorder=8, alpha=0.5)
    for j, p in enumerate(cand):
        ax.scatter(
            *p,
            marker="*",
            s=420,
            color=CLOUD_COL[j],
            edgecolor="black",
            zorder=11,
            label=f"席の候補 {j + 1}(雲の割合 {res['shares'][j]:.0%})",
        )
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95).set_zorder(20)
    ax.set_xlim(c[0] - 3, c[0] + 3)
    ax.set_ylim(c[1] - 3, c[1] + 3)
    ax.set_title(f"結果:k = {res['k']}(正解 2 席)。候補は中心 ± (k − 1)Δ/2 に置く", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "step5_result.png", dpi=150)
    plt.close(fig)

    print("n", n, "s", x.std(ddof=1))
    for k, (l_, cen, sh) in enumerate(fits, 1):
        print(
            k,
            "ll",
            round(l_, 2),
            "-2ll",
            round(-2 * l_, 2),
            "pen",
            round(k * np.log(n), 2),
            "bic",
            round(res["bic"][k - 1], 2),
            "centres",
            np.round(cen, 2),
            "shares",
            np.round(sh, 2),
        )
    print("chosen k", res["k"])


if __name__ == "__main__":
    main()

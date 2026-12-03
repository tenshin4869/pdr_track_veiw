"""Step 10a: figures explaining the seat-count-per-route methods of scripts/10_k_methods.py.

fig_problem.png  : one-seat cloud vs the sum of 2-3 seat clouds (why peaks do not separate)
fig_clouds.png   : real routes, end points on the main axis, 1 cloud vs the chosen clouds
fig_chance.png   : likelihood gain of one more cloud vs what chance gives (cloud_mc)
fig_synthetic.png: share of correct k on synthetic data per method (needs synthetic.csv)
Labels (true seat) only colour the histograms; they are never used by a method.

Usage: uv run python scripts/10a_k_methods_figures.py
"""

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from seatcount.layout import configure_style

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("km", ROOT / "scripts" / "10_k_methods.py")
km = importlib.util.module_from_spec(spec)
spec.loader.exec_module(km)
OUT = km.OUT
CFG = km.KConfig()
TYPE_JA = {"counter": "カウンター", "table": "テーブル"}
SIG = CFG.sigma_m
SEAT_COL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#999999", "#F0E442"]
METHOD_COL = {
    "midpoint": "#999999",
    "cover": "#E69F00",
    "cloud_bic": "#56B4E9",
    "cloud_mc": "#0072B2",
    "grid_bic": "#009E73",
}


def fig_problem():
    x = np.linspace(-3, 3, 600)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    one = norm.pdf(x, 0, SIG)
    axs[0].fill_between(x, one, color="#0072B2", alpha=0.25)
    axs[0].plot(x, one, color="#0072B2", lw=2)
    axs[0].annotate("", (-SIG, 0.25), (SIG, 0.25), arrowprops=dict(arrowstyle="<->"))
    axs[0].text(0, 0.29, f"±σ(σ = {SIG:.2f} m)", ha="center")
    axs[0].set_title("1 席分の雲(校正実験)")
    for ax, (k, pitch, name) in zip(
        axs[1:],
        [(2, 0.672, "テーブル 2 席(間隔 0.67 m)"), (3, 1.12, "カウンター 3 席(間隔 1.12 m)")],
        strict=False,
    ):
        c = (np.arange(k) - (k - 1) / 2) * pitch
        tot = np.zeros_like(x)
        for i, ci in enumerate(c):
            y = norm.pdf(x, ci, SIG) / k
            tot += y
            ax.plot(x, y, color=SEAT_COL[i], lw=1.2, ls="--")
        ax.plot(x, tot, color="black", lw=2.2, label="終点全体(足し合わせ)")
        s = np.sqrt(SIG**2 + np.var(c))
        ax.plot(x, norm.pdf(x, 0, s), color="#D55E00", lw=1.2, ls=":", label="同じ幅の 1 つの雲")
        ax.set_title(name)
        ax.legend(fontsize=8, loc="upper right")
    for ax in axs:
        ax.set_xlabel("主軸方向の位置 [m]")
        ax.set_ylim(0, 0.9)
    axs[0].set_ylabel("密度")
    fig.tight_layout()
    fig.savefig(OUT / "fig_problem.png", dpi=150)
    plt.close(fig)


def route_x(env, route):
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    g = pts[(pts.environment == env) & (pts.route == route)]
    x = km.project(g[["px", "py"]].to_numpy())
    return x, g.seat.to_numpy()


def fig_clouds(real: pd.DataFrame):
    picks = [
        (2, 1, "L1 → R1 → L2"),
        (1, 0, "L1"),
        (1, 2, "L1 → R1 → R2"),
        (1, 3, "L1 → R1 → R3 → R2"),
    ]
    pitch_of = {"counter": 1.0 * 1.12, "table": 0.6 * 1.12}  # same provisional D as 10_k_methods
    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    grid = np.linspace(-3, 3, 600)
    for ax, (env, _, route) in zip(axs.flat, picks, strict=False):
        x, seat = route_x(env, route)
        row = real[(real.environment == env) & (real.route == route)].iloc[0]
        bins = np.arange(-3, 3.01, 0.2)
        seats = sorted(set(seat))
        ax.hist(
            [x[seat == s] for s in seats],
            bins=bins,
            stacked=True,
            density=False,
            color=[SEAT_COL[(s - 1) % 8] for s in seats],
            alpha=0.45,
            label=[f"席{s}(正解・色だけ)" for s in seats],
        )
        scale = len(x) * 0.2
        ll1, mu1, _ = km.fit_clouds(x, 1, SIG, CFG.em_iter)
        ax.plot(
            grid,
            scale * norm.pdf(grid, mu1[0, 0], SIG),
            color="#D55E00",
            lw=1.8,
            ls=":",
            label="雲 1 つ",
        )
        k = int(row.grid_bic)
        _, mu, w = km.fit_grid(x, k, SIG, pitch_of[row.seat_type], CFG.em_iter)
        tot = np.zeros_like(grid)
        for j in range(k):
            y = scale * w[j] * norm.pdf(grid, mu[j], SIG)
            tot += y
            ax.plot(grid, y, color="black", lw=1, ls="--")
        ax.plot(grid, tot, color="black", lw=2.2, label=f"等間隔の雲 {k} つ(選ばれた数)")
        ax.set_title(
            f"環境{env} {TYPE_JA[row.seat_type]}  {route}  n = {len(x)}"
            f"  正解 {row.k_true} 席 → 推定 {k} 席",
            fontsize=10,
        )
        ax.set_xlabel("主軸方向の位置 [m]")
        ax.set_ylabel("終点の数")
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_clouds.png", dpi=150)
    plt.close(fig)


def fig_chance():
    cases = [
        (2, "L1 → R1 → L2", "環境2 カウンター(正解 3 席)"),
        (2, "L1 → R1 → R2 → L3", "環境2 席7(正解 1 席)"),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    panels = []
    for env, route, name in cases:
        x, _ = route_x(env, route)
        k, trace = km.k_cloud_mc(x, CFG, seed=0, return_trace=True)
        for t in trace:
            panels.append((name, t, k))
    for ax, (name, t, _k) in zip(axs, panels[:3], strict=False):
        ax.hist(t["g_sim"], bins=30, color="#999999", alpha=0.7, label="偶然で得られる増え方")
        ax.axvline(t["limit"], color="#E69F00", lw=2, label="偶然の上限(95 %)")
        ax.axvline(t["gain"], color="#0072B2", lw=2.5, label="実際の増え方")
        ok = "追加する" if t["gain"] > t["limit"] else "追加しない"
        ax.set_title(f"{name}\n雲 {t['k']} → {t['k'] + 1} つ:{ok}", fontsize=10)
        ax.set_xlabel("当てはまりの増え方(対数尤度)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_chance.png", dpi=150)
    plt.close(fig)


def fig_synthetic():
    sy = pd.read_csv(OUT / "synthetic.csv")
    for m in km.METHODS:
        sy[m] = sy[m] == sy.k_true
    # (1) one-seat spread = sigma: accuracy vs pitch, equal / uneven shares, 2 and 3 seats
    fig, axs = plt.subplots(2, 2, figsize=(12, 7), sharey=True, sharex=True)
    d = sy[sy.factor == 1.0]
    for i, (shares, sname) in enumerate([("equal", "人数が同じ"), ("uneven", "人数が偏る")]):
        for j, k in enumerate((2, 3)):
            ax = axs[i, j]
            g = d[(d.shares == shares) & (d.k_true == k)].groupby("ratio")[km.METHODS].mean()
            for m in km.METHODS:
                ax.plot(g.index, g[m], marker="o", color=METHOD_COL[m], label=km.LABEL[m], lw=2)
            ttl = {
                (2, "equal"): "50 : 50",
                (2, "uneven"): "75 : 25",
                (3, "equal"): "33 : 33 : 33",
                (3, "uneven"): "50 : 30 : 20",
            }[(k, shares)]
            ax.set_title(f"正解 {k} 席・{sname}({ttl})", fontsize=10)
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.3)
            ax.set_xticks([1.0, 1.5, 2.0, 2.5])
        axs[i, 0].set_ylabel("k が正しい割合")
    for ax in axs[1]:
        ax.set_xlabel("席の間隔 ÷ σ(テーブル ≈ 1.2、カウンター ≈ 1.9)")
    axs[0, 0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_synthetic.png", dpi=150)
    plt.close(fig)
    # (2) sigma mismatch: one-seat routes, and all conditions
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    xs = np.arange(3)
    wbar = 0.16
    for ax, sub, ttl in [
        (axs[0], sy[sy.k_true == 1], "1 席の系列を 1 席と判定できた割合"),
        (axs[1], sy, "全条件(1〜3 席・間隔 1.0〜2.5σ・人数 2 通り)の平均"),
    ]:
        g = sub.groupby("factor")[km.METHODS].mean()
        for i, m in enumerate(km.METHODS):
            ax.bar(
                xs + (i - 2) * wbar, g[m].to_numpy(), wbar, color=METHOD_COL[m], label=km.LABEL[m]
            )
        ax.set_xticks(xs, ["0.8σ(狭い)", "σ(校正どおり)", "1.25σ(広い)"])
        ax.set_xlabel("本当の 1 席の散らばり")
        ax.set_title(ttl, fontsize=10)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("k が正しい割合")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "fig_mismatch.png", dpi=150)
    plt.close(fig)


def main():
    configure_style()
    real = pd.read_csv(OUT / "real.csv")
    fig_problem()
    fig_clouds(real)
    fig_chance()
    if (OUT / "synthetic.csv").exists():
        fig_synthetic()


if __name__ == "__main__":
    main()

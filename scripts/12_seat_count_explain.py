"""Step 12: figures explaining the seat count for a beginner, in standard terms only
(overview §5; no coined words: 正規分布, 混合正規分布, 主成分分析, 標準偏差, BIC ...).

fig1_correction.png : endpoint corrected with all anchors vs all but the last (env 1, counter)
fig2_pca.png        : principal component analysis of one route's endpoints, sd s on PC1
fig3_ratio_cases.png: distance / (s1 + s2) - three cases on the line joining two routes
fig4_ratio_real.png : the ratio and the resulting seat type on the real data (both envs)
fig5_mixture.png    : equally spaced Gaussian mixture (sd sigma fixed), k = 1, 2, 3
fig6_bic.png        : -2 log L, penalty k ln n and BIC per k
fig7_merge.png      : merging the end seats of two neighbouring routes, threshold pitch / 2
Labels (true seats, furniture) are drawn only for checking.

Usage: uv run python scripts/12_seat_count_explain.py
Needs outputs/06_seats/seat_points.csv, outputs/03_anchors/route8/aligned_trajectories.csv
Outputs (git-ignored): outputs/12_seat_count_explain/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy.stats import norm

from seatcount.layout import SEAT_COLORS, configure_style, draw_layout
from seatcount.seats import block_relations, describe_blocks, fit_grid_clouds, furniture_groups

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "12_seat_count_explain"
SIGMA = 0.5745  # sd of one seat's endpoints, calibration (provisional)
PITCH = {"counter": 1.0 * 1.12, "table": 0.6 * 1.12}  # seat spacing x PDR stretch (provisional)
GUIDE = {1: "指示なし", 2: "指示あり"}
ROUTE_COL = ["#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#CC79A7"]
COMP_COL = ["#009E73", "#CC79A7", "#56B4E9"]
REL_JA = {"crowded": "重なる", "row": "一列", "separate": "離れている"}
REL_COL = {"crowded": "#C0392B", "row": "#1F5FA8", "separate": "#999999"}


def save(fig, name):
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_correction(pts, aligned):
    route, env = "L1 → R1 → L2", 1
    g = pts[(pts.environment == env) & (pts.route == route)]
    ends = aligned.groupby("trial_id").tail(1).set_index("trial_id")
    full = ends.loc[g.trial_id, ["ax", "ay"]].to_numpy()
    part = g[["px", "py"]].to_numpy()
    seats = g.seat.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    titles = [
        "(a) 通過した代表点をすべて使って補正した終点",
        "(b) 最後の代表点だけ使わずに補正した終点(採用)",
    ]
    for ax, xy, title in zip(axes, (full, part), titles, strict=True):
        draw_layout(ax)
        for s in sorted(set(seats)):
            m = seats == s
            if m.sum() < 5:
                continue
            ax.scatter(*xy[m].T, s=16, color=SEAT_COLORS[s], alpha=0.6, label=f"席{s}(正解)")
            ax.scatter(*xy[m].mean(0), s=220, marker="X", color=SEAT_COLORS[s], ec="k", zorder=9)
        mu = {s: xy[seats == s].mean(0) for s in (2, 3, 4)}
        d = [np.hypot(*(mu[a] - mu[b])) for a, b in ((2, 3), (3, 4))]
        ax.set_title(
            f"{title}\n席ごとの平均(×)の距離:席2-3 {d[0]:.2f} m、席3-4 {d[1]:.2f} m", fontsize=11
        )
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-1.5, 6.3)
        ax.set_aspect("equal")
        ax.legend(loc="lower left", fontsize=9)
    fig.suptitle(f"環境1・代表系列 {route} に分類された終点(色 = 正解の席、確認用)", fontsize=13)
    save(fig, "fig1_correction.png")


def fig_pca(pts):
    route = "L1 → R1 → R2"
    g = pts[(pts.environment == 1) & (pts.route == route)]
    xy = g[["px", "py"]].to_numpy()
    b = describe_blocks({route: xy}).iloc[0]
    c, u = np.array([b.cx, b.cy]), np.array([b.ux, b.uy])
    v = np.array([-u[1], u[0]])
    x = (xy - c) @ u
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axes[0]
    draw_layout(ax)
    ax.scatter(*xy.T, s=18, color="#555", alpha=0.6, label=f"終点(n = {len(xy)})")
    ax.scatter(*c, s=200, marker="o", color="#D55E00", ec="k", zorder=9, label="平均")
    ax.annotate("", c + 1.8 * u, c - 1.8 * u, arrowprops=dict(arrowstyle="<->", lw=2))
    ax.text(*(c + 1.9 * u), "第1主成分の向き\n(ばらつきが最大の向き)", fontsize=10)
    ax.annotate(
        "", c + 0.9 * v, c - 0.9 * v, arrowprops=dict(arrowstyle="<->", lw=1.2, color="#777")
    )
    ax.text(*(c + 1.0 * v), "第2主成分の向き", fontsize=9, color="#555")
    ax.plot(*np.array([c - b.s * u, c + b.s * u]).T, color="#D55E00", lw=6, alpha=0.6)
    ax.set_xlim(-0.5, 8.5)
    ax.set_ylim(-2.2, 6.0)
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(f"(a) 環境1・代表系列 {route} の終点(太線 = 平均 ± s)", fontsize=11)
    ax = axes[1]
    ax.hist(x, bins=20, color="#888", alpha=0.7)
    ax.axvline(0, color="#D55E00", lw=2)
    for k in (-1, 1):
        ax.axvline(k * b.s, color="#D55E00", ls="--")
    ax.set_xlabel("第1主成分の向きに射影した位置 x(平均 = 0)[m]")
    ax.set_ylabel("終点の数")
    ax.set_title(
        f"(b) 1 次元に射影した分布:標準偏差 s = {b.s:.2f} m\n"
        f"(1 席分の標準偏差 σ = {SIGMA:.2f} m より大きい → 複数の席を含む可能性)",
        fontsize=11,
    )
    save(fig, "fig2_pca.png")


def fig_ratio_cases():
    xs = np.linspace(-2.5, 6.5, 600)
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    cases = [(0.5, "比 = 0.5 < 1:±1 標準偏差の範囲が重なる → テーブル(同じ家具を囲む席)")]
    cases += [(1.5, "1 ≤ 比 = 1.5 < 2:±2 標準偏差の範囲が接する → カウンター(一列に並ぶ席)")]
    cases += [(3.0, "比 = 3.0 ≥ 2:離れている → 別の家具")]
    s1 = s2 = 0.5
    for ax, (r, title) in zip(axes, cases, strict=True):
        d = r * (s1 + s2)
        for m, s, col, lab in ((0, s1, "#0072B2", "代表系列 A"), (d, s2, "#D55E00", "代表系列 B")):
            ax.plot(xs, norm.pdf(xs, m, s), color=col, lw=2, label=lab)
            ax.axvspan(m - s, m + s, color=col, alpha=0.18)
            ax.axvspan(m - 2 * s, m + 2 * s, color=col, alpha=0.06)
        ax.annotate("", (d, 0.9), (0, 0.9), arrowprops=dict(arrowstyle="<->"))
        ax.text(d / 2, 0.93, f"平均の距離 d = {d:.1f} m", ha="center", fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([])
        ax.set_title(title, fontsize=11, loc="left")
    axes[0].legend(fontsize=9, loc="upper right")
    axes[-1].set_xlabel(
        "2 つの平均を結ぶ直線上の位置 [m](濃い帯 = 平均 ± 1 標準偏差、薄い帯 = ± 2 標準偏差)"
    )
    fig.suptitle("比 = d ÷ (s₁ + s₂)、s₁・s₂ はそれぞれの標準偏差(この例では 0.5 m)", fontsize=13)
    fig.tight_layout()
    save(fig, "fig3_ratio_cases.png")


def fig_ratio_real(pts):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, (env, g) in zip(axes, pts.groupby("environment"), strict=True):
        draw_layout(ax)
        routes = list(g.route.value_counts().index)
        p = {r: g[g.route == r][["px", "py"]].to_numpy() for r in routes}
        b = describe_blocks(p)
        rel = block_relations(b)
        grp = furniture_groups(b, rel).set_index("route")
        bi = b.set_index("route")
        for i, r in enumerate(routes):
            col = ROUTE_COL[i % len(ROUTE_COL)]
            xy = p[r]
            ax.scatter(*xy.T, s=7, color=col, alpha=0.35)
            ev, evec = np.linalg.eigh(np.cov((xy - xy.mean(0)).T))
            ang = np.degrees(np.arctan2(evec[1, -1], evec[0, -1]))
            ax.add_patch(
                Ellipse(
                    xy.mean(0),
                    2 * np.sqrt(ev[-1]),
                    2 * np.sqrt(ev[0]),
                    angle=ang,
                    fill=False,
                    ec=col,
                    lw=2,
                )
            )
            ax.scatter(*xy.mean(0), s=90, color=col, ec="k", zorder=9, label=r)
        for t in rel.itertuples():
            if t.relation == "separate":
                continue
            a, c = bi.loc[t.route_a], bi.loc[t.route_b]
            ax.plot([a.cx, c.cx], [a.cy, c.cy], ls="--", lw=2, color=REL_COL[t.relation])
            if t.relation == "row":
                ax.text(
                    (a.cx + c.cx) / 2,
                    (a.cy + c.cy) / 2 + 0.15,
                    f"一列 比 {t.ratio:.2f}",
                    color=REL_COL["row"],
                    fontsize=10,
                    weight="bold",
                )
        crowd = rel[rel.relation == "crowded"]
        ax.text(
            0.99,
            0.02,
            "重なる(赤の破線)\n"
            + "\n".join(f"{r.route_a} と {r.route_b}:比 {r.ratio:.2f}" for r in crowd.itertuples()),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color=REL_COL["crowded"],
            bbox=dict(fc="white", ec=REL_COL["crowded"]),
        )
        kinds = (
            grp.groupby("group")
            .seat_type.first()
            .map({"counter": "カウンター", "table": "テーブル"})
        )
        ax.set_title(f"環境{env}({GUIDE[env]}):推定した家具 = {'、'.join(kinds)}", fontsize=11)
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-1.5, 6.3)
        ax.set_aspect("equal")
        ax.legend(fontsize=8, loc="lower left", title="代表系列")
    fig.suptitle(
        "楕円 = 平均 ± 1 標準偏差の範囲、破線と数字 = 比 d ÷ (s₁ + s₂)(重なる = 赤、一列 = 青)",
        fontsize=12,
    )
    save(fig, "fig4_ratio_real.png")


def fig_mixture(pts):
    route = "L1 → R1 → R2"
    g = pts[(pts.environment == 1) & (pts.route == route)]
    xy = g[["px", "py"]].to_numpy()
    b = describe_blocks({route: xy}).iloc[0]
    x = (xy - [b.cx, b.cy]) @ np.array([b.ux, b.uy])
    seat = g.seat.to_numpy()
    pitch, n = PITCH["table"], len(x)
    grid = np.linspace(-2.6, 2.6, 400)
    bins = np.linspace(-2, 2.2, 22)
    width = bins[1] - bins[0]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), sharey=True)
    res = {}
    for ax, k in zip(axes, (1, 2, 3), strict=True):
        ll, mu, w = fit_grid_clouds(x, k, SIGMA, pitch)
        res[k] = ll
        ss = [5, 6]
        ax.hist(
            [x[seat == s] for s in ss] + [x[~np.isin(seat, ss)]],
            bins=bins,
            stacked=True,
            color=[SEAT_COLORS[5], SEAT_COLORS[6], "#cccccc"],
            label=["席5(正解)", "席6(正解)", "その他"],
            alpha=0.55,
        )
        total = np.zeros_like(grid)
        for j in range(k):
            f = n * width * w[j] * norm.pdf(grid, mu[j], SIGMA)
            total += f
            ax.plot(grid, f, ls="--", color=COMP_COL[j], lw=1.8)
            ax.text(mu[j], -1.0, f"π{j + 1} = {w[j]:.2f}", ha="center", color=COMP_COL[j])
        ax.plot(grid, total, color="k", lw=2.2, label="混合分布全体")
        for j in range(k - 1):
            ax.annotate(
                "", (mu[j + 1], 0.6), (mu[j], 0.6), arrowprops=dict(arrowstyle="<->", color="#444")
            )
        ax.set_title(
            f"k = {k}:平均の間隔 Δ = {pitch:.2f} m、対数尤度 log L = {ll:.1f}", fontsize=11
        )
        ax.set_xlabel("第1主成分の向きに射影した位置 x [m]")
        ax.set_ylim(-1.8, None)
    axes[0].set_ylabel("終点の数")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(
        f"環境1・{route}(テーブル):標準偏差 σ = {SIGMA:.2f} m の正規分布 k 個を"
        "間隔 Δ で並べた混合正規分布(破線 = 各成分、π = 混合比)",
        fontsize=12,
    )
    fig.tight_layout()
    save(fig, "fig5_mixture.png")
    return res, n


def fig_bic(res, n):
    ks = np.array(sorted(res))
    m2ll = np.array([-2 * res[k] for k in ks])
    pen = ks * np.log(n)
    bic = m2ll + pen
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    data = [
        (
            m2ll - m2ll[0],
            "当てはまりの悪さ −2 log L\n(k = 1 との差、小さいほどよく当てはまる)",
            "#0072B2",
        ),
        (pen, f"パラメータ数の罰則 k × ln n(n = {n})", "#E69F00"),
        (bic - bic[0], "BIC = −2 log L + k ln n(k = 1 との差)\n最小の k を選ぶ", "#009E73"),
    ]
    for ax, (vals, title, col) in zip(axes, data, strict=True):
        bars = ax.bar([f"k = {k}" for k in ks], vals, color=col)
        ax.bar_label(bars, fmt="%.1f")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(title, fontsize=10)
    best = int(np.argmin(bic))
    axes[2].patches[best].set_edgecolor("k")
    axes[2].patches[best].set_linewidth(3)
    fig.tight_layout()
    save(fig, "fig6_bic.png")


def fig_merge():
    pitch = 1.0
    fig = plt.figure(figsize=(15, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.1])
    for row, (off, title) in enumerate(
        [
            (0.0, "(a) 同じ席が両方の代表系列に含まれる:端の席の距離 ≈ 0"),
            (pitch, "(b) 隣り合う別の席:端の席の距離 ≈ Δ"),
        ]
    ):
        ax = fig.add_subplot(gs[row, 0])
        a = np.array([-1, 0]) * pitch
        bpos = off + np.array([0, 1, 2]) * pitch
        ax.scatter(a, [1] * 2, s=380, marker="s", color="#0072B2")
        ax.scatter(bpos, [0] * 3, s=380, marker="s", color="#E69F00")
        ax.text(-1.9, 1, "代表系列 A(k = 2)", va="center", ha="right", color="#0072B2")
        ax.text(-1.9, 0, "代表系列 B(k = 3)", va="center", ha="right", color="#E69F00")
        ax.plot([0, off], [0.75, 0.25], color="k", lw=1)
        ax.set_xlim(-4.2, 3.4)
        ax.set_ylim(-0.6, 1.6)
        ax.axis("off")
        ax.set_title(title, fontsize=11, loc="left")
    ax = fig.add_subplot(gs[:, 1])
    xs = np.linspace(-1.6, 2.6, 400)
    s = 0.45
    ax.plot(xs, norm.pdf(xs, 0, s), color="#1f7a4d", lw=2, label="(a) 同じ席:距離の分布(平均 0)")
    ax.plot(
        xs, norm.pdf(xs, pitch, s), color="#a3342a", lw=2, label="(b) 隣の席:距離の分布(平均 Δ)"
    )
    ax.axvline(pitch / 2, color="k", lw=2)
    ax.text(pitch / 2 + 0.04, 0.45, "しきい値 Δ/2", fontsize=11)
    ax.fill_between(
        xs[xs > pitch / 2], norm.pdf(xs[xs > pitch / 2], 0, s), color="#1f7a4d", alpha=0.2
    )
    ax.fill_between(
        xs[xs < pitch / 2], norm.pdf(xs[xs < pitch / 2], pitch, s), color="#a3342a", alpha=0.2
    )
    ax.set_xticks([0, pitch / 2, pitch], ["0", "Δ/2", "Δ"])
    ax.set_yticks([])
    ax.set_xlabel("2 つの代表系列の端の席の推定位置の距離")
    ax.legend(fontsize=9, loc="upper right")
    ax.set_title(
        "(c) 2 つの分布の標準偏差が等しいとき、誤判定(塗った部分)の合計が\n"
        "最も小さくなるしきい値は中点 Δ/2",
        fontsize=11,
    )
    fig.tight_layout()
    save(fig, "fig7_merge.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    aligned = pd.read_csv(ROOT / "outputs" / "03_anchors" / "route8" / "aligned_trajectories.csv")
    fig_correction(pts, aligned)
    fig_pca(pts)
    fig_ratio_cases()
    fig_ratio_real(pts)
    res, n = fig_mixture(pts)
    fig_bic(res, n)
    fig_merge()
    print("saved to", OUT)


if __name__ == "__main__":
    main()

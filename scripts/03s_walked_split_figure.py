"""Step 3s: why the walked distance is needed - env 1, the cluster split by walked distance.

Re-runs the last clustering step on the stored result (positions ax, ay and the walked distances
the split used), takes the right-turn group that position could not split but walked distance
did, and shows: (1) its turn points on the layout coloured by the two walked parts, (2) along
the main axis of position: one peak, (3) walked since the previous anchor: two peaks.
Usage: uv run python scripts/03s_walked_split_figure.py
Needs outputs/03_anchors/route8/turns.csv (scripts/03_anchors.py).
Outputs (git-ignored): outputs/03_anchors/route8/walked_split_explain.png,
  walked_split_histogram.png (the walked-distance histogram with the fits and the conditions)
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture

from seatcount.anchors import AnchorConfig, split_cluster
from seatcount.layout import configure_style, draw_layout

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "03_anchors" / "route8"
PART_COLS = ("#E69F00", "#882255")


def walked_split_group(t: pd.DataFrame, cfg: AnchorConfig):
    """(member indices, its two walked parts, test log) of the group split by walked distance."""
    xy, tids, ws = t[["ax", "ay"]].to_numpy(), t.trial_id.to_numpy(), t.walked_split.to_numpy()
    idx = np.flatnonzero(t.direction.to_numpy() == "R")
    cl = DBSCAN(eps=cfg.eps_m, min_samples=cfg.min_samples).fit_predict(xy[idx])
    pos_only = replace(cfg, split_walked_from=None)
    for c in set(cl) - {-1}:
        mem = idx[cl == c]
        for q in split_cluster(xy[mem], tids[mem], pos_only)[0]:  # position-only parts
            g = mem[q]
            parts, log = split_cluster(xy[g], tids[g], cfg, walked=ws[g])
            if any(e["axis"] == "walked" and e["split"] and e["n"] == len(g) for e in log):
                return g, [g[p] for p in parts], log
    raise RuntimeError("no group was split by walked distance")


def walked_histogram(t: pd.DataFrame, g: np.ndarray, e: dict, cfg: AnchorConfig) -> None:
    """Histogram of the walked distances of the group with the 1-peak / 2-peak fits."""
    v = t.loc[g, "walked_split"].to_numpy()
    x = v[:, None]
    g1 = GaussianMixture(1).fit(x)
    g2 = GaussianMixture(2, n_init=5, random_state=0).fit(x)
    lab = g2.predict(x)
    order = np.argsort(g2.means_.ravel())
    fig, (ax, ax_c) = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw={"width_ratios": [2.3, 1]})
    bins = np.linspace(v.min() - 0.2, v.max() + 0.2, 34)
    stack = [v[lab == k] for k in order]
    names = [
        f"近いほうの山({(lab == order[0]).sum()} 個)",
        f"遠いほうの山({(lab == order[1]).sum()} 個)",
    ]
    ax.hist(stack, bins=bins, stacked=True, density=True, color=PART_COLS, alpha=0.75, label=names)
    xs = np.linspace(bins[0], bins[-1], 400)
    ax.plot(xs, np.exp(g1.score_samples(xs[:, None])), "k--", lw=2, label="山 1 つのモデル")
    ax.plot(xs, np.exp(g2.score_samples(xs[:, None])), c="#7b3fa0", lw=2.6, label="山 2 つのモデル")
    for k in order:
        ax.axvline(g2.means_[k, 0], c="#7b3fa0", ls=":", lw=1.5)
    m = np.sort(g2.means_.ravel())
    ax.annotate(
        "",
        xy=(m[1], ax.get_ylim()[1] * 0.92),
        xytext=(m[0], ax.get_ylim()[1] * 0.92),
        arrowprops=dict(arrowstyle="<->", lw=1.5),
    )
    ax.text(
        m.mean(), ax.get_ylim()[1] * 0.95, f"山の差 {m[1] - m[0]:.2f} m", ha="center", fontsize=12
    )
    ax.set_xlabel("直前のアンカーから歩いた距離 [m]")
    ax.set_yticks([])
    ax.set_title(
        f"環境1・テーブル周りの右折({len(g)} 個):歩いた距離のヒストグラム",
        loc="left",
        fontsize=13,
    )
    ax.legend(loc="upper right", fontsize=10)

    conds = [
        ("① BIC の差 ≥ 10", f"{e['delta_bic']:.1f}", e["delta_bic"] >= cfg.split_min_delta_bic),
        ("② 山の差 ≥ 1.0 m", f"{e['dist_m']:.2f} m", e["dist_m"] >= cfg.split_min_dist_m),
        (
            "③ どちらも 20 本以上",
            f"{e['parts_n_traj'][0]} 本 / {e['parts_n_traj'][1]} 本",
            min(e["parts_n_traj"]) >= cfg.min_trajectories,
        ),
    ]
    ax_c.axis("off")
    ax_c.set_title("距離での判定(3 つの条件)", loc="left", fontsize=13)
    for i, (name, val, ok) in enumerate(conds):
        y = 0.8 - i * 0.2
        ax_c.text(0.0, y, name, fontsize=14, transform=ax_c.transAxes)
        ax_c.text(0.58, y, val, fontsize=14, transform=ax_c.transAxes)
        ax_c.text(
            0.93,
            y,
            "○" if ok else "×",
            fontsize=20,
            color="#1f7a4d" if ok else "#a3342a",
            transform=ax_c.transAxes,
            va="center",
        )
    ax_c.text(
        0.0,
        0.14,
        "→ 歩いた距離で分ける",
        fontsize=17,
        weight="bold",
        color="#1f7a4d",
        transform=ax_c.transAxes,
    )
    fig.tight_layout()
    fig.savefig(OUT / "walked_split_histogram.png", dpi=90, bbox_inches="tight")


ROUTE_COLS = {5: "#56B4E9", 6: "#D55E00", 7: "#333333", 8: "#882255"}


def position_vs_walked(t: pd.DataFrame, g: np.ndarray, centre, axis) -> None:
    """Is walked distance the same information as position? (1) scatter of the two measures by
    route (labels for explanation only), (2) two real trajectories from their previous anchor."""
    d = t.loc[g].assign(p=(t.loc[g, ["ax", "ay"]].to_numpy() - centre) @ axis)
    fig = plt.figure(figsize=(24, 8.5))
    gs = fig.add_gridspec(
        2, 3, width_ratios=[1, 0.22, 1.25], height_ratios=[0.22, 1], wspace=0.05, hspace=0.05
    )
    ax = fig.add_subplot(gs[1, 0])
    ax_top = fig.add_subplot(gs[0, 0], sharex=ax)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax)
    for r, s in d.groupby("route"):
        ax.scatter(s.p, s.walked_split, s=26, c=ROUTE_COLS[r], alpha=0.75, label=f"ルート{r}")
    ax_top.hist(d.p, bins=30, color="#9aa5b5")
    ax_right.hist(d.walked_split, bins=30, orientation="horizontal", color="#9aa5b5")
    ax_top.set_title(
        f"位置と歩いた距離の関係(相関係数 {np.corrcoef(d.p, d.walked_split)[0, 1]:.2f})\n"
        "上:位置で見た分布(谷なし) 右:歩いた距離で見た分布",
        loc="left",
        fontsize=12,
    )
    ax_top.axis("off")
    ax_right.axis("off")
    ax.set_xlabel("位置:主軸の上の位置 [m]")
    ax.set_ylabel("直前のアンカーから歩いた距離 [m]")
    ax.legend(loc="upper right", fontsize=10)

    # 2-D view: route-8 turns far / near in walked distance land on the same part of the axis
    ax2 = fig.add_subplot(gs[:, 2])
    draw_layout(ax2)
    others = d[d.route != 8]
    ax2.scatter(others.ax, others.ay, s=14, c="#bbbbbb", label="ルート5〜7")
    r8 = d[d.route == 8]
    far = r8[r8.walked_split >= 4.5]
    near = r8[r8.walked_split < 4.5]
    ax2.scatter(far.ax, far.ay, s=30, c="#882255", label="ルート8:歩いた距離 4.5 m 以上")
    ax2.scatter(near.ax, near.ay, s=30, c="#E69F00", label="ルート8:歩いた距離 4.5 m 未満")
    ax2.plot(
        *np.column_stack([centre - 3.2 * axis, centre + 3.2 * axis]), "k-", lw=1.6, label="主軸"
    )
    # one far and one near route-8 turn whose positions on the axis are almost equal
    pairs = [(i, j) for i in far.index for j in near.index]
    i, j = min(
        pairs,
        key=lambda q: (
            abs(d.p[q[0]] - d.p[q[1]])
            - 0.3 * np.hypot(d.ax[q[0]] - d.ax[q[1]], d.ay[q[0]] - d.ay[q[1]])
        ),
    )
    for k, col in ((i, "#882255"), (j, "#E69F00")):
        foot = centre + d.p[k] * axis
        ax2.plot([d.ax[k], foot[0]], [d.ay[k], foot[1]], c=col, lw=2, ls="--")
        ax2.scatter(d.ax[k], d.ay[k], s=220, c=col, edgecolors="k", zorder=7)
        ax2.annotate(
            f"主軸の位置 {d.p[k]:+.2f} m\n歩いた距離 {d.walked_split[k]:.1f} m",
            (d.ax[k], d.ay[k]),
            xytext=(12, -6),
            textcoords="offset points",
            fontsize=11,
        )
    gap = np.hypot(d.ax[i] - d.ax[j], d.ay[i] - d.ay[j])
    ax2.set_title(
        f"大きな 2 つの点:平面では {gap:.2f} m 離れているが、主軸に下ろすと同じ位置になる\n"
        "(位置の判定は主軸の 1 方向しか見ないため区別できない。歩いた距離では区別できる)",
        loc="left",
        fontsize=12,
    )
    ax2.set_xlim(3.4, 8.6)
    ax2.set_ylim(-0.7, 3.2)
    ax2.legend(loc="upper right", fontsize=10)
    fig.savefig(OUT / "position_vs_walked.png", dpi=85, bbox_inches="tight")
    print(d.groupby("route")[["p", "walked_split"]].median().round(2).to_string())


def main() -> None:
    configure_style()
    cfg = AnchorConfig()
    turns = pd.read_csv(OUT / "turns.csv", keep_default_na=False)
    t = turns[turns.environment == 1].reset_index(drop=True)
    g, parts, log = walked_split_group(t, cfg)
    test = {e["axis"]: e for e in log if e["n"] == len(g)}
    xy = t.loc[g, ["ax", "ay"]].to_numpy()
    centre = xy.mean(0)
    axis = np.linalg.eigh(np.cov((xy - centre).T))[1][:, -1]

    fig, axes = plt.subplots(1, 3, figsize=(24, 7), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax = axes[0]
    for k, p in enumerate(parts):
        sub = t.loc[p]
        ax.scatter(
            sub.ax,
            sub.ay,
            s=26,
            c=PART_COLS[k],
            alpha=0.8,
            label=f"距離で分けた側 {k + 1}({len(p)} 個、うちルート8 {(sub.route == 8).sum()} 個)",
        )
    ax.plot(
        *np.column_stack([centre - 2.5 * axis, centre + 2.5 * axis]), "k--", lw=1.4, label="主軸"
    )
    draw_layout(ax)
    ax.set_xlim(3.6, 8.6)
    ax.set_ylim(-0.6, 3.6)
    ax.set_title(
        f"環境1・位置では分けられなかった右折のまとまり({len(g)} 個)", loc="left", fontsize=12
    )
    ax.legend(loc="lower left", fontsize=10)

    proj = (t[["ax", "ay"]].to_numpy() - centre) @ axis
    ws = t.walked_split.to_numpy()
    for ax, values, xlabel, key, what in (
        (axes[1], proj, "主軸に沿った位置 [m]", "position", "位置"),
        (axes[2], ws, "直前のアンカーから歩いた距離 [m]", "walked", "歩いた距離"),
    ):
        v = values[g]
        bins = np.linspace(v.min() - 0.2, v.max() + 0.2, 32)
        stack = [values[p] for p in parts]
        ax.hist(stack, bins=bins, stacked=True, color=PART_COLS, label=["側 1", "側 2"])
        e = test[key]
        verdict = "→ 分ける" if e["split"] else "→ 分けない"
        ax.set_title(
            f"{what}で並べる:BIC の差 = {e['delta_bic']:.1f}(基準 10)、"
            f"山の差 {e['dist_m']:.2f} m {verdict}",
            loc="left",
            fontsize=12,
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("曲がりの数")
        ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "walked_split_explain.png", dpi=90, bbox_inches="tight")
    walked_histogram(t, g, test["walked"], cfg)
    position_vs_walked(t, g, centre, axis)
    for k, p in enumerate(parts):
        sub = t.loc[p]
        print(f"part {k + 1}: n={len(p)}", sub.route.value_counts().sort_index().to_dict())
    print({k: round(v["delta_bic"], 2) for k, v in test.items()})


if __name__ == "__main__":
    main()

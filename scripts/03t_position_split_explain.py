"""Step 3t: how the position split test decides (explanation figure, three real examples).

Rows: env 1 right-turn cluster mixing two corners (split), env 1 table-side right turns (not
split: BIC), env 2 corridor-entry right turn R1 (not split: distance). Columns: (1) points
projected on the main axis, (2) histogram with the 1-peak and 2-peak fits and the BIC
difference, (3) the three conditions.
Usage: uv run python scripts/03t_position_split_explain.py
Needs outputs/03_anchors/route8/turns.csv (scripts/03_anchors.py).
Outputs (git-ignored): outputs/03_anchors/route8/position_split_explain.png, bic_schematic.png,
  valley_schematic.png
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture

from seatcount.anchors import AnchorConfig, split_cluster
from seatcount.layout import configure_style, draw_layout

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "03_anchors" / "route8"
PART_COLS = ("#0072B2", "#E69F00")
OK, NG = "#1f7a4d", "#a3342a"


def right_clusters(t: pd.DataFrame, cfg: AnchorConfig) -> list[np.ndarray]:
    """DBSCAN clusters of right turns on the stored (aligned) positions, as in the last step."""
    xy = t[["ax", "ay"]].to_numpy()
    idx = np.flatnonzero(t.direction.to_numpy() == "R")
    cl = DBSCAN(eps=cfg.eps_m, min_samples=cfg.min_samples).fit_predict(xy[idx])
    return [idx[cl == c] for c in set(cl) - {-1}]


def groups(turns: pd.DataFrame, cfg: AnchorConfig):
    t1 = turns[turns.environment == 1].reset_index(drop=True)
    t2 = turns[turns.environment == 2].reset_index(drop=True)
    big = max(right_clusters(t1, cfg), key=len)
    pos_only = replace(cfg, split_walked_from=None)
    xy1, tid1 = t1[["ax", "ay"]].to_numpy(), t1.trial_id.to_numpy()
    parts = [big[p] for p in split_cluster(xy1[big], tid1[big], pos_only)[0]]
    table = max(parts, key=lambda g: xy1[g, 0].mean())  # the part around the table
    xy2 = t2[["ax", "ay"]].to_numpy()
    r1 = min(right_clusters(t2, cfg), key=lambda g: np.hypot(*(xy2[g].mean(0) - (2.4, 2.7))))
    return [
        ("例 1:環境1・右折のまとまり(通路の入口とテーブル前の角が混ざっている)", t1, big),
        ("例 2:環境1・テーブル周りの右折(例 1 を分けた後の片方)", t1, table),
        ("例 3:環境2・通路の入口の右折(R1)", t2, r1),
    ]


def test(xy: np.ndarray, tids: np.ndarray, cfg: AnchorConfig) -> dict:
    """Same computation as anchors.split_cluster (position axis), with the fitted models."""
    centre = xy.mean(0)
    axis = np.linalg.eigh(np.cov((xy - centre).T))[1][:, -1]
    proj = (xy - centre) @ axis
    v = proj[:, None]
    g1 = GaussianMixture(1).fit(v)
    g2 = GaussianMixture(2, n_init=5, random_state=0).fit(v)
    lab = g2.predict(v)
    centres = [xy[lab == k].mean(0) for k in range(2)]
    n_traj = [len(set(tids[lab == k])) for k in range(2)]
    return dict(
        centre=centre,
        axis=axis,
        proj=proj,
        g1=g1,
        g2=g2,
        lab=lab,
        delta_bic=float(g1.bic(v) - g2.bic(v)),
        dist=float(np.hypot(*(centres[0] - centres[1]))),
        n_traj=n_traj,
        centres=centres,
    )


def draw_step1(ax, xy, r, title, rng):
    c, u = r["centre"], r["axis"]
    for k in range(2):
        m = r["lab"] == k
        ax.scatter(xy[m, 0], xy[m, 1], s=14, c=PART_COLS[k], alpha=0.6, edgecolors="none")
    ax.plot(
        *np.column_stack([c - 3.2 * u, c + 3.2 * u]),
        "k-",
        lw=1.8,
        label="主軸(点が最も伸びている向き)",
    )
    for i in rng.choice(len(xy), size=min(18, len(xy)), replace=False):  # a few projections
        foot = c + r["proj"][i] * u
        ax.plot([xy[i, 0], foot[0]], [xy[i, 1], foot[1]], c="#555", lw=0.6, alpha=0.7)
        ax.scatter(*foot, s=8, c="k", zorder=5)
    for k, cc in enumerate(r["centres"]):
        ax.scatter(*cc, s=230, marker="*", c=PART_COLS[k], edgecolors="k", zorder=6)
    draw_layout(ax)
    ax.set_xlim(c[0] - 3.4, c[0] + 3.4)
    ax.set_ylim(c[1] - 2.6, c[1] + 2.6)
    ax.set_title(
        f"{title}\nステップ1:点を主軸の上に並べる(灰色の線 = 垂線)", loc="left", fontsize=11
    )
    ax.legend(loc="upper left", fontsize=9)


def draw_step2(ax, r):
    p = r["proj"]
    bins = np.linspace(p.min() - 0.2, p.max() + 0.2, 34)
    ax.hist(
        p, bins=bins, density=True, color="#d0d6de", edgecolor="white", label="点の数(ヒストグラム)"
    )
    xs = np.linspace(bins[0], bins[-1], 400)
    g1, g2 = r["g1"], r["g2"]
    ax.plot(
        xs,
        norm.pdf(xs, g1.means_[0, 0], np.sqrt(g1.covariances_[0, 0, 0])),
        "k--",
        lw=2,
        label="山 1 つのモデル",
    )
    mix = np.zeros_like(xs)
    for k in range(2):
        comp = g2.weights_[k] * norm.pdf(xs, g2.means_[k, 0], np.sqrt(g2.covariances_[k, 0, 0]))
        mix += comp
        ax.plot(xs, comp, c=PART_COLS[k], lw=1.4)
    ax.plot(xs, mix, c="#7b3fa0", lw=2.4, label="山 2 つのモデル(紫 = 合計)")
    d = r["delta_bic"]
    ax.set_title(
        f"ステップ2:山 1 つと山 2 つを比べる\nBIC の差 = {d:.1f}"
        + ("(10 以上:山 2 つの証拠が強い)" if d >= 10 else "(10 未満:山 2 つとは言い切れない)"),
        loc="left",
        fontsize=11,
    )
    ax.set_xlabel("主軸の上の位置 [m](0 = まとまりの中心)")
    ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=9)


def draw_step3(ax, r, cfg):
    conds = [
        ("① BIC の差 ≥ 10", f"{r['delta_bic']:.1f}", r["delta_bic"] >= cfg.split_min_delta_bic),
        ("② 中心の距離 ≥ 1.0 m", f"{r['dist']:.2f} m", r["dist"] >= cfg.split_min_dist_m),
        (
            "③ どちらも 20 本以上",
            f"{r['n_traj'][0]} 本 / {r['n_traj'][1]} 本",
            min(r["n_traj"]) >= cfg.min_trajectories,
        ),
    ]
    ax.axis("off")
    ax.set_title("ステップ3:3 つの条件をすべて満たせば分ける", loc="left", fontsize=11)
    for i, (name, val, ok) in enumerate(conds):
        y = 0.82 - i * 0.2
        ax.text(0.02, y, name, fontsize=14, transform=ax.transAxes)
        ax.text(0.55, y, val, fontsize=14, transform=ax.transAxes)
        ax.text(
            0.88,
            y,
            "○" if ok else "×",
            fontsize=20,
            color=OK if ok else NG,
            transform=ax.transAxes,
            va="center",
        )
    split = all(c[2] for c in conds)
    ax.text(
        0.02,
        0.12,
        "→ 位置で分ける" if split else "→ 位置では分けない",
        fontsize=17,
        weight="bold",
        color=OK if split else NG,
        transform=ax.transAxes,
    )


def bic_schematic(seed: int) -> None:
    """BIC = misfit (-2 log-likelihood) + penalty (n_params x ln n), on two synthetic clusters."""
    rng = np.random.default_rng(seed)
    cases = [
        (
            "谷のある 2 つの山(角が 2 つ)",
            np.concatenate([rng.normal(-1.3, 0.4, 110), rng.normal(1.3, 0.4, 90)]),
        ),
        ("なだらかな 1 つの山(角が 1 つ)", rng.normal(0, 0.8, 200)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), gridspec_kw={"width_ratios": [1.3, 1]})
    for (name, v), (ax_h, ax_b) in zip(cases, axes, strict=True):
        x = v[:, None]
        n = len(v)
        g1 = GaussianMixture(1).fit(x)
        g2 = GaussianMixture(2, n_init=5, random_state=0).fit(x)
        xs = np.linspace(v.min() - 0.3, v.max() + 0.3, 400)
        ax_h.hist(v, bins=30, density=True, color="#d0d6de", edgecolor="white")
        ax_h.plot(xs, np.exp(g1.score_samples(xs[:, None])), "k--", lw=2, label="山 1 つのモデル")
        ax_h.plot(
            xs, np.exp(g2.score_samples(xs[:, None])), c="#7b3fa0", lw=2.4, label="山 2 つのモデル"
        )
        ax_h.set_title(f"{name}(点 {n} 個)", loc="left")
        ax_h.set_yticks([])
        ax_h.legend(fontsize=10)
        bic = [g1.bic(x), g2.bic(x)]
        pen = [2 * np.log(n), 5 * np.log(n)]  # 1 peak: mean, sd / 2 peaks: 2 means, 2 sds, ratio
        mis = [b - p for b, p in zip(bic, pen, strict=True)]
        labels = ["山 1 つ\n(数 2 個)", "山 2 つ\n(数 5 個)"]
        ax_b.bar(labels, mis, color="#9aa5b5", label="当てはまりの悪さ")
        ax_b.bar(labels, pen, bottom=mis, color="#e6a23c", label="罰(数が多いほど大きい)")
        for i, b in enumerate(bic):
            ax_b.text(i, b, f"BIC {b:.0f}", ha="center", va="bottom", fontsize=12)
        lo = min(mis) - 40
        ax_b.set_ylim(lo, max(bic) + 40)
        d = bic[0] - bic[1]
        ax_b.set_title(
            f"BIC の差 = {d:.1f} → " + ("山 2 つ(分ける)" if d >= 10 else "山 1 つ(分けない)"),
            loc="left",
            color=OK if d >= 10 else NG,
        )
        ax_b.set_ylabel("BIC(小さいほど良い)")
        ax_b.legend(fontsize=10, loc="upper right")
    fig.suptitle(
        "BIC = 当てはまりの悪さ + 罰。山 2 つのモデルは罰を払っても十分に良いか?", fontsize=15
    )
    fig.tight_layout()
    fig.savefig(OUT / "bic_schematic.png", dpi=80, bbox_inches="tight")


def valley_schematic(cfg: AnchorConfig, seed: int) -> None:
    """Same kind of cluster, three cases: compact / far apart but wide peaks / far apart, narrow."""
    rng = np.random.default_rng(seed)
    cases = [
        ("A:山が近い(密集)", 0.6, 0.3),
        ("B:山は離れているが、幅が広く谷が埋まる", 1.8, 0.75),
        ("C:山が離れていて、幅が狭く谷がある", 1.8, 0.3),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(24, 6.5), sharey=True)
    for ax, (name, sep, sd) in zip(axes, cases, strict=True):
        x = np.concatenate([rng.normal(-sep / 2, sd, 110), rng.normal(sep / 2, sd, 90)])
        xy = np.column_stack([x, rng.normal(0, 0.15, len(x))])
        r = test(xy, np.arange(len(x)).astype(str), cfg)
        draw_step2(ax, r)
        ok_bic = r["delta_bic"] >= cfg.split_min_delta_bic
        spread = r["dist"] >= cfg.split_min_dist_m
        if ok_bic and spread:
            verdict, col = "→ 位置で分ける", OK
        elif spread:
            verdict, col = "→ 位置では分けない → 歩いた距離で調べる", "#b07d00"
        else:
            verdict, col = "→ 分けない(1 つの場所。距離も調べない)", NG
        ax.set_title(
            f"{name}\n本当の山の間隔 {sep} m・山の幅(標準偏差){sd} m\n"
            f"BIC の差 {r['delta_bic']:.1f}・分けた中心の差 {r['dist']:.2f} m\n{verdict}",
            loc="left",
            fontsize=12,
            color=col,
        )
        ax.set_xlim(-3, 3)
    fig.tight_layout()
    fig.savefig(OUT / "valley_schematic.png", dpi=80, bbox_inches="tight")


def main() -> None:
    configure_style()
    bic_schematic(seed=0)
    valley_schematic(AnchorConfig(), seed=0)
    cfg = AnchorConfig()
    turns = pd.read_csv(OUT / "turns.csv", keep_default_na=False)
    rng = np.random.default_rng(0)
    rows = groups(turns, cfg)
    fig, axes = plt.subplots(
        len(rows), 3, figsize=(24, 7.2 * len(rows)), gridspec_kw={"width_ratios": [1.15, 1, 0.75]}
    )
    for (title, t, g), ax_row in zip(rows, axes, strict=True):
        xy, tids = t.loc[g, ["ax", "ay"]].to_numpy(), t.loc[g, "trial_id"].to_numpy()
        r = test(xy, tids, cfg)
        draw_step1(ax_row[0], xy, r, f"{title}({len(g)} 個)", rng)
        draw_step2(ax_row[1], r)
        draw_step3(ax_row[2], r, cfg)
        print(title, len(g), round(r["delta_bic"], 2), round(r["dist"], 2), r["n_traj"])
    fig.tight_layout()
    fig.savefig(OUT / "position_split_explain.png", dpi=80, bbox_inches="tight")


if __name__ == "__main__":
    main()

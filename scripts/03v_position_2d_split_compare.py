"""Step 3v: position split test on the main axis (1-D, adopted) vs on the 2-D points.

1) False-split / detection rates on simulated clusters (1-D vs 2-D test).
2) Real data (route8), three settings: adopted (1-D position + walked, option A), 2-D position
   only, 2-D position + walked (option A). Per environment: anchors and trajectories (1 x 3).
3) The env-1 table-side group (227 turns, split by walked distance in the adopted result) seen
   with the 2-D test: one- and two-peak 2-D models as ellipses.
Usage: uv run python scripts/03v_position_2d_split_compare.py
Outputs (git-ignored): outputs/03_anchors/route8/position_2d/
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture

from seatcount.anchors import AnchorConfig, TurnConfig, extract_anchors_reanchored, split_cluster
from seatcount.experiment import (
    aligned_trajectories,
    all_turns,
    cache_for_mode,
    evaluate,
    pdr_cache,
)
from seatcount.layout import SEAT_COLORS, SEATS, configure_style, draw_layout
from seatcount.plots import draw_trajs, draw_turns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
SRC = ROOT / "outputs" / "03_anchors" / "route8"
OUT = SRC / "position_2d"
SETTINGS = {
    "adopted": "採用中:位置は主軸 1 方向+歩いた距離",
    "pos2d": "位置を 2 次元で判定(距離なし)",
    "pos2d_walked": "位置を 2 次元で判定+歩いた距離",
}
OK, NG = "#1f7a4d", "#a3342a"


def configs() -> dict:
    base = AnchorConfig()
    return {
        "adopted": base,
        "pos2d": replace(base, split_position_dims=2, split_walked_from=None),
        "pos2d_walked": replace(base, split_position_dims=2),
    }


def simulate(n_rep: int, seed: int) -> pd.DataFrame:
    """Share of simulated clusters that are split, 1-D vs 2-D position test (no walked)."""
    rng = np.random.default_rng(seed)
    one = replace(AnchorConfig(), split_walked_from=None)
    two = replace(one, split_position_dims=2)
    cases = {
        "角 1 つ・円形": lambda: rng.normal(0, 0.35, (150, 2)),
        "角 1 つ・細長い": lambda: rng.normal(0, (0.6, 0.25), (150, 2)),
        "角 1 つ・裾が重い": lambda: rng.standard_t(3, (150, 2)) * (0.3, 0.22),
        "角 2 つ・1.2 m": lambda: np.vstack(
            [rng.normal((0, 0), 0.3, (90, 2)), rng.normal((1.2, 0), 0.35, (60, 2))]
        ),
        "角 2 つ・横に並ぶ(主軸と直角)": lambda: np.vstack(
            [
                rng.normal((0, 0), (1.0, 0.25), (110, 2)),  # elongated corner along x
                rng.normal((0.3, 1.3), 0.3, (50, 2)),  # second corner off to the side
            ]
        ),
    }
    rows = []
    for name, make in cases.items():
        n = {"1 次元(主軸)": 0, "2 次元": 0}
        for _ in range(n_rep):
            xy = make()
            tids = np.arange(len(xy)).astype(str)
            n["1 次元(主軸)"] += len(split_cluster(xy, tids, one)[0]) > 1
            n["2 次元"] += len(split_cluster(xy, tids, two)[0]) > 1
        rows.append(dict(case=name, **{k: v / n_rep for k, v in n.items()}))
    return pd.DataFrame(rows)


def ellipse(ax, mean, cov, color, ls="-", lw=2.0, label=None):
    vals, vecs = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    ax.add_patch(
        Ellipse(
            mean,
            *(4 * np.sqrt(vals[::-1])),
            angle=ang,
            fill=False,
            ec=color,
            ls=ls,
            lw=lw,
            label=label,
        )
    )


def group_227(cfg: AnchorConfig):
    """The adopted result's env-1 group that position (1-D) could not split but walked did."""
    t = pd.read_csv(SRC / "turns.csv", keep_default_na=False)
    t = t[t.environment == 1].reset_index(drop=True)
    xy, tids, ws = t[["ax", "ay"]].to_numpy(), t.trial_id.to_numpy(), t.walked_split.to_numpy()
    idx = np.flatnonzero(t.direction.to_numpy() == "R")
    cl = DBSCAN(eps=cfg.eps_m, min_samples=cfg.min_samples).fit_predict(xy[idx])
    pos_only = replace(cfg, split_walked_from=None)
    for c in set(cl) - {-1}:
        mem = idx[cl == c]
        for q in split_cluster(xy[mem], tids[mem], pos_only)[0]:
            g = mem[q]
            log = split_cluster(xy[g], tids[g], cfg, walked=ws[g])[1]
            if any(e["axis"] == "walked" and e["split"] and e["n"] == len(g) for e in log):
                return t, g
    raise RuntimeError("group not found")


def explain_group(cfg: AnchorConfig) -> None:
    t, g = group_227(cfg)
    xy, tids = t.loc[g, ["ax", "ay"]].to_numpy(), t.loc[g, "trial_id"].to_numpy()
    g1 = GaussianMixture(1).fit(xy)
    g2 = GaussianMixture(2, n_init=5, random_state=0).fit(xy)
    lab = g2.predict(xy)
    log1 = split_cluster(xy, tids, replace(cfg, split_walked_from=None))[1][0]
    log2 = split_cluster(xy, tids, replace(cfg, split_walked_from=None, split_position_dims=2))[1]
    e2 = log2[0]
    fig, axes = plt.subplots(1, 3, figsize=(25, 7.5), gridspec_kw={"width_ratios": [1, 1, 0.7]})
    for ax, title in (
        (axes[0], "山 1 つの 2 次元モデル(2σ の楕円)"),
        (axes[1], "山 2 つの 2 次元モデル(色 = 分けた 2 グループ)"),
    ):
        draw_layout(ax)
        ax.set_xlim(3.4, 8.6)
        ax.set_ylim(-0.7, 3.2)
        ax.set_title(title, loc="left", fontsize=12)
    axes[0].scatter(xy[:, 0], xy[:, 1], s=14, c="#888")
    ellipse(axes[0], g1.means_[0], g1.covariances_[0], "k", "--")
    cols = ("#0072B2", "#E69F00")
    for k in range(2):
        m = lab == k
        axes[1].scatter(xy[m, 0], xy[m, 1], s=14, c=cols[k])
        ellipse(axes[1], g2.means_[k], g2.covariances_[k], cols[k])
        axes[1].scatter(*xy[m].mean(0), s=260, marker="*", c=cols[k], edgecolors="k", zorder=6)
    r8 = (t.loc[g, "route"] == 8).to_numpy()
    for k in range(2):
        m = lab == k
        print(f"2-D part {k}: n={m.sum()} route8={r8[m].sum()}")
    conds = [
        ("① BIC の差 ≥ 10", e2["delta_bic"], f"{e2['delta_bic']:.1f}", e2["delta_bic"] >= 10),
        ("② 中心の距離 ≥ 1.0 m", e2["dist_m"], f"{e2['dist_m']:.2f} m", e2["dist_m"] >= 1.0),
        (
            "③ どちらも 20 本以上",
            None,
            f"{e2['parts_n_traj'][0]} 本 / {e2['parts_n_traj'][1]} 本",
            min(e2["parts_n_traj"]) >= 20,
        ),
    ]
    ax = axes[2]
    ax.axis("off")
    ax.set_title(f"環境1・テーブル周りの右折({len(g)} 個)の判定", loc="left", fontsize=12)
    ax.text(
        0,
        0.9,
        f"主軸 1 方向(採用中):BIC の差 {log1['delta_bic']:.1f} → 分けない",
        fontsize=13,
        color=NG,
        transform=ax.transAxes,
    )
    ax.text(0, 0.8, "2 次元:", fontsize=13, transform=ax.transAxes)
    for i, (name, _, val, ok) in enumerate(conds):
        y = 0.68 - i * 0.13
        ax.text(0.02, y, name, fontsize=13, transform=ax.transAxes)
        ax.text(0.6, y, val, fontsize=13, transform=ax.transAxes)
        ax.text(
            0.93,
            y,
            "○" if ok else "×",
            fontsize=18,
            color=OK if ok else NG,
            transform=ax.transAxes,
            va="center",
        )
    split = all(c[3] for c in conds)
    ax.text(
        0,
        0.22,
        "→ 2 次元なら位置だけで分ける" if split else "→ 2 次元でも位置では分けない",
        fontsize=15,
        weight="bold",
        color=OK if split else NG,
        transform=ax.transAxes,
    )
    fig.tight_layout()
    fig.savefig(OUT / "group227_2d.png", dpi=80, bbox_inches="tight")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    sim = simulate(n_rep=200, seed=0)
    sim.to_csv(OUT / "simulation.csv", index=False, encoding="utf-8-sig")
    print(sim.to_string(index=False))
    explain_group(AnchorConfig())

    cfgs = configs()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    turns_all = all_turns(cache, TurnConfig())
    rows, logs, anchor_rows = [], [], []
    for env in (1, 2):
        inv = cache["inventory"][cache["inventory"].environment == env]
        t0 = turns_all[turns_all.environment == env].reset_index(drop=True)
        res = {}
        for key, cfg in cfgs.items():
            a, t = extract_anchors_reanchored(t0, cfg)
            tr = aligned_trajectories(cache, t, a, cfg, inv.trial_id)
            res[key] = (a, t, tr)
            n_iter = int(t.n_iter.iloc[0])
            rows.append(
                dict(
                    environment=env, method=SETTINGS[key], n_iter=n_iter, **evaluate(t, a, tr, inv)
                )
            )
            logs += [dict(environment=env, method=key, **e) for e in a.attrs["split_log"]]
            for r in a.itertuples():
                m = t[t.anchor_id == r.anchor_id]
                anchor_rows.append(
                    dict(
                        environment=env,
                        method=key,
                        anchor=r.anchor_id,
                        x=r.x,
                        y=r.y,
                        n=r.n_trajectories,
                        routes=m.route.value_counts().sort_index().to_dict(),
                    )
                )
        info = {}
        for key, (a, t, _) in res.items():
            n_iter = int(t.n_iter.iloc[0])
            state = "上限で打ち切り" if n_iter >= AnchorConfig().max_iter else "で収束"
            info[key] = f"(アンカー{len(a)}個、{n_iter}回{state})"

        fig, axes = plt.subplots(1, 3, figsize=(30, 7.5))
        for ax, key in zip(axes, cfgs, strict=True):
            a, t, _ = res[key]
            draw_turns(ax, t, a, "ax", "ay", f"環境{env}・{SETTINGS[key]}{info[key]}")
        axes[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_anchors.png", dpi=90, bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(30, 7.5))
        for ax, key in zip(axes, cfgs, strict=True):
            a, _, tr = res[key]
            draw_trajs(ax, tr, inv, "ax", "ay", f"環境{env}・{SETTINGS[key]}・補正後の軌跡", a)
        for s in SEATS:
            axes[-1].plot([], [], c=SEAT_COLORS[s], lw=2, label=f"席{s}")
        axes[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_trajectories.png", dpi=90, bbox_inches="tight")
        plt.close(fig)

    m = pd.DataFrame(rows)
    m.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(logs).to_csv(OUT / "split_log.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(anchor_rows).to_csv(OUT / "anchors.csv", index=False, encoding="utf-8-sig")
    cols = [
        "environment",
        "method",
        "n_anchors",
        "coverage",
        "n_route_types",
        "route_consistency",
        "end_spread_aligned",
        "seat_acc_aligned",
        "n_iter",
    ]
    print(m[cols].round(3).to_string(index=False))
    print(pd.DataFrame(anchor_rows).round(2).to_string(index=False))
    lg = pd.DataFrame(logs)
    print(
        lg[lg.split][["environment", "method", "axis", "n", "delta_bic", "dist_m", "parts_n_traj"]]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

"""Step 6l: seat-type estimation (requirements S1-S4), route8 mode, Step-3 sequences.

S1 seat points (endpoints corrected with all anchors but the last, scripts/06_seats.py),
S2 blocks per representative route, S3 relations of route pairs (crowded / row / separate),
S4 furniture groups and seat type (crowded inside -> table, else counter).
Tentative values (SeatTypeConfig, requirements D3) are NOT tuned; their margin is shown by
re-running with other values. Labels for evaluation only: true furniture of a route = the
furniture of its seats with >= 10 trajectories.
Usage: uv run python scripts/06l_seat_type.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Outputs (git-ignored): outputs/06_seats/seat_type/{env{e}_seat_type.png, margin.png, blocks.csv,
  relations.csv, groups.csv}
"""

from dataclasses import replace
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse

from seatcount.layout import SEAT_FURNITURE, configure_style, draw_layout
from seatcount.seats import SeatTypeConfig, block_relations, describe_blocks, furniture_groups

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "seat_type"
TYPE_COL = {"counter": "#0072B2", "table": "#D55E00"}
TYPE_JA = {"counter": "カウンター", "table": "テーブル", "mixed": "混在"}
REL_STYLE = {
    "crowded": ("#D55E00", "-", "密集"),
    "row": ("#0072B2", "-", "一列"),
    "separate": ("#999999", ":", "別"),
}


def truth_of(g: pd.DataFrame) -> dict:
    out = {}
    for r, m in g.groupby("route"):
        vc = m.seat.value_counts()
        fur = {SEAT_FURNITURE[int(s)] for s in vc.index[vc >= 10]}
        out[r] = fur.pop() if len(fur) == 1 else "mixed"
    return out


def estimate(g: pd.DataFrame, cfg: SeatTypeConfig):
    pts = {r: m[["px", "py"]].to_numpy() for r, m in g.groupby("route")}
    b = describe_blocks(pts)
    rel = block_relations(b, cfg)
    grp = furniture_groups(b, rel)
    return b, rel, grp


def correct(grp: pd.DataFrame, truth: dict) -> bool:
    """Groups equal the true furniture and each group's type is right."""
    for _, m in grp.groupby("group"):
        t = {truth[r] for r in m.route}
        if len(t) != 1 or t.pop() != m.seat_type.iloc[0]:
            return False
    true_groups = {}
    for r, t in truth.items():
        true_groups.setdefault(t, set()).add(r)
    est_groups = [set(m.route) for _, m in grp.groupby("group")]
    return sorted(map(sorted, est_groups)) == sorted(map(sorted, true_groups.values()))


def figure(env, g, b, rel, grp, truth, cfg) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(30, 9.5))
    bi = b.set_index("route")
    short = {r: r.split(" → ")[-1] + "系" if " → " in r else r + "系" for r in bi.index}
    for ax in axes:
        draw_layout(ax)
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-1.5, 6.0)
    # (1) blocks
    ax = axes[0]
    for r, m in g.groupby("route"):
        p = bi.loc[r]
        col = TYPE_COL.get(truth[r], "#777")
        ax.scatter(m.px, m.py, s=6, c=col, alpha=0.15)
        ang = np.degrees(np.arctan2(p.uy, p.ux))
        ax.add_patch(Ellipse((p.cx, p.cy), 4 * p.s, 4 * p.w, angle=ang, fill=False, ec=col, lw=2))
        ax.plot(
            [p.cx - p.ux * p.s, p.cx + p.ux * p.s],
            [p.cy - p.uy * p.s, p.cy + p.uy * p.s],
            c=col,
            lw=4,
        )
        ax.scatter(p.cx, p.cy, s=200, c=col, edgecolors="k", zorder=6)
        ax.annotate(
            f"{short[r]}\ns = {p.s:.2f} m",
            (p.cx, p.cy),
            xytext=(8, -26),
            textcoords="offset points",
            fontsize=10,
            zorder=7,
        )
    ax.set_title(
        "① ブロック(代表系列ごと):● 代表点、太線 向き(±s)、楕円 ±2 標準偏差\n"
        "色 = 正解の家具(評価用)",
        loc="left",
        fontsize=13,
    )
    # (2) relations
    ax = axes[1]
    for _, e in rel.iterrows():
        if e.ratio > 3.0:
            continue
        p, q = bi.loc[e.route_a], bi.loc[e.route_b]
        col, ls, ja = REL_STYLE[e.relation]
        ax.plot([p.cx, q.cx], [p.cy, q.cy], c=col, ls=ls, lw=3 if e.relation != "separate" else 1.5)
        ax.text(
            (p.cx + q.cx) / 2,
            (p.cy + q.cy) / 2,
            f"{ja}\n比 {e.ratio:.2f}・{e.angle_deg:.0f}°",
            fontsize=10,
            color=col,
            ha="center",
            bbox=dict(fc="white", ec="none", alpha=0.85),
        )
    for _, p in bi.iterrows():
        ax.scatter(p.cx, p.cy, s=160, c="#bbb", edgecolors="k", zorder=6)
    ax.set_title(
        f"② 代表系列どうしの関係:比 = d ÷ (s₁ + s₂)\n密集 = 比 < {cfg.crowd_ratio}、"
        f"一列 = 比 < {cfg.row_ratio} かつ向きの差 < {cfg.row_angle_deg:g}°",
        loc="left",
        fontsize=13,
    )
    # (3) groups and seat type
    ax = axes[2]
    for gid, m in grp.groupby("group"):
        t = m.seat_type.iloc[0]
        ps = bi.loc[list(m.route)]
        for r in m.route:
            mm = g[g.route == r]
            ax.scatter(mm.px, mm.py, s=6, c=TYPE_COL[t], alpha=0.15)
        ax.scatter(ps.cx, ps.cy, s=200, c=TYPE_COL[t], edgecolors="k", zorder=6)
        c = ps[["cx", "cy"]].mean().to_numpy()
        ok = all(truth[r] == t for r in m.route)
        true_ja = "・".join(sorted({TYPE_JA[truth[r]] for r in m.route}))
        ax.annotate(
            f"家具 {gid + 1}:推定 {TYPE_JA[t]}({len(m)} 系列)\n"
            f"正解 {true_ja} → {'○' if ok else '×'}",
            c,
            xytext=(-60, 50),
            textcoords="offset points",
            fontsize=12,
            color="#1f7a4d" if ok else "#a3342a",
            weight="bold",
            arrowprops=dict(arrowstyle="->", color="#555"),
        )
    ax.set_title("③ 家具の候補と席種(色 = 推定した席種)", loc="left", fontsize=13)
    fig.suptitle(
        f"環境{env}:席種の推定(S2 ブロック → S3 関係 → S4 家具と席種)", fontsize=17, y=1.02
    )
    fig.tight_layout()
    fig.savefig(OUT / f"env{env}_seat_type.png", dpi=65, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cfg = SeatTypeConfig()
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    all_b, all_r, all_g = [], [], []
    for env in (1, 2):
        g = pts[pts.environment == env]
        truth = truth_of(g)
        b, rel, grp = estimate(g, cfg)
        figure(env, g, b, rel, grp, truth, cfg)
        all_b.append(b.assign(environment=env))
        all_r.append(rel.assign(environment=env))
        all_g.append(grp.assign(environment=env, truth=grp.route.map(truth)))
        print(f"env{env}: correct = {correct(grp, truth)}")
        print(grp.assign(truth=grp.route.map(truth)).to_string(index=False))
        print(rel.round(2).to_string(index=False))
    pd.concat(all_b).to_csv(OUT / "blocks.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_r).to_csv(OUT / "relations.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_g).to_csv(OUT / "groups.csv", index=False, encoding="utf-8-sig")

    # margin: which other values give the same (correct) result in both environments
    crowd = [0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.3, 1.5]
    row = [1.0, 1.5, 2.0, 2.5, 3.0]
    angles = [10, 20, 30, 40, 50]
    ok = {}
    for a, bb, th in product(crowd, row, angles):
        c = replace(cfg, crowd_ratio=a, row_ratio=bb, row_angle_deg=th)
        ok[(a, bb, th)] = all(
            correct(estimate(pts[pts.environment == e], c)[2], truth_of(pts[pts.environment == e]))
            for e in (1, 2)
        )
    fig, axes = plt.subplots(1, len(angles), figsize=(5.2 * len(angles), 4.8), sharey=True)
    for ax, th in zip(axes, angles, strict=True):
        grid = np.array([[ok[(a, bb, th)] for a in crowd] for bb in row], dtype=float)
        ax.imshow(grid, cmap="Greens", vmin=0, vmax=1.4, origin="lower", aspect="auto")
        ax.set_xticks(range(len(crowd)), [str(a) for a in crowd])
        ax.set_yticks(range(len(row)), [str(b) for b in row])
        ax.set_xlabel("密集のしきい値 a")
        for i, bb in enumerate(row):
            for j, a in enumerate(crowd):
                star = (
                    "★"
                    if (a, bb, th) == (cfg.crowd_ratio, cfg.row_ratio, cfg.row_angle_deg)
                    else ""
                )
                ax.text(
                    j,
                    i,
                    ("○" if ok[(a, bb, th)] else "×") + star,
                    ha="center",
                    va="center",
                    fontsize=12,
                )
        ax.set_title(f"向きの差 θ = {th}°", fontsize=13)
    axes[0].set_ylabel("一列のしきい値 b")
    fig.suptitle(
        "値を変えても両環境で正しく判定できるか(○ = 2 つの家具と席種がすべて正しい、★ = 今の値)",
        fontsize=14,
        y=1.04,
    )
    fig.tight_layout()
    fig.savefig(OUT / "margin.png", dpi=75, bbox_inches="tight")
    print("correct combos:", sum(ok.values()), "/", len(ok))


if __name__ == "__main__":
    main()

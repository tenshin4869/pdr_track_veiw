"""Step 3i: explain which turns become pins (anchor assignment conditions), with figures.

Two figures:
  pin_conditions_schematic.png - the four conditions on simple synthetic examples
  pin_conditions_env1.png      - the same four conditions on real data (route8, env 1)
Usage: uv run python scripts/03i_pin_conditions_figure.py
Needs outputs/03_anchors/route8/{turns,anchors,aligned_trajectories}.csv (scripts/03_anchors.py).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from scipy.spatial import ConvexHull
from sklearn.cluster import DBSCAN

from seatcount.anchors import AnchorConfig, split_cluster
from seatcount.layout import configure_style, draw_layout

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "03_anchors" / "route8"
COL = {"L": "#0072B2", "R": "#D55E00"}
GRAY, RED, PURPLE = "#9a9a9a", "#d62828", "#7b3fa0"


def classify(t: pd.DataFrame, cfg: AnchorConfig) -> np.ndarray:
    """Re-run the last clustering step and label each turn: pin / noise / duplicate / small."""
    xy, tids = t[["ax", "ay"]].to_numpy(), t.trial_id.to_numpy()
    ws = t.walked_split.to_numpy() if cfg.split_walked_from else None
    status = np.full(len(t), "", dtype=object)
    for d in ("R", "L"):
        idx = np.flatnonzero(t.direction.to_numpy() == d)
        cl = DBSCAN(eps=cfg.eps_m, min_samples=cfg.min_samples).fit_predict(xy[idx])
        status[idx[cl == -1]] = "noise"
        for c in set(cl) - {-1}:
            mem = idx[cl == c]
            parts = split_cluster(xy[mem], tids[mem], cfg, walked=None if ws is None else ws[mem])
            for q in parts[0]:
                m = mem[q]
                d_c = np.hypot(*(xy[m] - xy[m].mean(0)).T)
                order = pd.DataFrame({"tid": tids[m], "d": d_c, "i": m}).sort_values("d")
                first = order.drop_duplicates("tid")
                status[order[order.duplicated("tid")].i] = "duplicate"
                status[first.i] = "small" if len(first) < cfg.min_trajectories else "pin"
    return status


def star(ax, x, y, d, label=None, size=380):
    ax.scatter(x, y, s=size, marker="*", c=COL[d], edgecolors="k", zorder=10)
    if label:
        ax.annotate(
            label,
            (x, y),
            xytext=(9, 7),
            textcoords="offset points",
            fontsize=11,
            fontweight="bold",
            zorder=11,
        )


def schematic() -> None:
    rng = np.random.default_rng(4)
    fig, axes = plt.subplots(2, 2, figsize=(15, 12.5))
    for ax in axes.flat:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    # 1. direction
    ax = axes[0, 0]
    r = rng.normal((0, 0), 0.25, (40, 2))
    lft = rng.normal((0.1, 0.05), 0.25, (12, 2))
    ax.scatter(*r.T, s=30, c=COL["R"], label="右折の曲がり地点")
    ax.scatter(
        *lft.T, s=30, facecolors="none", edgecolors=COL["L"], lw=1.5, label="左折の曲がり地点"
    )
    star(ax, 0, 0, "R", "右折アンカー")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.3, 1.3)
    ax.set_title(
        "① 向きが同じ\n右折アンカーには右折だけ、左折アンカーには左折だけが割り当たる。\n"
        "同じ場所でも左折の点(青い○)は右折アンカーの判定に使わない。",
        loc="left",
        fontsize=11,
    )
    ax.legend(loc="lower right", fontsize=9)

    # 2. inside the DBSCAN cluster
    ax = axes[0, 1]
    dense = rng.normal((0, 0), 0.22, (45, 2))
    far = np.array([[1.1, 0.7], [-1.2, -0.6], [0.9, -0.9], [-0.7, 1.0]])
    ax.scatter(*dense.T, s=30, c=COL["R"], label="まとまりの中(ピン候補)")
    ax.scatter(*far.T, s=70, marker="x", c=GRAY, lw=2, label="まとまりの外(はじかれる)")
    ax.add_patch(Circle(dense[0], 0.5, fill=False, ec="k", ls="--", lw=1.2))
    ax.annotate(
        "半径 0.5 m の円に\n15 点以上 → 密集の中心",
        dense[0],
        xytext=(-150, 60),
        textcoords="offset points",
        fontsize=10,
        arrowprops=dict(arrowstyle="->"),
    )
    ax.add_patch(Circle(far[0], 0.5, fill=False, ec=GRAY, ls="--", lw=1.2))
    ax.annotate(
        "円の中に点が少ない\n→ まとまりに入らない",
        far[0],
        xytext=(-40, -75),
        textcoords="offset points",
        fontsize=10,
        color="#555",
        arrowprops=dict(arrowstyle="->", color="#555"),
    )
    star(ax, *dense.mean(0), "R")
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.5, 1.5)
    ax.set_title(
        "② 位置がまとまりに入っている\n"
        "密集の中心(コア点)から 0.5 m 以内でつながった点だけがまとまりになる。\n"
        "位置は、その曲がりより前のアンカーで補正したもの。",
        loc="left",
        fontsize=11,
    )
    ax.legend(loc="lower right", fontsize=9)

    # 3. one turn per trajectory
    ax = axes[1, 0]
    others = rng.normal((0, 0), 0.22, (30, 2))
    ax.scatter(*others.T, s=25, c=COL["R"], alpha=0.35, label="ほかの軌跡の曲がり")
    path = np.array([[-1.5, 0.9], [-0.35, 0.3], [0.1, 0.25], [0.35, -0.2], [0.6, -1.2]])
    ax.plot(*path.T, "-", c="k", lw=2, label="ある1本の軌跡")
    ax.scatter(
        *path[1], s=160, c=COL["R"], edgecolors="k", lw=2, zorder=6, label="中心に近い方 → ピン"
    )
    ax.scatter(
        *path[3],
        s=160,
        facecolors="none",
        edgecolors=RED,
        lw=2.5,
        zorder=6,
        label="遠い方 → はじかれる",
    )
    star(ax, 0, 0, "R")
    for p in (path[1], path[3]):
        ax.plot([0, p[0]], [0, p[1]], ":", c="#555")
    ax.set_xlim(-1.7, 1.3)
    ax.set_ylim(-1.4, 1.2)
    ax.set_title(
        "③ その軌跡の中で1つだけ\n1本の軌跡が同じまとまりに2回以上曲がっていたら、\n"
        "中心に最も近い1つだけをピンにする(同じ角を2回通ったことにはしない)。",
        loc="left",
        fontsize=11,
    )
    ax.legend(loc="lower left", fontsize=9)

    # 4. at least 20 trajectories
    ax = axes[1, 1]
    big = rng.normal((-0.6, 0), 0.25, (45, 2))
    small = rng.normal((1.0, 0.2), 0.15, (12, 2))
    ax.scatter(*big.T, s=25, c=COL["R"], label="45 本のまとまり → アンカーに採用")
    ax.scatter(*small.T, s=35, c=PURPLE, marker="s", label="12 本のまとまり → 不採用")
    star(ax, *big.mean(0), "R", "n=45 ○")
    ax.annotate(
        "n=12 ×(20 本未満)",
        small.mean(0),
        xytext=(-30, 45),
        textcoords="offset points",
        fontsize=11,
        fontweight="bold",
        color=PURPLE,
    )
    ax.set_xlim(-1.7, 1.8)
    ax.set_ylim(-1.3, 1.3)
    ax.set_title(
        "④ アンカーとして採用されている\n"
        "まとまりに含まれる軌跡が 20 本以上のときだけアンカーにする。\n"
        "少数の人しか曲がらない場所は目印にしない。",
        loc="left",
        fontsize=11,
    )
    ax.legend(loc="lower left", fontsize=9)

    fig.suptitle("曲がりがピン(補正の目印)になる4つの条件(模式図)", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "pin_conditions_schematic.png", dpi=95, bbox_inches="tight")
    plt.close(fig)


def real(env: int = 1) -> None:
    cfg = AnchorConfig()
    turns = pd.read_csv(OUT / "turns.csv", keep_default_na=False)
    anchors = pd.read_csv(OUT / "anchors.csv")
    trajs = pd.read_csv(OUT / "aligned_trajectories.csv")
    t = turns[turns.environment == env].reset_index(drop=True)
    a = anchors[anchors.environment == env]
    status = classify(t, cfg)
    assert ((status == "pin") == (t.anchor_id != "")).all()  # reproduces the stored result
    counts = pd.Series(status).value_counts()

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    for ax in axes.flat:
        draw_layout(ax)
        ax.set_xlim(-1, 8.5)
        ax.set_ylim(-2.2, 5)

    def anchors_on(ax):
        for r in a.itertuples():
            star(ax, r.x, r.y, r.direction, f"{r.anchor_id}(n={r.n_trajectories})", size=300)

    # 1. direction
    ax = axes[0, 0]
    for d, name in (("R", "右折"), ("L", "左折")):
        s = t[t.direction == d]
        ax.scatter(s.ax, s.ay, s=10, c=COL[d], alpha=0.5, label=f"{name}の曲がり地点({len(s)}個)")
    anchors_on(ax)
    ax.set_title("① 向き:右折(橙)と左折(青)は別々にまとめる。★の色がアンカーの向き", loc="left")
    ax.legend(loc="upper left", fontsize=9)

    # 2. cluster membership
    ax = axes[0, 1]
    ok = status != "noise"
    for d in ("R", "L"):
        s = t[ok & (t.direction == d)]
        ax.scatter(s.ax, s.ay, s=10, c=COL[d], alpha=0.5)
    s = t[~ok]
    ax.scatter(
        s.ax, s.ay, s=30, marker="x", c=GRAY, lw=1.3, label=f"まとまりの外 → はじかれる({len(s)}個)"
    )
    anchors_on(ax)
    ax.set_title("② まとまり:密集から離れた曲がり(灰色の×)はどのアンカーにも入らない", loc="left")
    ax.legend(loc="upper left", fontsize=9)

    # 3. one per trajectory
    ax = axes[1, 0]
    dup = t[status == "duplicate"]
    for d in ("R", "L"):
        s = t[(status == "pin") & (t.direction == d)]
        ax.scatter(s.ax, s.ay, s=8, c=COL[d], alpha=0.25)
    for r in dup.itertuples():
        g = trajs[trajs.trial_id == r.trial_id]
        ax.plot(g.ax, g.ay, "-", c="k", lw=1.6, alpha=0.8)
        kept = t[(t.trial_id == r.trial_id) & (status == "pin") & (t.direction == r.direction)]
        ax.scatter(kept.ax, kept.ay, s=110, c=COL[r.direction], edgecolors="k", lw=1.5, zorder=8)
        ax.scatter(r.ax, r.ay, s=140, facecolors="none", edgecolors=RED, lw=2.5, zorder=9)
    ax.scatter([], [], s=110, c=COL["R"], edgecolors="k", label="その軌跡でピンになった曲がり")
    ax.scatter(
        [],
        [],
        s=140,
        facecolors="none",
        edgecolors=RED,
        lw=2.5,
        label=f"同じまとまりへの2つ目 → はじかれる({len(dup)}個)",
    )
    ax.plot([], [], "-", c="k", label="該当する軌跡(補正後)")
    anchors_on(ax)
    ax.set_title("③ 1本1つ:同じまとまりに2回曲がった軌跡は、中心に近い方だけ", loc="left")
    ax.legend(loc="upper left", fontsize=9)

    # 4. at least 20 trajectories
    ax = axes[1, 1]
    for d in ("R", "L"):
        s = t[(status == "pin") & (t.direction == d)]
        ax.scatter(s.ax, s.ay, s=8, c=COL[d], alpha=0.25)
    sm = t[status == "small"]
    ax.scatter(
        sm.ax,
        sm.ay,
        s=45,
        marker="s",
        c=PURPLE,
        label=f"20本未満のまとまり → 不採用({len(sm)}個・{sm.trial_id.nunique()}本)",
    )
    if len(sm) >= 3:
        hull = ConvexHull(sm[["ax", "ay"]].to_numpy())
        pts = sm[["ax", "ay"]].to_numpy()[np.append(hull.vertices, hull.vertices[0])]
        ax.plot(*pts.T, "--", c=PURPLE, lw=1.5)
    anchors_on(ax)
    ax.set_title("④ 採用:20本以上の軌跡を含むまとまりだけがアンカーになる", loc="left")
    ax.legend(loc="upper left", fontsize=9)

    fig.suptitle(
        f"実データ(環境{env}・route8・確定設定):曲がり {len(t)} 個 → ピン {counts.get('pin', 0)} 個"
        f"(はじかれた内訳:まとまりの外 {counts.get('noise', 0)}・重複 {counts.get('duplicate', 0)}"
        f"・20本未満 {counts.get('small', 0)})\n"
        "座標は補正後(その曲がりより前のアンカーで補正した位置)",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(OUT / f"pin_conditions_env{env}.png", dpi=85, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_style()
    schematic()
    real(1)


if __name__ == "__main__":
    main()

"""Step 3l: why the right turn of route 8 near x = 8 m does not become an anchor.

Panels (route8 mode, final settings):
  1-2. route-8 trajectories (corrected) with their right-turn points by order (1st/2nd/3rd R),
       and a 0.5 m (eps) circle at the centre of the far right turns with its neighbour count
  3.   env 1: one example where the corner at x~8 and the loop round the table are detected as
       ONE long right turn (heading rate never drops below the threshold)
  4.   density check: how many points a cluster needs for 15 neighbours within eps, given its
       spread; existing anchors vs the far right turns of route 8
Usage: uv run python scripts/03l_route8_far_turn.py  (needs outputs/03_anchors/route8/*.csv)
Output (git-ignored): outputs/03_anchors/route8/route8_far_right_turn.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from scipy.signal import butter, filtfilt

from seatcount.anchors import AnchorConfig, TurnConfig
from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.layout import configure_style, draw_layout

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
OUT = ROOT / "outputs" / "03_anchors" / "route8"
ORDER_COL = {1: "#D55E00", 2: "#CC79A7", 3: "#882255", 4: "#555555"}
FAR_X = 6.5  # right turns beyond this x (corrected coordinates) are "far" ones


def spread(xy: np.ndarray) -> float:
    return float(np.sqrt(xy.var(0).sum()))


def needed_n(sd_total: np.ndarray, eps: float, k: int) -> np.ndarray:
    """Points a round Gaussian cluster needs so that its centre has k neighbours within eps."""
    sigma = sd_total / np.sqrt(2)
    return k / (1 - np.exp(-(eps**2) / (2 * sigma**2)))


def main() -> None:
    configure_style()
    cfg, tcfg = AnchorConfig(), TurnConfig()
    turns = pd.read_csv(OUT / "turns.csv", keep_default_na=False).sort_values(["trial_id", "t_mid"])
    anchors = pd.read_csv(OUT / "anchors.csv")
    trajs = pd.read_csv(OUT / "aligned_trajectories.csv")
    fig, axes = plt.subplots(2, 2, figsize=(19, 15))

    far_groups = {}
    for ax, env in zip(axes[0], (1, 2), strict=True):
        t = turns[turns.environment == env]
        r8 = t[(t.route == 8) & (t.direction == "R")].copy()
        r8["k"] = r8.groupby("trial_id").cumcount() + 1
        for _tid, g in trajs[trajs.trial_id.isin(r8.trial_id)].groupby("trial_id"):
            ax.plot(g.ax, g.ay, c="#882255", lw=0.7, alpha=0.25)
        for k, g in r8.groupby("k"):
            ax.scatter(
                g.ax,
                g.ay,
                s=28,
                c=ORDER_COL.get(k, "#555"),
                edgecolors="k",
                lw=0.4,
                zorder=6,
                label=f"{k}つ目の右折({len(g)}個、回転角の中央値 "
                f"{np.degrees(g.dtheta_rad.median()):.0f}°)",
            )
        a = anchors[anchors.environment == env]
        for r in a.itertuples():
            c = "#0072B2" if r.direction == "L" else "#D55E00"
            ax.scatter(r.x, r.y, s=300, marker="*", c=c, edgecolors="k", zorder=10)
            ax.annotate(
                f"{r.anchor_id}(n={r.n_trajectories})",
                (r.x, r.y),
                xytext=(8, 6),
                textcoords="offset points",
                fontsize=10,
                fontweight="bold",
                zorder=11,
            )
        far = t[(t.direction == "R") & (t.ax > FAR_X)]
        far_xy = far[["ax", "ay"]].to_numpy()
        far_groups[env] = far_xy
        centre = np.median(far_xy, axis=0)
        all_r = t[t.direction == "R"][["ax", "ay"]].to_numpy()
        n_in = int((np.hypot(*(all_r - centre).T) <= cfg.eps_m).sum())
        ax.add_patch(Circle(centre, cfg.eps_m, fill=False, ec="red", lw=2.5, zorder=12))
        ax.annotate(
            f"半径 {cfg.eps_m} m の中の右折: {n_in}個\n(密集の中心には {cfg.min_samples}個必要)",
            centre,
            xytext=(30, 60),
            textcoords="offset points",
            fontsize=11,
            color="red",
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="red"),
        )
        draw_layout(ax, 8)
        ax.set_xlim(-1, 9.5)
        ax.set_ylim(-2.5, 5)
        ax.set_title(f"環境{env}・ルート8(席8)の補正後の軌跡と右折地点", loc="left", fontsize=13)
        ax.legend(loc="upper left", fontsize=9)

    # 3. env 1 example: corner + loop detected as one long right turn
    ax = axes[1, 0]
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    t1 = turns[(turns.environment == 1) & (turns.route == 8) & (turns.direction == "R")]
    long_turns = t1[np.degrees(t1.dtheta_rad) < -200].sort_values("trial_id")
    ex = long_turns.iloc[len(long_turns) // 2]
    tr = cache["trials"][ex.trial_id]
    s = tr["signals"]
    tt = s.t.to_numpy()
    fs = (len(tt) - 1) / (tt[-1] - tt[0])
    b, a_ = butter(2, tcfg.smooth_hz / (fs / 2))
    rate = np.gradient(np.degrees(filtfilt(b, a_, s.heading_rad.to_numpy())), tt)
    w = (tt >= tr["walk_start_s"] - 0.3) & (tt <= tr["walk_end_s"] + 0.3)
    ax.plot(tt[w], rate[w], c="k", lw=1.8, label="方位の変化速度(平滑化後)")
    ax.axhline(-tcfg.rate_thr_deg_s, c="red", ls="--", lw=1.2, label="右折のしきい値 −20°/s")
    ax.axhline(0, c="#999", lw=0.8)
    ex_turns = turns[turns.trial_id == ex.trial_id]
    for r in ex_turns.itertuples():
        col = "#0072B2" if r.direction == "L" else "#D55E00"
        ax.axvspan(r.t_start, r.t_end, color=col, alpha=0.15)
        ax.text(
            (r.t_start + r.t_end) / 2,
            75,
            f"{r.direction} {np.degrees(r.dtheta_rad):+.0f}°",
            ha="center",
            fontsize=12,
            fontweight="bold",
            color=col,
        )
    ax.annotate(
        "x≈8 の右折とテーブル回り込みの間で\n速度が −20°/s より上に戻らない\n→ 1つの長い右折になる",
        (ex.t_start + 0.4 * (ex.t_end - ex.t_start), -25),
        xytext=(10, -95),
        textcoords="offset points",
        fontsize=11,
        arrowprops=dict(arrowstyle="->"),
    )
    ax.set_ylim(-130, 100)
    ax.set_xlabel("時刻 [s]")
    ax.set_ylabel("方位の変化速度 [°/s]")
    ax.set_title(
        f"環境1の例({ex.trial_id}):角と回り込みが1つの右折につながる", loc="left", fontsize=13
    )
    ax.legend(loc="lower left", fontsize=9)

    # 4. density check
    ax = axes[1, 1]
    sd_grid = np.linspace(0.2, 1.3, 200)
    ax.plot(
        sd_grid,
        needed_n(sd_grid, cfg.eps_m, cfg.min_samples),
        c="k",
        lw=2,
        label=f"密集の中心ができるのに必要な点の数(eps {cfg.eps_m} m・{cfg.min_samples}個)",
    )
    ax.fill_between(sd_grid, needed_n(sd_grid, cfg.eps_m, cfg.min_samples), 400, color="#e8f3ec")
    ax.text(0.95, 260, "この領域ならまとまりになる", fontsize=11, color="#1f7a4d")
    for env, mk in ((1, "o"), (2, "s")):
        t = turns[turns.environment == env]
        for r in anchors[anchors.environment == env].itertuples():
            xy = t[t.anchor_id == r.anchor_id][["ax", "ay"]].to_numpy()
            ax.scatter(spread(xy), len(xy), marker=mk, s=70, c="#0072B2", edgecolors="k", zorder=5)
            ax.annotate(
                f"環境{env} {r.anchor_id}",
                (spread(xy), len(xy)),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=9,
            )
        fx = far_groups[env]
        ax.scatter(spread(fx), len(fx), marker=mk, s=150, c="red", edgecolors="k", zorder=6)
        ax.annotate(
            f"環境{env} x≈8 の右折",
            (spread(fx), len(fx)),
            xytext=(6, -14),
            textcoords="offset points",
            fontsize=10,
            color="red",
            fontweight="bold",
        )
    ax.scatter(
        [], [], marker="o", c="#0072B2", edgecolors="k", label="できたアンカー(環境1 ○ / 環境2 □)"
    )
    ax.scatter(
        [], [], marker="o", c="red", edgecolors="k", label="x≈8 m の右折(アンカーにならない)"
    )
    ax.set_xlim(0.2, 1.3)
    ax.set_ylim(0, 400)
    ax.set_xlabel("点の広がり(標準偏差)[m]")
    ax.set_ylabel("点の数")
    ax.set_title("広がりが大きいほど、まとまりに必要な点の数が急に増える", loc="left", fontsize=13)
    ax.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT / "route8_far_right_turn.png", dpi=85, bbox_inches="tight")
    print(ex.trial_id)
    for env, fx in far_groups.items():
        print(
            env,
            len(fx),
            round(spread(fx), 2),
            round(float(needed_n(np.array([spread(fx)]), cfg.eps_m, cfg.min_samples)[0]), 1),
        )


if __name__ == "__main__":
    main()

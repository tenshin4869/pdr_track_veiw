"""Step 6k: explain two requirements with figures (no method change).

relations_explain.png - S3: what d / (s1 + s2) and the direction difference mean (schematic),
  and where every pair of real routes falls (crowded / in a row / separate), coloured by the
  true furniture of the two routes (evaluation only).
sigma_b_explain.png   - S5 sigma-b: PDR error grows with the distance walked since the last
  correction; (1) idea, (2) anchors: scatter of turn points vs distance since the previous
  anchor, (3) one-seat routes: spread of seat points vs distance since the last anchor used.
Usage: uv run python scripts/06k_relation_sigma_explain.py
Needs outputs/06_seats/seat_points.csv, outputs/03_anchors/route8/turns.csv,
outputs/04_passage/sequences.csv.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse

from seatcount.layout import SEAT_FURNITURE, configure_style

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats"
A_CROWD, B_ROW, THETA = 0.5, 2.0, 30.0  # requirement draft values (D3)


def blocks(g: pd.DataFrame) -> dict:
    out = {}
    for r, m in g.groupby("route"):
        xy = m[["px", "py"]].to_numpy()
        c = xy.mean(0)
        u = np.linalg.eigh(np.cov((xy - c).T))[1][:, -1]
        vc = m.seat.value_counts()
        fur = {SEAT_FURNITURE[int(s)] for s in vc.index[vc >= 10]}
        out[r] = dict(
            c=c, u=u, s=float(((xy - c) @ u).std()), fur=fur.pop() if len(fur) == 1 else "mixed"
        )
    return out


def axis_diff(u, v) -> float:
    return float(np.degrees(np.arccos(min(1.0, abs(float(u @ v))))))


def relations_figure(pts: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(22, 8.5), gridspec_kw={"width_ratios": [1, 1.15]})
    # schematic
    ax = axes[0]
    for cx, s, col in ((0.0, 0.6, "#0072B2"), (2.2, 0.8, "#E69F00")):
        ax.add_patch(Ellipse((cx, 0), 4 * s, 0.6, fc=col, alpha=0.25, ec=col, lw=2))
        ax.scatter(cx, 0, s=160, c=col, edgecolors="k", zorder=5)
        ax.annotate(
            "",
            xy=(cx + s, -0.55),
            xytext=(cx - s, -0.55),
            arrowprops=dict(arrowstyle="<->", color=col, lw=2),
        )
    ax.text(0, -0.8, "広がり s₁(= ±1 標準偏差)", ha="center", color="#0072B2", fontsize=12)
    ax.text(2.2, -0.8, "広がり s₂", ha="center", color="#E69F00", fontsize=12)
    ax.annotate("", xy=(2.2, 0.55), xytext=(0, 0.55), arrowprops=dict(arrowstyle="<->", lw=2))
    ax.text(1.1, 0.68, "代表点の距離 d", ha="center", fontsize=13)
    ax.text(
        -1.6,
        2.9,
        "物差し = 2 つのブロックの大きさ s₁ + s₂\n"
        "比 = d ÷ (s₁ + s₂)(単位のない数。店の広さに関係しない)\n\n"
        f"・比 < {A_CROWD}:ブロックが大きく重なる → 密集(同じ場所に複数の経路)\n"
        f"・{A_CROWD} ≤ 比 < {B_ROW} で向きがそろう(差 < {THETA:g}°)→ 一列(隣どうし)\n"
        "・それ以外 → 別の家具",
        fontsize=12,
        va="top",
    )
    ax.set_xlim(-1.8, 4.2)
    ax.set_ylim(-1.1, 3.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("S3 の条件の意味(模式図)", loc="left", fontsize=14)
    # real pairs
    ax = axes[1]
    ax.axvspan(0, A_CROWD, color="#D55E00", alpha=0.10)
    ax.add_patch(plt.Rectangle((A_CROWD, 0), B_ROW - A_CROWD, THETA, color="#0072B2", alpha=0.10))
    ax.text(A_CROWD / 2, 86, "密集", ha="center", fontsize=13, color="#a3420a", weight="bold")
    ax.text(
        (A_CROWD + B_ROW) / 2,
        THETA / 2,
        "一列",
        ha="center",
        fontsize=13,
        color="#0b5f99",
        weight="bold",
    )
    ax.text(2.4, 60, "別", ha="center", fontsize=13, color="#555", weight="bold")
    marks = {1: "o", 2: "s"}
    for env in (1, 2):
        b = blocks(pts[pts.environment == env])
        names = list(b)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                p, q = b[names[i]], b[names[j]]
                d = float(np.hypot(*(p["c"] - q["c"])))
                ratio = d / (p["s"] + q["s"])
                link = (q["c"] - p["c"]) / max(d, 1e-9)
                ang = max(axis_diff(link, p["u"]), axis_diff(link, q["u"]))
                if ratio > 3.2:
                    continue
                same = p["fur"] == q["fur"] and p["fur"] != "mixed"
                col = (
                    {"counter": "#0072B2", "table": "#D55E00"}.get(p["fur"], "#888")
                    if same
                    else "#888"
                )
                ax.scatter(ratio, ang, s=120, marker=marks[env], c=col, edgecolors="k", zorder=5)
                lab = f"{names[i].split(' → ')[-1]}系−{names[j].split(' → ')[-1]}系"
                ax.annotate(
                    f"環境{env} {lab}",
                    (ratio, ang),
                    xytext=(6, 4),
                    textcoords="offset points",
                    fontsize=9,
                )
    ax.scatter([], [], s=100, c="#0072B2", edgecolors="k", label="両方カウンターの組(正解)")
    ax.scatter([], [], s=100, c="#D55E00", edgecolors="k", label="両方テーブルの組(正解)")
    ax.scatter([], [], s=100, c="#888", edgecolors="k", label="違う家具の組(正解)")
    ax.scatter([], [], s=100, marker="o", c="w", edgecolors="k", label="○ 環境1 / □ 環境2")
    ax.set_xlim(0, 3.2)
    ax.set_ylim(0, 92)
    ax.set_xlabel("距離の比 d ÷ (s₁ + s₂)")
    ax.set_ylabel("向きの差 [°](2 点を結ぶ線と各ブロックの向きの差の大きいほう)")
    ax.set_title(
        "実データ:代表系列の組がどこに入るか(案の値 a = 0.5、b = 2.0、θ = 30°)",
        loc="left",
        fontsize=13,
    )
    ax.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "relations_explain.png", dpi=75, bbox_inches="tight")
    plt.close(fig)


def sigma_figure(pts: pd.DataFrame) -> None:
    t = pd.read_csv(ROOT / "outputs" / "03_anchors" / "route8" / "turns.csv", keep_default_na=False)
    seq = pd.read_csv(ROOT / "outputs" / "04_passage" / "sequences.csv", keep_default_na=False)
    a = t[t.anchor_id != ""].sort_values(["trial_id", "t_mid"]).copy()
    a["L"] = a.s - a.groupby("trial_id").s.shift(1).fillna(0.0)
    fig, axes = plt.subplots(1, 3, figsize=(27, 7.5))
    # (1) idea
    ax = axes[0]
    rng = np.random.default_rng(0)
    for _ in range(25):
        h = np.cumsum(rng.normal(0, 0.06, 40))
        step = 0.15 * (1 + rng.normal(0, 0.08))
        x, y = np.cumsum(step * np.cos(h)), np.cumsum(step * np.sin(h))
        ax.plot(np.r_[0, x], np.r_[0, y], c="#0072B2", alpha=0.3, lw=1)
        ax.scatter(x[19], y[19], s=10, c="#E69F00", zorder=4)
        ax.scatter(x[-1], y[-1], s=10, c="#D55E00", zorder=4)
    ax.scatter(0, 0, s=250, marker="*", c="k", zorder=6)
    ax.text(0.1, 0.25, "最後に補正した目印\n(アンカー)", fontsize=12)
    ax.text(3.0, -1.1, "3 m 歩いた所:\n散らばりが小さい", fontsize=11, color="#b07800")
    ax.text(5.6, -1.6, "6 m 歩いた所:\n散らばりが大きい", fontsize=11, color="#D55E00")
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(-2.2, 2.2)
    ax.set_title(
        "① 考え方:補正してから歩いた距離が長いほど、\n歩幅と向きの誤差が積み重なり、終点が散らばる",
        loc="left",
        fontsize=13,
    )
    # (2) anchors
    ax = axes[1]
    for env, mk in ((1, "o"), (2, "s")):
        for aid, g in a[a.environment == env].groupby("anchor_id"):
            xy = g[["ax", "ay"]].to_numpy()
            sd = float(np.sqrt(np.linalg.eigvalsh(np.cov((xy - xy.mean(0)).T)).max()))
            L = float(g.L.median())
            ax.scatter(L, sd, s=130, marker=mk, c="#0b5f99", edgecolors="k")
            ax.annotate(
                f"{aid}(環境{env})", (L, sd), xytext=(6, 4), textcoords="offset points", fontsize=10
            )
    ax.set_xlabel("直前のアンカーから歩いた距離(中央値)[m]")
    ax.set_ylabel("曲がり地点の広がり(主軸方向の標準偏差)[m]")
    ax.set_xlim(0, 6.5)
    ax.set_ylim(0, 1.0)
    ax.set_title(
        "② アンカーで ε(歩いた距離 1 m あたりの誤差)を測る案\n"
        "→ 相関は弱い:L2・R2 は複数の席の角が混ざって広い",
        loc="left",
        fontsize=13,
    )
    # (3) one-seat routes
    ax = axes[2]
    last2 = a.groupby("trial_id").s.apply(lambda s: s.iloc[-2] if len(s) >= 2 else 0.0)
    s_last = a.groupby("trial_id").s.last()
    term = seq.set_index("trial_id").seq3_term
    for env, mk in ((1, "o"), (2, "s")):
        g = pts[pts.environment == env]
        for _, m in g.groupby("route"):
            vc = m.seat.value_counts()
            seats = list(vc.index[vc >= 10])
            if len(seats) != 1:
                continue
            L = float(
                (m.trial_id.map(s_last) + m.trial_id.map(term) - m.trial_id.map(last2)).median()
            )
            xy = m[["px", "py"]].to_numpy()
            sd = float(
                ((xy - xy.mean(0)) @ np.linalg.eigh(np.cov((xy - xy.mean(0)).T))[1][:, -1]).std()
            )
            ax.scatter(L, sd, s=150, marker=mk, c="#D55E00", edgecolors="k")
            ax.annotate(
                f"席{seats[0]} の経路(環境{env})",
                (L, sd),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=10,
            )
    ax.set_xlabel("補正に使った最後のアンカーから終点まで歩いた距離 L(中央値)[m]")
    ax.set_ylabel("席の点の広がり(主軸方向の標準偏差)[m]")
    ax.set_xlim(0, 7.5)
    ax.set_ylim(0, 1.0)
    ax.set_title(
        "③ 1 席の経路(正解で選んだ、確認用):広がり = σ のはず\n"
        "→ 環境2 の 3.2 m・4.2 m は L とともに増えるが、L1 の経路(6.5 m)は外れる",
        loc="left",
        fontsize=13,
    )
    fig.suptitle(
        "σ-b(誤差は補正後に歩いた距離に比例する)の考え方と、今のデータでの確認(未検証の案)",
        fontsize=16,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(OUT / "sigma_b_explain.png", dpi=70, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_style()
    pts = pd.read_csv(OUT / "seat_points.csv")
    relations_figure(pts)
    sigma_figure(pts)


if __name__ == "__main__":
    main()

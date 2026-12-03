"""Step 4c: explain the adopted passage judgment (Step-3 sequences) with figures.

A trajectory passes an anchor when one of its detected turns (heading rate > 20 deg/s, total
>= 30 deg) of the anchor's direction lies in the anchor's cluster (the DBSCAN footprint of
the anchor's turn points, positions corrected with the anchors passed before). The sequence
is these anchors in time order.
Top: one real trajectory (env 1, seat 7): heading rate and detected turns -> turn points on
the map with the anchor clusters -> the sequence. Bottom: schematic of four cases.
Usage: uv run python scripts/04c_step3_passage_figure.py
Needs outputs/03_anchors/route8/{turns,anchors}.csv (scripts/03_anchors.py).
Output (git-ignored): outputs/04_passage/step3_passage_explain.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from scipy.signal import butter, filtfilt

from seatcount.anchors import AnchorConfig, TurnConfig, align_points
from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.layout import configure_style, draw_layout

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
SRC = ROOT / "outputs" / "03_anchors" / "route8"
OUT = ROOT / "outputs" / "04_passage"
EXAMPLE = "002_1_7_fe67e227ce97"
COL = {"L": "#0072B2", "R": "#D55E00"}
OK, NG, GRAY = "#1f7a4d", "#a3342a", "#9a9a9a"


def prefix_path(steps: pd.DataFrame, turns: pd.DataFrame, centres: dict) -> np.ndarray:
    """Path corrected like the turn points: each part only with the anchors passed before it."""
    t, xy = steps.t.to_numpy(), steps[["x", "y"]].to_numpy()
    pins, out = [], np.empty_like(xy)
    bounds = [*turns.t_mid, np.inf]
    lo = -np.inf
    for k, hi in enumerate(bounds):
        m = (t > lo) & (t <= hi)
        if m.any():
            out[m] = align_points(t[m], xy[m], list(pins), AnchorConfig())
        if k < len(turns):
            r = turns.iloc[k]
            if r.anchor_id:
                pins.append((r.t_mid, complex(r.x, r.y), centres[r.anchor_id]))
        lo = hi
    return out


def real_example(ax_rate, ax_map, ax_seq, cache, turns, anchors) -> None:
    cfg = TurnConfig()
    tr = cache["trials"][EXAMPLE]
    sig = tr["signals"]
    t = sig.t.to_numpy()
    fs = (len(t) - 1) / (t[-1] - t[0])
    b, a = butter(2, cfg.smooth_hz / (fs / 2))
    rate = np.degrees(np.gradient(filtfilt(b, a, sig.heading_rad.to_numpy()), t))
    tt = turns[turns.trial_id == EXAMPLE].sort_values("t_mid").reset_index(drop=True)
    walk = (t >= tr["walk_start_s"]) & (t <= tr["walk_end_s"])

    # (1) heading rate and the detected turns
    ax = ax_rate
    ax.plot(t[walk], rate[walk], c="#444", lw=1.5, label="向きの変わる速さ")
    for y in (cfg.rate_thr_deg_s, -cfg.rate_thr_deg_s):
        ax.axhline(y, c="k", ls="--", lw=1)
    ax.text(t[walk][0], cfg.rate_thr_deg_s + 4, f"+{cfg.rate_thr_deg_s:g}°/s", fontsize=10)
    ax.text(t[walk][0], -cfg.rate_thr_deg_s - 12, f"−{cfg.rate_thr_deg_s:g}°/s", fontsize=10)
    for k, r in tt.iterrows():
        ax.axvspan(r.t_start, r.t_end, color=COL[r.direction], alpha=0.18)
        side = "左" if r.direction == "L" else "右"
        lab = f"曲がり{k + 1}\n{side} {np.degrees(abs(r.dtheta_rad)):.0f}°"
        ax.text(
            (r.t_start + r.t_end) / 2,
            0.97,
            lab,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10,
            color=COL[r.direction],
        )
    ax.set_xlabel("時刻 [s]")
    ax.set_ylabel("向きの変わる速さ [°/s](+ = 左)")
    ax.set_title(
        "① 曲がりを見つける:20°/s を超えて同じ向きに回り続け、合計 30° 以上回った区間",
        loc="left",
        fontsize=12,
    )

    # (2) map: anchor clusters, the trajectory, turn points
    ax = ax_map
    e = anchors[anchors.environment == 1]
    centres = {r.anchor_id: complex(r.x, r.y) for r in e.itertuples()}
    mem = turns[(turns.environment == 1) & (turns.anchor_id != "")]
    for d in ("L", "R"):
        m = mem[mem.direction == d]
        ax.scatter(m.ax, m.ay, s=10, c=COL[d], alpha=0.28, edgecolors="none")
    draw_layout(ax, 7)
    for r in e.itertuples():
        ax.scatter(r.x, r.y, s=200, marker="*", c=COL[r.direction], edgecolors="k", zorder=5)
        ax.annotate(
            r.anchor_id,
            (r.x, r.y),
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=12,
            weight="bold",
        )
    steps = tr["steps"].iloc[: tr["end_step_index"] + 2]
    path = prefix_path(steps, tt, centres)
    ax.plot(path[:, 0], path[:, 1], c="#333", lw=2)
    for k, r in tt.iterrows():
        ok = bool(r.anchor_id)
        ax.scatter(
            r.ax,
            r.ay,
            s=170,
            c=COL[r.direction] if ok else "white",
            edgecolors=COL[r.direction],
            lw=2.5,
            zorder=7,
        )
        ax.annotate(
            str(k + 1),
            (r.ax, r.ay),
            ha="center",
            va="center",
            fontsize=9,
            zorder=8,
            color="white" if ok else COL[r.direction],
            weight="bold",
        )
        if not ok:
            ax.annotate(
                "どのまとまりにも\n入らない → 数えない",
                (r.ax, r.ay),
                xytext=(-10, -75),
                textcoords="offset points",
                fontsize=10,
                color=NG,
                arrowprops=dict(arrowstyle="->", color=NG),
            )
    ax.set_xlim(-0.5, 8.5)
    ax.set_ylim(-1.2, 4.6)
    ax.set_title(
        "② 曲がり地点(●)が、同じ向きのアンカーのまとまり(薄い点の集まり)に入っているか",
        loc="left",
        fontsize=12,
    )

    # (3) the sequence
    ax = ax_seq
    ax.axis("off")
    ax.set_title("③ 入ったアンカーを、通った順に並べる", loc="left", fontsize=12)
    x = 0.02
    for k, r in tt.iterrows():
        ok = bool(r.anchor_id)
        text = r.anchor_id if ok else "×"
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.45),
                0.13,
                0.25,
                boxstyle="round,pad=0.01",
                transform=ax.transAxes,
                fc=COL[r.direction] if ok else "white",
                ec=COL[r.direction],
                lw=2,
            )
        )
        ax.text(
            x + 0.065,
            0.575,
            text,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=16,
            color="white" if ok else COL[r.direction],
            weight="bold",
        )
        ax.text(x + 0.065, 0.36, f"曲がり{k + 1}", transform=ax.transAxes, ha="center", fontsize=10)
        x += 0.19
    seq = " → ".join(tt.anchor_id[tt.anchor_id != ""])
    ax.text(0.02, 0.12, f"アンカー系列:{seq}", transform=ax.transAxes, fontsize=16, weight="bold")
    ax.text(
        0.02,
        0.0,
        "(曲がり3 は右折だが、どの右折アンカーのまとまりにも入らないので系列に入れない)",
        transform=ax.transAxes,
        fontsize=10,
        color="#555",
    )


def cartoon(ax, title, verdict, ok, turn_pts, path, slow=False):
    """Anchor cluster (right turn) + one trajectory + its detected turn."""
    rng = np.random.default_rng(1)
    pts = rng.normal((0, 0), (0.35, 0.3), (60, 2))
    ax.scatter(pts[:, 0], pts[:, 1], s=12, c=COL["R"], alpha=0.25)
    ax.scatter(0, 0, s=260, marker="*", c=COL["R"], edgecolors="k", zorder=5)
    ax.text(0.15, 0.25, "右折アンカー", fontsize=10)
    ax.plot(path[:, 0], path[:, 1], c="#333", lw=2.2, ls=":" if slow else "-")
    for x, y, d in turn_pts:
        ax.scatter(x, y, s=180, c=COL[d], edgecolors="k", zorder=6)
    ax.set_title(f"{title}\n→ {verdict}", loc="left", fontsize=12, color=OK if ok else NG)
    ax.set_xlim(-2.6, 2.0)
    ax.set_ylim(-2.4, 1.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def schematic(axes) -> None:
    right = np.array([[-2.5, 0.0], [-0.1, 0.0], [0.0, -0.1], [0.0, -2.3]])
    cartoon(
        axes[0],
        "A:右折を検出し、地点がまとまりの中",
        "通過(系列に R を入れる)",
        True,
        [(-0.02, -0.03, "R")],
        right,
    )
    off = right + [0.0, 1.1]
    off[-1] = [0.0, -2.3]
    off = np.array([[-2.5, 1.1], [-0.1, 1.1], [0.0, 1.0], [0.0, -2.3]])
    cartoon(
        axes[1],
        "B:右折を検出したが、地点がまとまりの外\n(位置のずれ)",
        "通過にならない(欠落)",
        False,
        [(0.0, 1.05, "R")],
        off,
    )
    arc = np.column_stack(
        [
            -1.8 + 1.8 * np.sin(np.linspace(0, np.pi / 2, 40)),
            -1.8 + 1.8 * np.cos(np.linspace(0, np.pi / 2, 40)),
        ]
    )
    slow = np.vstack([[[-2.5, 0.0]], arc, [[0.0, -2.3]]])
    cartoon(
        axes[2],
        "C:ゆっくり大回りで、曲がりとして検出されない\n(20°/s に届かない)",
        "通過にならない(欠落)",
        False,
        [],
        slow,
        slow=True,
    )
    left = np.array([[-2.5, 0.0], [-0.1, 0.0], [0.0, 0.1], [0.0, 1.5]])
    cartoon(
        axes[3],
        "D:地点はまとまりの中だが、左折",
        "右折アンカーは通過にならない\n(左折アンカーなら通過)",
        False,
        [(-0.02, 0.03, "L")],
        left,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    turns = pd.read_csv(SRC / "turns.csv", keep_default_na=False)
    anchors = pd.read_csv(SRC / "anchors.csv")
    fig = plt.figure(figsize=(24, 21))
    gs = fig.add_gridspec(3, 4, height_ratios=[0.8, 1.35, 0.95])
    real_example(
        fig.add_subplot(gs[0, :2]),
        fig.add_subplot(gs[1, :2]),
        fig.add_subplot(gs[0, 2:]),
        cache,
        turns,
        anchors,
    )
    ax_note = fig.add_subplot(gs[1, 2:])
    ax_note.axis("off")
    ax_note.set_title(
        "通過の条件(すべて満たすとき、そのアンカーを通過したとする)", loc="left", fontsize=13
    )
    notes = [
        ("1. 曲がりとして検出された", "向きの変わる速さが 20°/s を超え、合計 30° 以上回った"),
        ("2. 向きが同じ", "右折アンカーには右折だけ、左折アンカーには左折だけ"),
        (
            "3. 位置がまとまりの中",
            "曲がり地点(手前のアンカーで補正した位置)が、\n"
            "アンカーの点の集まり(半径 0.5 m でつながった範囲)に入る",
        ),
        ("4. 1 本につき 1 回", "同じアンカーで 2 回曲がったら、中心に近い 1 つだけを数える"),
    ]
    for i, (h, d) in enumerate(notes):
        y = 0.9 - i * 0.22
        ax_note.text(0.0, y, h, fontsize=15, weight="bold", transform=ax_note.transAxes)
        ax_note.text(0.03, y - 0.05, d, fontsize=12, va="top", transform=ax_note.transAxes)
    ax_note.text(
        0.0,
        0.0,
        "弱点:曲がりを検出し損ねる/地点がずれる と、そのアンカーが系列から抜ける(下の B・C)",
        fontsize=12,
        color=NG,
        transform=ax_note.transAxes,
    )
    schematic([fig.add_subplot(gs[2, k]) for k in range(4)])
    fig.suptitle(
        f"採用した通過判定(Step 3 の系列):実データの例(環境1・席7・{EXAMPLE})と4つの場合",
        fontsize=17,
        y=1.0,
    )
    fig.tight_layout()
    fig.savefig(OUT / "step3_passage_explain.png", dpi=70, bbox_inches="tight")


if __name__ == "__main__":
    main()

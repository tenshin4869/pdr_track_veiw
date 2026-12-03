"""Step 3q: explain the turn representative point - current (half-turn point) vs proposal
(intersection of the straight legs before and after the turn).

Panels: (1-2) schematic, three walkers with tight / medium / wide turns at one corner;
(3) a real wide turn (env 1, the corridor-entry right turn R1) with both points.
Usage: uv run python scripts/03q_turn_point_figure.py
Needs outputs/03_anchors/route8/turns.csv (scripts/03_anchors.py).
Output (git-ignored): outputs/03_anchors/route8/turn_point_current_vs_vertex.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from seatcount.anchors import TurnConfig
from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.layout import configure_style

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
OUT = ROOT / "outputs" / "03_anchors" / "route8"
RADII = {"小回り": 0.25, "中くらい": 0.7, "大回り": 1.3}
COLS = {"小回り": "#0072B2", "中くらい": "#009E73", "大回り": "#CC79A7"}
LEG_S = 1.2  # seconds of straight walking used before / after a turn for the leg lines


def corner_path(r: float) -> np.ndarray:
    """Walk east along y=0 to the corner (0,0), turn left 90 deg with radius r, walk north."""
    a = np.linspace(-np.pi / 2, 0, 40)  # arc from (-r, 0) to (0, r) around centre (-r, r)
    arc = np.column_stack([-r + r * np.cos(a), r + r * np.sin(a)])
    before = np.column_stack([np.linspace(-3, -r, 20), np.zeros(20)])
    after = np.column_stack([np.zeros(20), np.linspace(r, 3, 20)])
    return np.vstack([before, arc, after])


def intersect(p0, d0, p1, d1):
    """Intersection of the lines p0 + s d0 and p1 + u d1 (None if nearly parallel)."""
    m = np.column_stack([d0, -d1])
    if abs(np.linalg.det(m)) < 1e-3:
        return None
    s, _ = np.linalg.solve(m, p1 - p0)
    return p0 + s * d0


def schematic(ax_cur, ax_new) -> None:
    for ax, title in (
        (ax_cur, "現在の方法:回転が半分に達した点"),
        (ax_new, "改善案:曲がる前後の直線を延ばした交点"),
    ):
        for name, r in RADII.items():
            path = corner_path(r)
            ax.plot(path[:, 0], path[:, 1], c=COLS[name], lw=2.2, label=f"{name}(半径 {r} m)")
            if ax is ax_cur:
                half = np.array([-r + r * np.cos(-np.pi / 4), r + r * np.sin(-np.pi / 4)])
                ax.scatter(*half, s=140, c=COLS[name], edgecolors="k", zorder=5)
            else:
                ax.plot([-3, 0.6], [0, 0], ":", c=COLS[name], lw=1.2)
                ax.plot([0, 0], [-0.6, 3], ":", c=COLS[name], lw=1.2)
        if ax is ax_new:
            ax.scatter(0, 0, s=260, marker="*", c="k", zorder=6, label="3人とも同じ交点")
        ax.annotate(
            "角", (0.05, 0.05), xytext=(0.6, 0.9), fontsize=12, arrowprops=dict(arrowstyle="->")
        )
        ax.set_xlim(-3, 2.2)
        ax.set_ylim(-1.2, 3)
        ax.set_aspect("equal")
        ax.set_title(title, loc="left", fontsize=12)
        ax.legend(loc="upper left", fontsize=9)
    gaps = "\n".join(f"  {n}:{r * (np.sqrt(2) - 1):.2f} m" for n, r in RADII.items())
    msg_cur = "曲がり方の大小で、代表点が\n角の内側に散らばる\n\n●と角の距離\n" + gaps
    msg_new = "曲がる前と後のまっすぐな\n進路は、だれでも同じ線の上\n→ 交点は角に集まる"
    ax_cur.text(0.3, 2.9, msg_cur, fontsize=11, color="#a3342a", va="top")
    ax_new.text(0.3, 2.9, msg_new, fontsize=11, color="#1f7a4d", va="top")


def real_example(ax) -> None:
    cfg = TurnConfig()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    turns = pd.read_csv(OUT / "turns.csv", keep_default_na=False)
    r1 = turns[(turns.environment == 1) & (turns.anchor_id == "R1")].copy()
    r1["dur"] = r1.t_end - r1.t_start
    ex = r1.sort_values("dur").iloc[int(len(r1) * 0.9)]  # a wide (long) turn
    tr = cache["trials"][ex.trial_id]
    st, sig = tr["steps"], tr["signals"]
    t = sig.t.to_numpy()
    fs = (len(t) - 1) / (t[-1] - t[0])
    b, a = butter(2, cfg.smooth_hz / (fs / 2))
    h = filtfilt(b, a, sig.heading_rad.to_numpy())
    tt = np.linspace(st.t.iloc[0], st.t.iloc[tr["end_step_index"] + 1], 400)
    xy = np.column_stack([np.interp(tt, st.t, st.x), np.interp(tt, st.t, st.y)])
    ax.plot(xy[:, 0], xy[:, 1], c="#888", lw=2, label="PDR 軌跡(補正前)")
    m = (tt >= ex.t_start) & (tt <= ex.t_end)
    ax.plot(xy[m, 0], xy[m, 1], c="#D55E00", lw=5, alpha=0.6, label="検出した右折の区間")

    def pos(tq):
        return np.array([np.interp(tq, st.t, st.x), np.interp(tq, st.t, st.y)])

    def heading(t0, t1):
        sel = (t >= t0) & (t <= t1)
        hm = np.angle(np.exp(1j * h[sel]).mean())
        return np.array([np.cos(hm), np.sin(hm)])

    p_in, d_in = pos(ex.t_start), heading(ex.t_start - LEG_S, ex.t_start)
    p_out, d_out = pos(ex.t_end), heading(ex.t_end, ex.t_end + LEG_S)
    v = intersect(p_in, d_in, p_out, d_out)
    for p, d, lab in (
        (p_in, d_in, "曲がる前の進路を延ばした線"),
        (p_out, d_out, "曲がった後の進路を延ばした線"),
    ):
        ax.plot(*np.column_stack([p - 2.5 * d, p + 2.5 * d]), "--", c="#333", lw=1.3, label=lab)
    lab_cur = "現在の代表点(回転が半分)"
    ax.scatter(ex.x, ex.y, s=180, c="#D55E00", edgecolors="k", zorder=6, label=lab_cur)
    if v is not None:
        ax.scatter(*v, s=320, marker="*", c="k", zorder=7, label="改善案の代表点(交点)")
        ax.annotate(
            f"{np.hypot(*(v - [ex.x, ex.y])):.2f} m の差",
            ((v[0] + ex.x) / 2, (v[1] + ex.y) / 2),
            xytext=(30, -30),
            textcoords="offset points",
            fontsize=11,
            arrowprops=dict(arrowstyle="->"),
        )
    ax.set_xlim(min(xy[:, 0].min(), 0) - 0.5, xy[:, 0].max() + 0.5)
    ax.set_ylim(min(xy[:, 1].min(), 0) - 0.5, xy[:, 1].max() + 0.5)
    ax.set_aspect("equal")
    ax.set_title(
        f"実データの例:環境1・通路に入る右折(R1)・{ex.trial_id}\n"
        f"右折 {np.degrees(ex.dtheta_rad):.0f}°、"
        f"{ex.t_end - ex.t_start:.1f} 秒かけて大回り",
        loc="left",
        fontsize=12,
    )
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def main() -> None:
    configure_style()
    fig = plt.figure(figsize=(20, 13))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
    schematic(fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]))
    real_example(fig.add_subplot(gs[1, :]))
    fig.suptitle("曲がりの代表点:現在の方法と改善案", fontsize=16)
    fig.tight_layout()
    fig.savefig(OUT / "turn_point_current_vs_vertex.png", dpi=85, bbox_inches="tight")


if __name__ == "__main__":
    main()

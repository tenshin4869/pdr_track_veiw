"""Step 3h: how a turn is detected, shown on one real trajectory (explanation figure).

Usage: uv run python scripts/03h_turn_detection_figure.py [--trial TRIAL_ID]
Output (git-ignored): outputs/03_anchors/route8/turn_detection_example[_<trial>].png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt

from seatcount.anchors import TurnConfig, detect_turns
from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.layout import configure_style, draw_layout

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
OUT = ROOT / "outputs" / "03_anchors" / "route8"
COL = {"L": "#0072B2", "R": "#D55E00"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", default=None, help="trial_id (default: a route-7 trial of env 2)")
    ap.add_argument("--valley-split", action="store_true", help="split long turns at rate valleys")
    args = ap.parse_args()
    configure_style()
    cfg = TurnConfig(split_at_valleys=args.valley_split)
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    inv = cache["inventory"]
    tid = args.trial or sorted(inv.trial_id[(inv.environment == 2) & (inv.route == 7)])[10]
    tr = cache["trials"][tid]
    sig, st = tr["signals"], tr["steps"].iloc[: tr["end_step_index"] + 2]
    turns = detect_turns(sig, tr["steps"], tr["walk_start_s"], tr["walk_end_s"], cfg)

    t = sig.t.to_numpy()
    fs = (len(t) - 1) / (t[-1] - t[0])
    b, a = butter(2, cfg.smooth_hz / (fs / 2))
    h_raw = np.degrees(sig.heading_rad.to_numpy())
    h = np.degrees(filtfilt(b, a, sig.heading_rad.to_numpy()))
    rate = np.gradient(h, t)
    bv, av = butter(2, cfg.valley_smooth_hz / (fs / 2))
    rate_v = np.gradient(np.degrees(filtfilt(bv, av, sig.heading_rad.to_numpy())), t)
    w = (t >= tr["walk_start_s"] - 0.5) & (t <= tr["walk_end_s"] + 0.5)

    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25])
    ax_map = fig.add_subplot(gs[:, 0])
    ax_h = fig.add_subplot(gs[0, 1])
    ax_r = fig.add_subplot(gs[1, 1], sharex=ax_h)

    # (1) trajectory with the turn spans and turn points
    ax_map.plot(st.x, st.y, "-o", c="#888", ms=3, lw=1.5, label="PDR 軌跡(補正前)")
    for r in turns.itertuples():
        m = (st.t >= r.t_start) & (st.t <= r.t_end)
        seg_t = np.linspace(r.t_start, r.t_end, 30)
        ax_map.plot(
            np.interp(seg_t, st.t, st.x),
            np.interp(seg_t, st.t, st.y),
            c=COL[r.direction],
            lw=5,
            alpha=0.5,
        )
        ax_map.scatter(r.x, r.y, s=220, marker="*", c=COL[r.direction], edgecolors="k", zorder=5)
        ax_map.annotate(
            f"{r.direction} {np.degrees(r.dtheta_rad):+.0f}°",
            (r.x, r.y),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=12,
            fontweight="bold",
        )
        del m
    draw_layout(ax_map)
    ax_map.set_xlim(-1, 9.5)
    ax_map.set_ylim(-1.5, 5)
    ax_map.set_title(f"① 軌跡と検出した曲がり({tid})", loc="left")
    ax_map.plot([], [], c=COL["L"], lw=5, alpha=0.5, label="左折の区間")
    ax_map.plot([], [], c=COL["R"], lw=5, alpha=0.5, label="右折の区間")
    ax_map.scatter(
        [], [], s=150, marker="*", c="w", edgecolors="k", label="曲がり地点(回転が半分の時刻)"
    )
    ax_map.legend(loc="upper left", fontsize=9)

    # (2) heading over time
    ax_h.plot(t[w], h_raw[w], c="#bbb", lw=1, label="方位(ジャイロ積分そのまま)")
    ax_h.plot(t[w], h[w], c="k", lw=2, label=f"方位({cfg.smooth_hz} Hz で平滑化)")
    for r in turns.itertuples():
        ax_h.axvspan(r.t_start, r.t_end, color=COL[r.direction], alpha=0.15)
        hm = np.interp(r.t_mid, t, h)
        ax_h.plot(r.t_mid, hm, "*", ms=16, c=COL[r.direction], mec="k")
        h0, h1 = np.interp(r.t_start, t, h), np.interp(r.t_end, t, h)
        ax_h.annotate(
            "",
            xy=(r.t_end, h1),
            xytext=(r.t_end, h0),
            arrowprops=dict(arrowstyle="<->", color=COL[r.direction], lw=1.5),
        )
        ax_h.text(
            r.t_end + 0.1,
            (h0 + h1) / 2,
            f"回転角\n{h1 - h0:+.0f}°",
            fontsize=10,
            color=COL[r.direction],
            va="center",
        )
    ax_h.set_ylabel("方位 [°](反時計回りが正)")
    ax_h.set_title("② 方位の時間変化:区間の始めと終わりの方位の差 = 回転角", loc="left")
    ax_h.legend(loc="lower left", fontsize=9)

    # (3) heading rate with thresholds
    ax_r.plot(
        t[w], rate[w], c="k", lw=1.8, label=f"方位の変化速度({cfg.smooth_hz} Hz:曲がり区間の判定)"
    )
    ax_r.plot(
        t[w],
        rate_v[w],
        c="#7b3fa0",
        lw=1.2,
        ls="--",
        label=f"方位の変化速度({cfg.valley_smooth_hz} Hz:区間内の谷=角を探す)",
    )
    for sgn in (1, -1):
        ax_r.axhline(sgn * cfg.rate_thr_deg_s, c="red", ls="--", lw=1)
    ax_r.text(
        t[w][0],
        cfg.rate_thr_deg_s + 3,
        f"+{cfg.rate_thr_deg_s:.0f}°/s(左折のしきい値)",
        color="red",
        fontsize=9,
    )
    ax_r.text(
        t[w][0],
        -cfg.rate_thr_deg_s - 10,
        f"−{cfg.rate_thr_deg_s:.0f}°/s(右折のしきい値)",
        color="red",
        fontsize=9,
    )
    for r in turns.itertuples():
        ax_r.axvspan(r.t_start, r.t_end, color=COL[r.direction], alpha=0.15)
    ax_r.axhline(0, c="#999", lw=0.8)
    ax_r.set_xlabel("時刻 [s]")
    ax_r.set_ylabel("変化速度 [°/s]")
    ax_r.set_title("③ しきい値を超えて同じ向きに回り続ける区間 = 1つの曲がり", loc="left")
    ax_r.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    name = "turn_detection_example" + (f"_{tid}" if args.trial else "")
    fig.savefig(OUT / f"{name}.png", dpi=95, bbox_inches="tight")
    print(tid)
    print(turns.assign(dtheta_deg=np.degrees(turns.dtheta_rad)).round(2).to_string(index=False))


if __name__ == "__main__":
    main()

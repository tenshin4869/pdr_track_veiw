"""Look at the sensor signals around the end of walking: is there a sitting-down signature?

Draft §6 (endpoint) says sitting-specific waveforms are future work; this only inspects.
Route 9 is left out (route8 mode). Seat labels are used only to colour / group the figures.

Output: outputs/08_sitting_signals/
- examples.png: 6 recordings (3 counter, 3 table), walk end -4 s .. recording end
- average.png: all recordings aligned at the walk end, median and 25-75 % band, per seat type
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from seatcount.io import build_inventory, load_recording
from seatcount.layout import SEAT_FURNITURE
from seatcount.pdr import G, PDRConfig, has_valid_start, run_pdr

DATA = Path("data/20260917_実験データ")
OUT = Path("outputs/08_sitting_signals")
PRE_S = 4.0  # seconds shown before the last step
GRID = np.arange(-PRE_S, 4.0, 0.02)  # common time axis for the average (s from the last step)
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]


def signals(path):
    """Gravity-frame signals of one recording, time relative to the last step."""
    rec = load_recording(path)
    res = run_pdr(rec, PDRConfig())
    t = rec["gyro"]["t"].to_numpy()

    def on_t(k):
        return np.column_stack([np.interp(t, rec[k]["t"], rec[k][c]) for c in "xyz"])

    acc, grav, gyro = on_t("acc"), on_t("gravity"), on_t("gyro")
    up = grav / np.linalg.norm(grav, axis=1, keepdims=True)
    fs = (len(t) - 1) / (t[-1] - t[0])
    b, a = butter(2, 5.0 / (fs / 2))  # 5 Hz low-pass, display only
    av = (acc * up).sum(1) - G
    ah = np.linalg.norm(acc - (acc * up).sum(1, keepdims=True) * up, axis=1)
    walk = (t > res.walk_end_s - 1.5) & (t < res.walk_end_s)  # posture while walking
    ref = up[walk].mean(0)
    ref /= np.linalg.norm(ref)
    tilt = np.degrees(np.arccos(np.clip(up @ ref, -1, 1)))
    return (
        res,
        pd.DataFrame(
            {
                "t": t - res.walk_end_s,
                "acc_v": filtfilt(b, a, av),
                "acc_h": filtfilt(b, a, ah),
                "yaw": (gyro * up).sum(1),
                "gyro": np.linalg.norm(gyro, axis=1),
                "tilt": tilt,
            }
        ),
        res.stop_start_s - res.walk_end_s,
    )


PANELS = [
    ("acc_v", "上下の加速度\n(m/s², 上が正)"),
    ("acc_h", "水平の加速度\nの大きさ (m/s²)"),
    ("gyro", "回転の速さ\n(rad/s)"),
    ("tilt", "スマホの傾きの変化\n(歩行中から, °)"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inv = build_inventory(DATA, with_hash=False)
    inv = inv[inv.route != 9].reset_index(drop=True)
    inv["type"] = inv.seat.map(SEAT_FURNITURE)

    data = []
    for r in inv.itertuples():
        try:
            res, sig, stop = signals(r.path)
        except ValueError:
            continue
        if has_valid_start(res):
            data.append((r, sig, stop))
    print(f"recordings: {len(data)}")

    # Examples: 3 counter + 3 table, different subjects and seats, fixed choice (seed 0).
    rng = np.random.default_rng(0)
    picks, used = [], set()
    for typ in ("counter", "table"):
        cand = [d for d in data if d[0].type == typ]
        for i in rng.permutation(len(cand)):
            r = cand[i][0]
            if r.subject in used or any(p[0].seat == r.seat for p in picks):
                continue
            picks.append(cand[i])
            used.add(r.subject)
            if sum(p[0].type == typ for p in picks) == 3:
                break

    fig, axes = plt.subplots(len(PANELS), len(picks), figsize=(3.2 * len(picks), 9), sharex=True)
    for j, (r, sig, stop) in enumerate(picks):
        w = sig[sig.t >= -PRE_S]
        for i, (col, lab) in enumerate(PANELS):
            ax = axes[i, j]
            ax.plot(w.t, w[col], lw=0.9, color="C0" if r.type == "counter" else "C3")
            ax.axvline(0, color="k", lw=0.8, ls="--")
            if np.isfinite(stop):
                ax.axvline(stop, color="gray", lw=0.8, ls=":")
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(lab, fontsize=9)
        jp = "カウンター" if r.type == "counter" else "テーブル"
        axes[0, j].set_title(f"被験者{r.subject} 席{r.seat}({jp})", fontsize=10)
        axes[-1, j].set_xlabel("最後の一歩からの時間 (s)")
    fig.suptitle("最後の一歩(破線)の前後の波形。点線 = 止まったと判定した時刻。右端 = 録音の終わり")
    fig.tight_layout()
    fig.savefig(OUT / "examples.png", dpi=130)
    plt.close(fig)

    # Average over all recordings, aligned at the last step.
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(8, 9), sharex=True)
    rows = []
    for typ, color, jp in (("counter", "C0", "カウンター"), ("table", "C3", "テーブル")):
        sel = [d for d in data if d[0].type == typ]
        for i, (col, lab) in enumerate(PANELS):
            m = np.array(
                [
                    np.where(
                        (GRID >= s.t.min()) & (GRID <= s.t.max()),
                        np.interp(GRID, s.t, s[col]),
                        np.nan,
                    )
                    for _, s, _ in sel
                ]
            )
            n = np.sum(~np.isnan(m), axis=0)
            ok = n >= 0.5 * len(sel)  # show only where at least half still record
            q = np.nanpercentile(m[:, ok], [25, 50, 75], axis=0)
            ax = axes[i]
            ax.fill_between(GRID[ok], q[0], q[2], color=color, alpha=0.2)
            ax.plot(GRID[ok], q[1], color=color, lw=1.2, label=f"{jp}({len(sel)} 本)")
            ax.axvline(0, color="k", lw=0.8, ls="--")
            ax.set_ylabel(lab, fontsize=9)
            ax.grid(alpha=0.3)
        rows.append(
            {
                "type": typ,
                "n": len(sel),
                "post_s_median": np.median([s.t.max() for _, s, _ in sel]),
                "stop_after_last_step_s_median": np.nanmedian([st for *_, st in sel]),
            }
        )
    axes[0].legend(fontsize=9)
    axes[-1].set_xlabel("最後の一歩からの時間 (s)")
    fig.suptitle("全録音を最後の一歩でそろえた波形(線 = 中央値、帯 = 25〜75 %)")
    fig.tight_layout()
    fig.savefig(OUT / "average.png", dpi=130)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    print(pd.DataFrame(rows).round(2))


if __name__ == "__main__":
    main()

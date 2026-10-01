"""Step 3d: one real trajectory before/after re-anchoring, for the method explanation.

Usage: uv run python scripts/03d_explain_example.py
Outputs (git-ignored): outputs/03_anchors/explain/real_example.png, real_example_segments.csv
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.anchors import (
    AnchorConfig,
    TurnConfig,
    _segment_factor,
    align_points,
    extract_anchors_reanchored,
    trajectory_pins,
)
from seatcount.experiment import all_turns, cache_for_mode, pdr_cache
from seatcount.layout import configure_style, draw_layout
from seatcount.plots import DIR_COLORS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
MODE = "route8"  # routes 8 and 9 are never analysed together
OUT = ROOT / "outputs" / "03_anchors" / MODE / "explain"
CFG = AnchorConfig()  # final setting
ENV, ROUTE = 2, 7
SEG_COLORS = ["#7a7a7a", "#0072B2", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), MODE)
    turns = all_turns(cache, TurnConfig())
    anchors, t = extract_anchors_reanchored(
        turns[turns.environment == ENV].reset_index(drop=True), CFG
    )
    # Pick a typical trajectory of the route: most pins, then the median by trial id.
    t_route = t[t.route == ROUTE]
    n_pins = t_route[t_route.anchor_id != ""].groupby("trial_id").size()
    cands = sorted(n_pins[n_pins == n_pins.max()].index)
    tid = cands[len(cands) // 2]
    tr = cache["trials"][tid]
    st = tr["steps"].iloc[: tr["end_step_index"] + 2]
    pins = trajectory_pins(t[t.trial_id == tid], anchors)
    al = align_points(st.t.to_numpy(), st[["x", "y"]].to_numpy(), pins, CFG)
    seg = np.searchsorted([p[0] for p in pins], st.t.to_numpy(), side="right")

    # Per-segment factors, raw (unclamped) and used (clamped).
    p = [(-np.inf, 0j, 0j), *pins]
    rows, ends_prev = [], []
    for k in range(len(pins)):
        (_, r0, c0), (_, r1, c1) = p[k], p[k + 1]
        a_raw = (c1 - c0) / (r1 - r0)
        a = _segment_factor(r0, r1, c0, c1, CFG)
        ends_prev.append(c0 + a * (r1 - r0))  # where this segment puts the next pin
        rows.append(
            dict(
                segment=k + 1,
                scale_raw=abs(a_raw),
                rot_raw_deg=np.degrees(np.angle(a_raw)),
                scale_used=abs(a),
                rot_used_deg=np.degrees(np.angle(a)),
                jump_m=abs(ends_prev[-1] - c1),  # gap to the anchor centre at the segment end
            )
        )
    segs = pd.DataFrame(rows)
    segs.to_csv(OUT / "real_example_segments.csv", index=False, encoding="utf-8-sig")
    print(tid, [a for a in t[t.trial_id == tid].sort_values("t_mid").anchor_id])
    print(segs.round(3).to_string(index=False))

    ids = t[t.trial_id == tid].sort_values("t_mid")
    ids = ids[ids.anchor_id != ""].anchor_id.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(20, 7.5))
    for is_raw, ax, (xs, ys, title) in zip(
        (True, False),
        axes,
        [
            (st.x.to_numpy(), st.y.to_numpy(), "補正前（PDRそのまま）"),
            (al[:, 0], al[:, 1], "補正後（区間ごとに相似変換）"),
        ],
        strict=True,
    ):
        for k in range(len(pins) + 1):
            idx = np.flatnonzero(seg == k)
            if len(idx) == 0:
                continue
            if idx[0] > 0 and is_raw:  # raw path is continuous: link to the previous point
                j = slice(idx[0] - 1, idx[0] + 1)
                ax.plot(xs[j], ys[j], "-", lw=2.2, c=SEG_COLORS[k % len(SEG_COLORS)])
            if idx[0] > 0 and not is_raw:
                # Corrected path: previous point -> pin as mapped by the previous segment (x)
                # -> jump (red) -> anchor centre -> first point of this segment.
                e, c = ends_prev[k - 1], p[k][2]
                ax.plot(
                    [xs[idx[0] - 1], e.real],
                    [ys[idx[0] - 1], e.imag],
                    "-",
                    lw=2.2,
                    c=SEG_COLORS[(k - 1) % len(SEG_COLORS)],
                )
                ax.scatter(e.real, e.imag, marker="x", s=70, c="red", zorder=13)
                ax.plot([e.real, c.real], [e.imag, c.imag], "-", lw=2.5, c="red", zorder=12)
                ax.plot(
                    [c.real, xs[idx[0]]],
                    [c.imag, ys[idx[0]]],
                    "-",
                    lw=2.2,
                    c=SEG_COLORS[k % len(SEG_COLORS)],
                )
            ax.plot(
                xs[idx],
                ys[idx],
                "-o",
                ms=3,
                lw=2.2,
                c=SEG_COLORS[k % len(SEG_COLORS)],
                label=f"区間{k + 1}" + ("（最後のアンカー以降）" if k == len(pins) else ""),
            )
        for a in anchors.itertuples():
            ax.scatter(
                a.x,
                a.y,
                s=320,
                marker="*",
                c=DIR_COLORS[a.direction],
                edgecolors="black",
                zorder=10,
                alpha=1 if a.anchor_id in ids else 0.25,
            )
            ax.annotate(
                a.anchor_id,
                (a.x, a.y),
                xytext=(8, 6),
                textcoords="offset points",
                fontsize=10,
                fontweight="bold",
                alpha=1 if a.anchor_id in ids else 0.4,
            )
        draw_layout(ax)
        ax.set_xlim(-1, 8)
        ax.set_ylim(-1.5, 5)
        ax.set_title(title, fontsize=13)
    for _, raw, c in pins:
        axes[0].scatter(raw.real, raw.imag, s=90, facecolors="white", edgecolors="black", zorder=11)
        axes[0].annotate(
            "",
            xy=(c.real, c.imag),
            xytext=(raw.real, raw.imag),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.5),
            zorder=12,
        )
    axes[0].scatter(
        [], [], s=90, facecolors="white", edgecolors="black", label="このデータで検出した曲がり地点"
    )
    axes[0].plot([], [], c="black", label="合わせ先（アンカー中心）への矢印")
    for r in segs.itertuples():
        clamp = (abs(r.scale_raw - r.scale_used) > 1e-6) or (
            abs(r.rot_raw_deg - r.rot_used_deg) > 1e-6
        )
        axes[1].plot(
            [],
            [],
            c=SEG_COLORS[(r.segment - 1) % len(SEG_COLORS)],
            lw=0,
            label=f"区間{r.segment}: 拡大率 {r.scale_used:.2f}, 回転 {r.rot_used_deg:+.0f}°"
            + (f"（本来 {r.scale_raw:.2f}, {r.rot_raw_deg:+.0f}° → 上限で制限）" if clamp else "")
            + f"／終点の段差 {r.jump_m:.2f} m",
        )
    axes[1].plot(
        [],
        [],
        "-x",
        c="red",
        lw=2.5,
        label="赤線: 区間のつなぎ目の段差（× = 前の区間の変換で計算した曲がり地点）",
    )
    for ax in axes:
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=9, ncol=2, frameon=False
        )
    fig.suptitle(f"実データの例：環境{ENV}・ルート{ROUTE}（席7）の1本", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "real_example.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Step 6a (seat counting, exploration): which position carries the seat information?

For the two representative classes that contain several seats (L1 R1 L2: seats 2-4,
L1 R1 R2: seats 5-6), compare per environment
  (a) the endpoints of the corrected trajectories (input of the first seat-count idea),
  (b) the last anchored turn point, corrected only with the anchors before it.
Colour = true seat, x = seat centroid of the points (evaluation only).
Usage: uv run python scripts/06a_seat_evidence.py
Needs outputs/03_anchors/route8/{turns,aligned_trajectories}.csv, outputs/05_classify/seq3/.
Output (git-ignored): outputs/06_seats/evidence.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import SEAT_COLORS, SEATS, configure_style, draw_layout

ROOT = Path(__file__).resolve().parents[1]
SRC3 = ROOT / "outputs" / "03_anchors" / "route8"
OUT = ROOT / "outputs" / "06_seats"
CLASSES = {"L1 → R1 → L2": (2, 3, 4), "L1 → R1 → R2": (5, 6)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    tr = pd.read_csv(SRC3 / "aligned_trajectories.csv")
    end = tr.groupby("trial_id").tail(1).set_index("trial_id")[["ax", "ay"]]
    t = pd.read_csv(SRC3 / "turns.csv", keep_default_na=False)
    last = (
        t[t.anchor_id != ""].sort_values(["trial_id", "t_mid"]).groupby("trial_id").tail(1)
    ).set_index("trial_id")[["ax", "ay", "anchor_id"]]
    cls = pd.read_csv(
        ROOT / "outputs" / "05_classify" / "seq3" / "classification.csv", keep_default_na=False
    ).set_index("trial_id")
    fig, axes = plt.subplots(2, 4, figsize=(28, 13))
    for i, (c, seats) in enumerate(CLASSES.items()):
        for e, env in enumerate((1, 2)):
            mem = cls[(cls.environment == env) & (cls.proposed == c) & cls.seat.isin(seats)]
            for j, (pts, what) in enumerate(
                (
                    (end, "(a) 補正後の軌跡の終点"),
                    (last, "(b) 最後の曲がり地点(手前のアンカーだけで補正)"),
                )
            ):
                ax = axes[i, 2 * e + j]
                draw_layout(ax)
                p = pts.loc[mem.index]
                gaps = []
                cents = {}
                for s in seats:
                    q = p[mem.seat == s]
                    ax.scatter(
                        q.ax, q.ay, s=22, c=SEAT_COLORS[s], alpha=0.7, label=f"席{s}(n={len(q)})"
                    )
                    cents[s] = q[["ax", "ay"]].mean().to_numpy()
                    ax.scatter(
                        *cents[s], s=260, marker="X", c=SEAT_COLORS[s], edgecolors="k", zorder=9
                    )
                    ax.plot(
                        [cents[s][0], SEATS[s][0]],
                        [cents[s][1], SEATS[s][1]],
                        c=SEAT_COLORS[s],
                        ls=":",
                        lw=1.5,
                        zorder=8,
                    )
                for a, b in zip(seats, seats[1:], strict=False):
                    gaps.append(f"席{a}-{b}: {np.hypot(*(cents[a] - cents[b])):.2f} m")
                ax.set_xlim(2.0, 8.0)
                ax.set_ylim(-0.5, 5.5)
                real = "0.9" if 2 in seats else "0.7"
                ax.set_title(
                    f"環境{env}・{c}\n{what}\nX 同士の距離(実際の席の間隔 {real} m):"
                    + "、".join(gaps),
                    loc="left",
                    fontsize=11,
                )
                ax.legend(loc="lower left", fontsize=9)
    fig.suptitle(
        "席の違いはどこに残っているか:終点(a)ではなく、最後の曲がり地点(b)"
        "(色 = 正解の席、X = その点群の重心、点線 = 実際の席へ)",
        fontsize=15,
    )
    fig.tight_layout()
    fig.savefig(OUT / "evidence.png", dpi=65, bbox_inches="tight")


if __name__ == "__main__":
    main()

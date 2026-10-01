"""Step 2: PDR trajectories and endpoints for all recordings (draft §6.2).

Ground truth (seat positions) is used only for evaluation and plotting.
Usage: uv run python scripts/02_pdr.py
Outputs (git-ignored): outputs/02_pdr/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.io import build_inventory, load_recording
from seatcount.layout import SEAT_COLORS, SEATS, configure_style, draw_layout
from seatcount.pdr import PDRConfig, run_pdr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
OUT = ROOT / "outputs" / "02_pdr"


def plot_trajectories(
    trajs: pd.DataFrame, summary: pd.DataFrame, title: str, path: Path, target: int | None = None
) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    for r in summary.itertuples():
        t = trajs[trajs.trial_id == r.trial_id]
        t = t[t.step <= r.end_step_index + 1]  # draw up to the endpoint
        ax.plot(
            t.x,
            t.y,
            c=SEAT_COLORS[r.seat],
            lw=0.8,
            alpha=0.35,
            ls="--" if r.alternate_route else "-",
        )
        ax.scatter(r.end_x, r.end_y, c=SEAT_COLORS[r.seat], s=10, marker="x", zorder=3)
    for seat in sorted(summary.seat.unique()):
        ax.plot([], [], c=SEAT_COLORS[seat], lw=2, label=f"席{seat}")
    draw_layout(ax, target)
    ax.set_xlim(-1.5, 8.5)
    ax.set_ylim(-2.5, 5.5)
    ax.set_title(f"{title}（n={len(summary)}）")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = PDRConfig()
    inv = build_inventory(DATA)
    rows, trajs = [], []
    for r in inv.itertuples():
        res = run_pdr(load_recording(r.path), cfg)
        st = res.steps.assign(trial_id=r.trial_id, step=np.arange(len(res.steps)))
        trajs.append(st)
        sx, sy = SEATS[r.seat]
        ex, ey = res.endpoint
        rows.append(
            dict(
                trial_id=r.trial_id,
                subject=r.subject,
                environment=r.environment,
                route=r.route,
                seat=r.seat,
                alternate_route=r.alternate_route,
                n_steps=len(st) - 1,
                end_step_index=res.end_step_index,
                steps_after_end=len(st) - 2 - res.end_step_index,
                clear_stop=not np.isnan(res.stop_start_s),
                walk_start_s=res.walk_start_s,
                walk_end_s=res.walk_end_s,
                gyro_bias=res.gyro_bias,
                end_x=ex,
                end_y=ey,
                end_heading_deg=np.degrees(st.heading_rad.iloc[res.end_step_index + 1]),
                # evaluation only
                end_err_m=np.hypot(ex - sx, ey - sy),
                dist_ratio=np.hypot(ex, ey) / np.hypot(sx, sy),
            )
        )
    summary = pd.DataFrame(rows)
    trajs = pd.concat(trajs, ignore_index=True)
    summary.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    trajs.to_csv(OUT / "trajectories.csv", index=False)

    print(
        f"recordings: {len(summary)}  no clear stop: {(~summary.clear_stop).sum()}  "
        f"steps after endpoint: {(summary.steps_after_end > 0).sum()}"
    )
    print(
        "endpoint error [m] by seat (median):",
        summary.groupby("seat").end_err_m.median().round(2).to_dict(),
    )
    print(
        "distance ratio (median) by subject:",
        summary.groupby("subject").dist_ratio.median().round(2).to_dict(),
    )

    configure_style()
    for env in (1, 2):
        s = summary[summary.environment == env]
        plot_trajectories(
            trajs, s, f"環境{env}・全軌跡（正解席で色分け）", OUT / f"env{env}_all.png"
        )
        for seat in SEATS:
            plot_trajectories(
                trajs,
                s[s.seat == seat],
                f"環境{env}・席{seat}",
                OUT / "by_seat" / f"env{env}_seat{seat}.png",
                target=seat,
            )


if __name__ == "__main__":
    main()

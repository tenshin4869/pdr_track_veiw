"""Step 2: PDR trajectories and endpoints for all recordings (draft §6.2).

Runs two heading modes: "gyro" (gyro only) and "fused" (gyro + magnetometer).
Ground truth (seat positions) is used only for evaluation and plotting.
Usage: uv run python scripts/02_pdr.py
Outputs (git-ignored): outputs/02_pdr/{gyro,fused}/, outputs/02_pdr/compare_env*.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.io import build_inventory, load_recording
from seatcount.layout import SEAT_COLORS, SEATS, configure_style, draw_layout
from seatcount.pdr import PDRConfig, has_valid_start, run_pdr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
OUT = ROOT / "outputs" / "02_pdr"
MODES = {"gyro": "ジャイロのみ", "fused": "ジャイロ＋地磁気"}


def draw_trajectories(
    ax, trajs: pd.DataFrame, summary: pd.DataFrame, title: str, target: int | None = None
) -> None:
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


def save_single(trajs, summary, title, path: Path, target=None) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    draw_trajectories(ax, trajs, summary, title, target)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_seat_grid(trajs, summary, title, path: Path) -> None:
    """3x3 panels: seats 1-7, seat 8 via route 8, seat 8 via route 9 (alternate)."""
    panels = [(f"席{s}", summary.route == s, s) for s in range(1, 8)]
    panels += [(f"席8（ルート{r}）", summary.route == r, 8) for r in (8, 9)]
    fig, axes = plt.subplots(3, 3, figsize=(21, 15))
    for ax, (name, mask, seat) in zip(axes.flat, panels, strict=True):
        draw_trajectories(ax, trajs, summary[mask], name, target=seat)
    fig.suptitle(f"{title}・席別軌跡", fontsize=16, y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def run_all(inv: pd.DataFrame, recs: dict, cfg: PDRConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, trajs = [], []
    for r in inv.itertuples():
        res = run_pdr(recs[r.trial_id], cfg)
        st = res.steps.assign(trial_id=r.trial_id, step=np.arange(len(res.steps)))
        trajs.append(st)
        sx, sy = SEATS[r.seat]
        ex, ey = res.endpoint
        walk = res.signals[(res.signals.t >= res.walk_start_s) & (res.signals.t <= res.walk_end_s)]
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
                mag_ok_ratio=walk.mag_ok.mean(),
                pre_walk_rotation_deg=np.degrees(res.pre_walk_rotation_rad),
                valid_start=has_valid_start(res, cfg),
                # evaluation only
                end_err_m=np.hypot(ex - sx, ey - sy),
                dist_ratio=np.hypot(ex, ey) / np.hypot(sx, sy),
            )
        )
    return pd.DataFrame(rows), pd.concat(trajs, ignore_index=True)


def spread(summary: pd.DataFrame) -> pd.Series:
    """Median distance of endpoints to their (subject-free) seat centroid, per seat.

    Independent of the global step-length scale bias, so it isolates heading consistency.
    """

    def f(g):
        c = g[["end_x", "end_y"]].median()
        return np.hypot(g.end_x - c.end_x, g.end_y - c.end_y).median()

    return summary.groupby(["environment", "seat"])[["end_x", "end_y"]].apply(f)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    inv = build_inventory(DATA)
    recs = {r.trial_id: load_recording(r.path) for r in inv.itertuples()}
    results = {}
    for mode, label in MODES.items():
        summary, trajs = run_all(inv, recs, PDRConfig(heading_mode=mode))
        results[mode] = (summary, trajs)
        out = OUT / mode
        out.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
        trajs.to_csv(out / "trajectories.csv", index=False)
        print(f"{mode}: excluded (turned in place before walking): {(~summary.valid_start).sum()}")
        for env in (1, 2):
            s_all = summary[summary.environment == env]
            save_single(
                trajs,
                s_all[~s_all.valid_start],
                f"環境{env}・{label}・除外した軌跡（歩き出す前にその場で30°超回転）",
                out / f"env{env}_excluded.png",
            )
            s = s_all[s_all.valid_start]
            save_single(trajs, s, f"環境{env}・{label}・全軌跡", out / f"env{env}_all.png")
            for seat in SEATS:
                save_single(
                    trajs,
                    s[s.seat == seat],
                    f"環境{env}・{label}・席{seat}",
                    out / "by_seat" / f"env{env}_seat{seat}.png",
                    target=seat,
                )
            for route in (8, 9):  # seat 8 split by route (9 = alternate route)
                save_single(
                    trajs,
                    s[s.route == route],
                    f"環境{env}・{label}・席8（ルート{route}）",
                    out / "by_seat" / f"env{env}_seat8_route{route}.png",
                    target=8,
                )
            save_seat_grid(trajs, s, f"環境{env}・{label}", out / f"env{env}_by_seat_grid.png")

    # Side-by-side comparison per environment.
    for env in (1, 2):
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        for ax, (mode, label) in zip(axes, MODES.items(), strict=True):
            summary, trajs = results[mode]
            s = summary[(summary.environment == env) & summary.valid_start]
            draw_trajectories(ax, trajs, s, f"環境{env}・{label}")
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.savefig(OUT / f"compare_env{env}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)

    rows = []
    results = {m: (s[s.valid_start], t) for m, (s, t) in results.items()}
    for mode, (s, _) in results.items():
        rows.append(
            dict(
                mode=mode,
                end_err_median=s.end_err_m.median(),
                end_err_p90=s.end_err_m.quantile(0.9),
                dist_ratio_median=s.dist_ratio.median(),
                endpoint_spread_median=spread(s).median(),
                mag_ok_ratio=s.mag_ok_ratio.mean() if mode == "fused" else np.nan,
            )
        )
    comp = pd.DataFrame(rows).set_index("mode").round(3)
    comp.to_csv(OUT / "compare_metrics.csv", encoding="utf-8-sig")
    print(comp.to_string())
    per_seat = pd.concat({m: spread(s) for m, (s, _) in results.items()}, axis=1).round(2)
    per_seat.to_csv(OUT / "compare_spread_by_seat.csv", encoding="utf-8-sig")
    print("endpoint spread [m] by env/seat:\n" + per_seat.unstack(0).to_string())


if __name__ == "__main__":
    main()

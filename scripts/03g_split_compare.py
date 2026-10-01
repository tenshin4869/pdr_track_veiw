"""Step 3g: effect of splitting merged anchors, compared with no correction / no split.

States compared (route mode "route8", invalid starts excluded):
  raw = PDR as is (補正なし), off = re-anchoring without split, on = re-anchoring with split.
Seat/route labels are used only for evaluation and plotting.
Usage: uv run python scripts/03g_split_compare.py [--eps 0.5] [--min-samples 15] [--split-dist 0.6]
Outputs (git-ignored): outputs/03_anchors/route8/split_compare/eps<eps>_ms<min_samples>/
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.anchors import AnchorConfig, TurnConfig, extract_anchors_reanchored
from seatcount.experiment import (
    aligned_trajectories,
    all_turns,
    cache_for_mode,
    evaluate,
    pdr_cache,
)
from seatcount.layout import SEAT_COLORS, SEATS, configure_style
from seatcount.plots import draw_trajs, draw_turns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
MODE = "route8"
SPLIT_DIST = 0.6
EPS, MIN_SAMPLES = 0.5, 15  # broad DBSCAN grouping, so that merged corners can be split
OUT_BASE = ROOT / "outputs" / "03_anchors" / MODE / "split_compare"
OUT = OUT_BASE / f"eps{EPS}_ms{MIN_SAMPLES}"
LABELS = {"raw": "補正なし", "off": "補正あり・分割なし", "on": "補正あり・分割あり"}


def split_born(anchors: pd.DataFrame, log: list[dict], tol: float = 0.35) -> set[str]:
    """Anchor ids whose centre matches a part of an accepted split."""
    centres = [c for e in log if e["split"] for c in e["parts_centre"]]
    return {
        a.anchor_id
        for a in anchors.itertuples()
        if any(np.hypot(a.x - cx, a.y - cy) < tol for cx, cy in centres)
    }


def seat_rows(results, inv, env, seats, path) -> None:
    fig, axes = plt.subplots(len(seats), 3, figsize=(20, 5.6 * len(seats)))
    for i, seat in enumerate(seats):
        ids = inv.trial_id[inv.seat == seat]
        for j, state in enumerate(LABELS):
            trajs, anchors = results[state]
            xcol, ycol = ("x", "y") if state == "raw" else ("ax", "ay")
            draw_trajs(
                axes[i, j],
                trajs[trajs.trial_id.isin(ids)],
                inv,
                xcol,
                ycol,
                f"席{seat}・{LABELS[state]}",
                anchors,
                target=seat,
            )
    fig.suptitle(
        f"環境{env}・席ごとの軌跡（{MODE}, eps={EPS}, min_samples={MIN_SAMPLES}）",
        fontsize=16,
        y=0.997,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=60, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    global EPS, MIN_SAMPLES, OUT, SPLIT_DIST
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=EPS)
    ap.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    ap.add_argument("--split-dist", type=float, default=SPLIT_DIST)
    args = ap.parse_args()
    EPS, MIN_SAMPLES, SPLIT_DIST = args.eps, args.min_samples, args.split_dist
    tag = "" if SPLIT_DIST == 0.6 else f"_dist{SPLIT_DIST}"
    OUT = OUT_BASE / f"eps{EPS}_ms{MIN_SAMPLES}{tag}"
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), MODE)
    turns_all = all_turns(cache, TurnConfig())
    rows, logs = [], []
    for env in (1, 2):
        inv = cache["inventory"][cache["inventory"].environment == env]
        t0 = turns_all[turns_all.environment == env].reset_index(drop=True)
        runs = {}
        for state, split in (("off", False), ("on", True)):
            cfg = AnchorConfig(
                eps_m=EPS, min_samples=MIN_SAMPLES, split=split, split_min_dist_m=SPLIT_DIST
            )
            anchors, t = extract_anchors_reanchored(t0, cfg)
            trajs = aligned_trajectories(cache, t, anchors, cfg, inv.trial_id)
            runs[state] = (anchors, t, trajs)
            m = evaluate(t, anchors, trajs, inv)
            rows.append(
                dict(environment=env, state=LABELS[state], n_iter=int(t.n_iter.iloc[0]), **m)
            )
        a_off, t_off, tr_off = runs["off"]
        a_on, t_on, tr_on = runs["on"]
        log = a_on.attrs["split_log"]
        logs += [dict(environment=env, **e) for e in log]
        born = split_born(a_on, log)
        m_raw = evaluate(t_off, a_off, tr_off.assign(ax=tr_off.x, ay=tr_off.y), inv)
        rows.append(
            dict(
                environment=env,
                state=LABELS["raw"],
                n_iter=0,
                **{k: v for k, v in m_raw.items() if k.endswith("raw")},
            )
        )

        # 1) anchors: split off vs on
        fig, axes = plt.subplots(1, 2, figsize=(20, 7.5))
        draw_turns(
            axes[0], t_off, a_off, "ax", "ay", f"環境{env}・分割なし（アンカー{len(a_off)}個）"
        )
        draw_turns(
            axes[1],
            t_on,
            a_on,
            "ax",
            "ay",
            f"環境{env}・分割あり（アンカー{len(a_on)}個、うち分割で生成 {len(born)}個）",
        )
        for a in a_on[a_on.anchor_id.isin(born)].itertuples():
            axes[1].scatter(a.x, a.y, s=900, facecolors="none", edgecolors="red", lw=2.5, zorder=12)
        axes[1].scatter(
            [],
            [],
            s=200,
            facecolors="none",
            edgecolors="red",
            lw=2.5,
            label="分割で生まれたアンカー",
        )
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_anchors_split_off_on.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

        # 2) all trajectories: raw / off / on
        results = {"raw": (tr_off, None), "off": (tr_off, a_off), "on": (tr_on, a_on)}
        fig, axes = plt.subplots(1, 3, figsize=(28, 7.5))
        for ax, state in zip(axes, LABELS, strict=True):
            trajs, anchors = results[state]
            xcol, ycol = ("x", "y") if state == "raw" else ("ax", "ay")
            draw_trajs(ax, trajs, inv, xcol, ycol, f"環境{env}・{LABELS[state]}", anchors)
        for s in SEATS:
            axes[2].plot([], [], c=SEAT_COLORS[s], lw=2, label=f"席{s}")
        axes[2].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / f"env{env}_trajectories_raw_off_on.png", dpi=90, bbox_inches="tight")
        plt.close(fig)

        # 3) per seat: rows = seats, columns = raw / off / on
        seat_rows(results, inv, env, [1, 2, 3, 4], OUT / f"env{env}_by_seat_1-4.png")
        seat_rows(results, inv, env, [5, 6, 7, 8], OUT / f"env{env}_by_seat_5-8.png")

        print(f"== env{env}")
        for state, (a, t, _) in runs.items():
            desc = []
            for r in a.itertuples():
                rc = t[t.anchor_id == r.anchor_id].route.value_counts()
                mark = "*" if state == "on" and r.anchor_id in born else ""
                desc.append(
                    f"{r.anchor_id}{mark}({r.x:.1f},{r.y:.1f})n{r.n_trajectories}"
                    f"[{','.join(str(k) for k, v in rc.sort_index().items() if v >= 5)}]"
                )
            print(f"  {LABELS[state]}: " + " ".join(desc))
        for e in log:
            print(
                f"  split test {e['direction']} centre={e['centre']} n={e['n']} "
                f"ΔBIC={e['delta_bic']:.1f} dist={e['dist_m']:.2f} parts={e['parts_n_traj']} "
                f"-> {'SPLIT' if e['split'] else 'keep'}"
            )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(logs).to_csv(OUT / "split_log.csv", index=False, encoding="utf-8-sig")
    cols = [
        "environment",
        "state",
        "n_anchors",
        "coverage",
        "route_consistency",
        "n_route_types",
        "end_spread_raw",
        "end_spread_aligned",
        "seat_acc_raw",
        "seat_acc_aligned",
        "n_iter",
    ]
    print(metrics[[c for c in cols if c in metrics]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

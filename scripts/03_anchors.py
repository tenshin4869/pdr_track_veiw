"""Step 3: anchor extraction with re-anchoring (draft §6.3 + docs/notes/reanchoring.md).

Seat/route labels are used only for evaluation and plotting.
Usage: uv run python scripts/03_anchors.py
Outputs (git-ignored): outputs/03_anchors/
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from seatcount.anchors import AnchorConfig, TurnConfig, _cluster, extract_anchors_reanchored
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
MODE = "route8"  # routes 8 and 9 are never analysed together
OUT = ROOT / "outputs" / "03_anchors" / MODE


def save(fig, name) -> None:
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cfg = AnchorConfig()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), MODE)
    turns_all = all_turns(cache, TurnConfig())
    rows, out_turns, out_anchors, out_trajs = [], [], [], []
    for env in (1, 2):
        inv = cache["inventory"][cache["inventory"].environment == env]
        t0 = turns_all[turns_all.environment == env].reset_index(drop=True)
        # Before: draft §6.3 as written (one DBSCAN pass on raw positions)
        a_raw, lab = _cluster(t0, t0[["x", "y"]].to_numpy(), replace(cfg, split=False))
        t_raw = t0.assign(anchor_id=lab)
        # After: re-anchoring
        anchors, turns = extract_anchors_reanchored(t0, cfg)
        trajs = aligned_trajectories(cache, turns, anchors, cfg, inv.trial_id)
        m_raw = evaluate(t_raw, a_raw, trajs.assign(ax=trajs.x, ay=trajs.y), inv)
        m = evaluate(turns, anchors, trajs, inv)
        rows += [
            dict(environment=env, method="一回クラスタリング（草稿どおり）", **m_raw),
            dict(environment=env, method="再アンカー", **m),
        ]
        out_turns.append(turns)
        out_anchors.append(anchors.assign(environment=env))
        out_trajs.append(trajs.assign(environment=env))

        # 1) turn points & anchors: before vs after
        fig, axes = plt.subplots(1, 2, figsize=(20, 7))
        draw_turns(axes[0], t_raw, a_raw, "x", "y", f"環境{env}・補正前（一回クラスタリング）")
        n_iter = int(turns.n_iter.iloc[0])
        state = "上限で打ち切り、収束せず" if n_iter >= cfg.max_iter else "で収束"
        draw_turns(
            axes[1],
            turns,
            anchors,
            "ax",
            "ay",
            f"環境{env}・再アンカー後（{n_iter}回反復{state}）",
        )
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        save(fig, f"env{env}_anchors_before_after.png")

        # 2) trajectories: before vs after
        fig, axes = plt.subplots(1, 2, figsize=(20, 7))
        draw_trajs(axes[0], trajs, inv, "x", "y", f"環境{env}・補正前の軌跡")
        draw_trajs(axes[1], trajs, inv, "ax", "ay", f"環境{env}・再アンカーで補正した軌跡", anchors)
        for s in SEATS:
            axes[1].plot([], [], c=SEAT_COLORS[s], lw=2, label=f"席{s}")
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        save(fig, f"env{env}_trajectories_before_after.png")

        # 3) per seat (seat 8 split by route), after alignment
        fig, axes = plt.subplots(3, 3, figsize=(21, 15))
        panels = [(f"席{s}", s, s) for s in range(1, 8)] + [
            (f"席8（ルート{r}）", r, 8) for r in (8, 9)
        ]
        for ax, (name, route, seat) in zip(axes.flat, panels, strict=True):
            ids = inv.trial_id[inv.route == route]
            draw_trajs(
                ax, trajs[trajs.trial_id.isin(ids)], inv, "ax", "ay", name, anchors, target=seat
            )
        fig.suptitle(f"環境{env}・再アンカーで補正した軌跡（席別）", fontsize=16, y=0.995)
        fig.tight_layout()
        save(fig, f"env{env}_aligned_by_seat_grid.png")

    pd.concat(out_turns).to_csv(OUT / "turns.csv", index=False, encoding="utf-8-sig")
    pd.concat(out_anchors).to_csv(OUT / "anchors.csv", index=False, encoding="utf-8-sig")
    pd.concat(out_trajs).to_csv(OUT / "aligned_trajectories.csv", index=False)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    print(pd.concat(out_anchors).round(2).to_string(index=False))
    print(metrics.drop(columns="modal_sequences").round(3).to_string(index=False))
    for r in metrics.itertuples():
        print(f"env{r.environment} {r.method}: {r.modal_sequences}")


if __name__ == "__main__":
    main()

"""Step 3b: parameter experiments for anchor extraction / re-anchoring.

Usage: uv run python scripts/03b_anchor_sweep.py
Outputs (git-ignored): outputs/03_anchors/sweep/
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.anchors import AnchorConfig, TurnConfig, _cluster, extract_anchors_reanchored
from seatcount.experiment import (
    aligned_trajectories,
    all_turns,
    cache_for_mode,
    evaluate,
    pdr_cache,
)
from seatcount.layout import configure_style

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
MODE = "route8"  # routes 8 and 9 are never analysed together
OUT = ROOT / "outputs" / "03_anchors" / MODE / "sweep"
# Wide clamps = the first prototype of plan A; "similarity_tight" uses the AnchorConfig defaults.
# This sweep studies the correction without splitting (split was added later).
BASE = AnchorConfig(eps_m=0.35, scale_range=(0.7, 1.4), max_rot_deg=45.0, split=False)
CHOSEN = AnchorConfig(split=False)  # final eps/min_samples, without splitting
TIGHT = {"scale_range": AnchorConfig().scale_range, "max_rot_deg": AnchorConfig().max_rot_deg}
METRICS = {
    "end_spread_aligned": "同一席の終点のばらつき [m]（小さいほど良い）",
    "route_consistency": "ルート内のアンカー系列一致率（大きいほど良い）",
    "seat_acc_aligned": "終点から席を当てる正解率（大きいほど良い）",
    "n_anchors": "アンカー数",
    "coverage": "アンカーに属する曲がりの割合",
}


def run(cache, turns_all, cfg: AnchorConfig, mode: str) -> dict:
    """Run one setting on both environments; return env-averaged metrics."""
    res = []
    for env in (1, 2):
        t = turns_all[turns_all.environment == env].reset_index(drop=True)
        inv = cache["inventory"][cache["inventory"].environment == env]
        if mode == "similarity_tight":
            cfg, mode = replace(cfg, **TIGHT), "similarity"
        if mode == "none":  # draft §6.3 as written: one DBSCAN pass on raw positions
            anchors, labels = _cluster(t, t[["x", "y"]].to_numpy(), cfg)
            t = t.assign(anchor_id=labels)
            trajs = aligned_trajectories(cache, t.assign(anchor_id=""), anchors, cfg, inv.trial_id)
        else:
            anchors, t = extract_anchors_reanchored(t, replace(cfg, transform=mode))
            trajs = aligned_trajectories(
                cache, t, anchors, replace(cfg, transform=mode), inv.trial_id
            )
        m = evaluate(t, anchors, trajs, inv)
        m["n_iter"] = int(t.n_iter.iloc[0]) if "n_iter" in t else 1
        res.append(m)
    num = {k: float(np.mean([r[k] for r in res])) for k in res[0] if k != "modal_sequences"}
    num["modal_env1"], num["modal_env2"] = res[0]["modal_sequences"], res[1]["modal_sequences"]
    return num


def heatmaps(df: pd.DataFrame) -> None:
    modes = ["none", "translation", "similarity", "similarity_tight"]
    titles = {
        "none": "位置合わせなし（草稿どおり）",
        "translation": "平行移動のみ（案B）",
        "similarity": "案A（回転±45°・拡大0.7〜1.4）",
        "similarity_tight": "案A（回転±20°・拡大0.9〜1.1）",
    }
    fig, axes = plt.subplots(
        len(METRICS), 4, figsize=(22, 4.6 * len(METRICS)), layout="constrained"
    )
    for i, (metric, label) in enumerate(METRICS.items()):
        sub = df[df.metric_group == "grid"]
        vmin, vmax = sub[metric].min(), sub[metric].max()
        for j, mode in enumerate(modes):
            ax = axes[i, j]
            p = sub[sub["mode"] == mode].pivot(index="min_samples", columns="eps_m", values=metric)
            im = ax.imshow(
                p.values,
                cmap="viridis_r" if "spread" in metric else "viridis",
                vmin=vmin,
                vmax=vmax,
                aspect="auto",
                origin="lower",
            )
            ax.set_xticks(range(len(p.columns)), [f"{c:g}" for c in p.columns])
            ax.set_yticks(range(len(p.index)), p.index)
            for (r, c), v in np.ndenumerate(p.values):
                ax.text(
                    c,
                    r,
                    f"{v:.2f}" if v < 10 else f"{v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                )
            ax.set_xlabel("eps [m]")
            ax.set_ylabel("min_samples")
            ax.set_title(f"{titles[mode]}\n{label}", fontsize=10)
        fig.colorbar(im, ax=axes[i, :].tolist(), shrink=0.8)
    fig.savefig(OUT / "grid_heatmaps.png", dpi=90, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), MODE)
    turns = all_turns(cache, TurnConfig())
    rows = []
    # 1) clustering grid x alignment mode
    for mode in ("none", "translation", "similarity", "similarity_tight"):
        for eps in (0.25, 0.3, 0.35, 0.4, 0.5):
            for ms in (5, 10, 15, 20):
                cfg = replace(BASE, eps_m=eps, min_samples=ms)
                rows.append(
                    dict(
                        metric_group="grid",
                        mode=mode,
                        eps_m=eps,
                        min_samples=ms,
                        min_trajectories=cfg.min_trajectories,
                        **run(cache, turns, cfg, mode),
                    )
                )
                print(f"grid {mode} eps={eps} ms={ms} done", flush=True)
    # 2) minimum trajectories per anchor (around the chosen setting)
    for mt in (10, 20, 30, 40):
        rows.append(
            dict(
                metric_group="min_trajectories",
                mode="similarity",
                eps_m=CHOSEN.eps_m,
                min_samples=CHOSEN.min_samples,
                min_trajectories=mt,
                **run(cache, turns, replace(CHOSEN, min_trajectories=mt), "similarity"),
            )
        )
    # 3) similarity clamps: how much rotation / scale a segment may correct
    for rot in (10.0, 20.0, 45.0):
        for sr in ((0.9, 1.1), (0.8, 1.25), (0.7, 1.4)):
            cfg = replace(CHOSEN, max_rot_deg=rot, scale_range=sr)
            rows.append(
                dict(
                    metric_group="clamp",
                    mode="similarity",
                    eps_m=CHOSEN.eps_m,
                    min_samples=CHOSEN.min_samples,
                    min_trajectories=CHOSEN.min_trajectories,
                    max_rot_deg=rot,
                    scale_range=f"{sr[0]}-{sr[1]}",
                    **run(cache, turns, cfg, "similarity"),
                )
            )
    print("clamps done", flush=True)
    # 4) turn detection parameters, one at a time
    for field, values in (
        ("smooth_hz", (0.5, 0.7, 1.0)),
        ("rate_thr_deg_s", (10.0, 20.0, 30.0)),
        ("min_turn_deg", (20.0, 30.0, 45.0)),
    ):
        for v in values:
            t = all_turns(cache, replace(TurnConfig(), **{field: v}))
            rows.append(
                dict(
                    metric_group=f"turn:{field}",
                    mode="similarity",
                    eps_m=CHOSEN.eps_m,
                    min_samples=CHOSEN.min_samples,
                    min_trajectories=CHOSEN.min_trajectories,
                    turn_param=field,
                    turn_value=v,
                    n_turns=len(t) / 2,
                    **run(cache, t, CHOSEN, "similarity"),
                )
            )
        print(f"turn param {field} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sweep_results.csv", index=False, encoding="utf-8-sig")
    heatmaps(df)
    cols = [
        "mode",
        "eps_m",
        "min_samples",
        "min_trajectories",
        "n_anchors",
        "coverage",
        "route_consistency",
        "n_route_types",
        "end_spread_aligned",
        "end_err_aligned",
        "seat_acc_raw",
        "seat_acc_aligned",
    ]
    print(df[df.metric_group == "grid"][cols].round(3).to_string(index=False))
    print(
        df[df.metric_group != "grid"][["metric_group", "turn_value", "min_trajectories"] + cols[4:]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

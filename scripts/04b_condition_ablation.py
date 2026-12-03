"""Step 4b: which passage condition makes Step 4 worse than Step 3? (ablation, route8)

Four combinations through the same passage judgment (sequential correction, pins on detected
turns):
  position  circle  = path within r of the anchor centre (draft, Step 4)
            cluster = path within 0.5 m of a member turn point of the anchor (Step-3 footprint)
  angle     mean     = mean heading before / after the region (draft, Step 4)
            detected = a turn of the anchor's direction detected during the pass (Step 3)
Plus, for the current Step 4 (circle + mean), why each missed anchor was missed.
"True" sequence = the route's most frequent Step-3 sequence (evaluation only).
Usage: uv run python scripts/04b_condition_ablation.py
Outputs (git-ignored): outputs/04_passage/ablation.png, ablation.csv, miss_reasons.csv
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.layout import configure_style
from seatcount.passage import PassageConfig, _passes, judge_passages

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
SRC = ROOT / "outputs" / "03_anchors" / "route8"
OUT = ROOT / "outputs" / "04_passage"
SETTINGS = {
    ("circle", "mean"): "位置:円 r(Step 4)\n角度:前後の平均(Step 4)",
    ("circle", "detected"): "位置:円 r(Step 4)\n角度:検出した曲がり(Step 3)",
    ("cluster", "mean"): "位置:まとまり(Step 3)\n角度:前後の平均(Step 4)",
    ("cluster", "detected"): "位置:まとまり(Step 3)\n角度:検出した曲がり(Step 3)",
}


def errors(seq: tuple, truth: tuple) -> dict:
    return dict(
        exact=seq == truth,
        missing=any(a not in seq for a in truth),
        extra=any(a not in truth for a in seq) or len(seq) > len(set(seq)),
    )


def miss_reason(path: pd.DataFrame, anchor, cfg: PassageConfig) -> str:
    """Why a truth anchor was not passed, on the final corrected path."""
    p, s = path[["ax", "ay"]].to_numpy(), path.s.to_numpy()
    es = _passes(p, s, np.array([anchor.x, anchor.y]), 0, anchor.direction, cfg)
    if not es:
        return "位置:円 r の中を通らない"
    e = max(es, key=lambda x: x["score"])
    pos_ok, ang_ok = e["score_pos"] >= 0.5, e["score_angle"] >= 0.5
    if pos_ok and not ang_ok:
        return "角度:前後の向きの差が足りない"
    if ang_ok and not pos_ok:
        return "位置:中心から遠い(円の縁)"
    if not pos_ok and not ang_ok:
        return "位置と角度の両方"
    return "その他(順番・重複)"


def main() -> None:
    configure_style()
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    anchors = pd.read_csv(SRC / "anchors.csv")
    turns = pd.read_csv(SRC / "turns.csv", keep_default_na=False)
    by_tid = dict(tuple(turns.groupby("trial_id")))
    members = {
        e: {a: g[["ax", "ay"]].to_numpy() for a, g in t.groupby("anchor_id") if a}
        for e, t in turns.groupby("environment")
    }
    inv = cache["inventory"].copy()
    s3 = (
        turns[turns.anchor_id != ""]
        .sort_values(["trial_id", "t_mid"])
        .groupby("trial_id")
        .anchor_id.apply(tuple)
    )
    inv["seq3"] = [s3.get(t, ()) for t in inv.trial_id]
    truth = inv.groupby(["environment", "route"]).seq3.agg(lambda s: s.value_counts().index[0])
    inv["truth"] = [truth[(e, r)] for e, r in zip(inv.environment, inv.route, strict=True)]

    rows, reasons = [], []
    for env, g in inv.groupby("environment"):
        e = pd.DataFrame([errors(s, t) for s, t in zip(g.seq3, g.truth, strict=True)]).mean()
        rows.append(dict(environment=env, setting="Step 3 の系列", **e.to_dict()))
    for (region, angle), label in SETTINGS.items():
        cfg = replace(PassageConfig(), region=region, angle=angle)
        seqs = []
        for r in inv.itertuples():
            tr = cache["trials"][r.trial_id]
            a = anchors[anchors.environment == r.environment]
            p, path = judge_passages(
                tr["steps"].iloc[: tr["end_step_index"] + 2],
                a,
                cfg,
                turns=by_tid.get(r.trial_id, turns.iloc[:0]),
                members=members[r.environment],
            )
            seq = tuple(p.anchor_id)
            seqs.append(seq)
            if (region, angle) == ("circle", "mean"):
                for aid in r.truth:
                    if aid not in seq:
                        anc = a[a.anchor_id == aid].iloc[0]
                        reasons.append(
                            dict(
                                environment=r.environment,
                                anchor=aid,
                                reason=miss_reason(path, anc, cfg),
                            )
                        )
        inv["seq"] = seqs
        for env, g in inv.groupby("environment"):
            e = pd.DataFrame([errors(s, t) for s, t in zip(g.seq, g.truth, strict=True)]).mean()
            rows.append(dict(environment=env, setting=label.replace("\n", " / "), **e.to_dict()))
    res, why = pd.DataFrame(rows), pd.DataFrame(reasons)
    res.to_csv(OUT / "ablation.csv", index=False, encoding="utf-8-sig")
    why.to_csv(OUT / "miss_reasons.csv", index=False, encoding="utf-8-sig")
    print(res.round(3).to_string(index=False))
    tab = why.groupby(["environment", "reason"]).size().unstack(fill_value=0)
    print(tab.to_string())
    print(why.groupby(["anchor", "reason"]).size().unstack(fill_value=0).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(25, 7), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    labels = ["Step 3 の系列", *[v for v in SETTINGS.values()]]
    cols = ["#888888", "#D55E00", "#E69F00", "#56B4E9", "#0072B2"]
    for ax, metric, title in (
        (axes[0], "exact", "正解の系列と完全に一致した割合(高いほど良い)"),
        (axes[1], "missing", "アンカーが欠落した割合(低いほど良い)"),
    ):
        w = 0.15
        for i, (lab, c) in enumerate(zip(labels, cols, strict=True)):
            v = [
                res[(res.environment == e) & (res.setting == lab.replace("\n", " / "))][
                    metric
                ].iloc[0]
                for e in (1, 2)
            ]
            b = ax.bar(np.arange(2) + (i - 2) * w, v, w, color=c, label=lab)
            ax.bar_label(b, fmt="%.2f", fontsize=9)
        ax.set_xticks([0, 1], ["環境1", "環境2"])
        ax.set_ylim(0, 1.05)
        ax.set_title(title, loc="left")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=3, fontsize=10, frameon=False)
    ax = axes[2]
    t = why.groupby(["anchor", "reason"]).size().unstack(fill_value=0)
    order = [
        "位置:円 r の中を通らない",
        "位置:中心から遠い(円の縁)",
        "位置と角度の両方",
        "角度:前後の向きの差が足りない",
        "その他(順番・重複)",
    ]
    t = t.reindex(columns=[c for c in order if c in t.columns])
    t.plot.barh(
        stacked=True,
        ax=ax,
        color=["#882255", "#CC79A7", "#999999", "#0072B2", "#dddddd"][: len(t.columns)],
    )
    ax.set_xlabel("欠落した回数(環境1・2の合計)")
    ax.set_ylabel("アンカー")
    ax.set_title("今の Step 4(円 r+前後の平均)で欠落した理由", loc="left")
    ax.legend(fontsize=10, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "ablation.png", dpi=80, bbox_inches="tight")


if __name__ == "__main__":
    main()

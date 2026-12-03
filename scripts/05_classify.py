"""Steps 5-6: representative sequences (draft §6.5) and classification by weighted edit
distance (§6.6), evaluated as in §6.8, route8 mode.

Input: the anchor sequences of Step 4 (``--seq``: seq3 = Step 3, seq4h = Step-4 hybrid).
Evaluation only (labels): the seat group of a trajectory is its route's most frequent Step-3
sequence (routes sharing it form one seat group). Adoption rate (classified share) by the
length of that sequence, purity (share of a class's members from its majority seat group),
proposed classification vs exact match (baseline).
Usage: uv run python scripts/05_classify.py [--seq seq3|seq4h]
Needs outputs/04_passage/sequences.csv, outputs/03_anchors/route8/{anchors,aligned_trajectories}.csv
Outputs (git-ignored): outputs/05_classify/<seq>/
  representatives.csv, classification.csv (each trajectory with its true labels), metrics.csv,
  env{e}_classes.png (trajectories of each class coloured by the true seat), env{e}_baseline.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.layout import SEAT_COLORS, SEATS, configure_style
from seatcount.plots import draw_trajs
from seatcount.sequences import (
    ClassifyConfig,
    RepresentativeConfig,
    classify,
    extract_representatives,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
SRC3 = ROOT / "outputs" / "03_anchors" / "route8"
SRC4 = ROOT / "outputs" / "04_passage"


def tup(s: str) -> tuple:
    return tuple(s.split()) if isinstance(s, str) and s else ()


def name(seq) -> str:
    return " → ".join(seq) if seq else "(空)"


def purity(members: pd.DataFrame) -> float:
    return float(members.truth.value_counts(normalize=True).iloc[0]) if len(members) else np.nan


def seat_counts(members: pd.DataFrame) -> str:
    c = members.seat.value_counts().sort_index()
    return "  ".join(f"席{s}:{n}" for s, n in c.items())


def class_figure(env, df, key, reps, trajs, inv, anchors, title, path):
    groups = [(r, df[df[key] == r]) for r in reps] + [(None, df[df[key].isna()])]
    ncol = 3
    nrow = int(np.ceil(len(groups) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(8 * ncol, 6.2 * nrow), squeeze=False)
    for ax, (rep, mem) in zip(axes.flat, groups, strict=False):
        head = f"代表系列 {name(rep)}" if rep is not None else "どこにも分類されない(除外)"
        draw_trajs(ax, trajs[trajs.trial_id.isin(mem.trial_id)], inv, "ax", "ay", head, anchors)
        info = seat_counts(mem) or "(なし)"
        if rep is not None and len(mem):
            info += f"\n純度 {purity(mem):.2f}(多数派の席群:{mem.truth.value_counts().index[0]})"
        ax.text(
            0.01,
            0.01,
            info,
            transform=ax.transAxes,
            fontsize=10,
            va="bottom",
            bbox=dict(fc="white", ec="#999", alpha=0.85),
        )
    for ax in list(axes.flat)[len(groups) :]:
        ax.axis("off")
    for s in SEATS:
        axes.flat[0].plot([], [], c=SEAT_COLORS[s], lw=2, label=f"席{s}(正解)")
    axes.flat[0].legend(loc="upper left", fontsize=9, ncol=2)
    fig.suptitle(f"環境{env}・{title}(色 = 正解の席、× = 終点)", fontsize=16, y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=70, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="seq3", choices=["seq3", "seq4", "seq4h"])
    args = ap.parse_args()
    out = ROOT / "outputs" / "05_classify" / args.seq
    out.mkdir(parents=True, exist_ok=True)
    configure_style()
    rcfg, ccfg = RepresentativeConfig(), ClassifyConfig()
    seqs = pd.read_csv(SRC4 / "sequences.csv", keep_default_na=False)
    anchors = pd.read_csv(SRC3 / "anchors.csv")
    trajs = pd.read_csv(SRC3 / "aligned_trajectories.csv")
    inv = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")[
        "inventory"
    ]

    all_reps, all_cls, rows = [], [], []
    for env, g in seqs.groupby("environment"):
        g = g.reset_index(drop=True)
        obs = pd.DataFrame(
            dict(trial_id=g.trial_id, seq=g[args.seq].apply(tup), term_m=g[f"{args.seq}_term"])
        )
        rep_tab = extract_representatives(list(obs.seq), rcfg)
        reps = list(rep_tab.seq[rep_tab.representative])
        a = anchors[anchors.environment == env]
        c = classify(obs, reps, ccfg)
        df = g[["trial_id", "subject", "route", "seat", "truth"]].assign(
            observed=obs.seq.apply(name),
            d1=c.d1,
            d2=c.d2,
            tau=c.tau,
            fail=c.fail,
            proposed=c.cls,
            baseline=c.exact,
            n_true=g.truth.apply(lambda s: len(tup(s))),
        )
        all_reps.append(rep_tab.assign(environment=env))
        all_cls.append(df.assign(environment=env))
        for method in ("proposed", "baseline"):
            done = df[df[method].notna()]
            row = dict(
                environment=env,
                method="提案(編集距離)" if method == "proposed" else "完全一致",
                n_reps=len(reps),
                adoption=len(done) / len(df),
                purity=float(
                    np.mean([purity(m) for _, m in done.groupby(done[method].apply(name))])
                ),
                correct=float(
                    (done[method].apply(name) == done.truth.apply(lambda s: name(tup(s)))).mean()
                ),
            )
            for n, h in df.groupby("n_true"):
                row[f"adoption_len{n}"] = h[method].notna().mean()
            rows.append(row)
        class_figure(
            env,
            df,
            "proposed",
            reps,
            trajs,
            inv,
            a,
            "提案(重み付き編集距離)による分類",
            out / f"env{env}_classes.png",
        )
        class_figure(
            env,
            df,
            "baseline",
            reps,
            trajs,
            inv,
            a,
            "完全一致(ベースライン)による分類",
            out / f"env{env}_baseline.png",
        )

    reps = pd.concat(all_reps)
    reps["seq"] = reps.seq.apply(name)
    reps.to_csv(out / "representatives.csv", index=False, encoding="utf-8-sig")
    cls = pd.concat(all_cls)
    for c in ("proposed", "baseline"):
        cls[c] = cls[c].apply(lambda s: name(s) if isinstance(s, tuple) else "")
    cls["truth"] = cls.truth.apply(lambda s: name(tup(s)))
    cls.to_csv(out / "classification.csv", index=False, encoding="utf-8-sig")
    m = pd.DataFrame(rows)
    m.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    print(reps[["environment", "seq", "n", "representative", "reason"]].to_string(index=False))
    print(m.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

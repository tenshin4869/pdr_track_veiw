"""Step 5-6 comparison: classification with the Step-3 sequences vs the Step-4 hybrid sequences.

Per environment one figure: rows = representative sequences (union of both) + excluded,
columns = Step 3 | hybrid; trajectories coloured by the true seat (evaluation only).
Usage: uv run python scripts/05b_compare_sequences.py
Needs outputs/05_classify/{seq3,seq4h}/ (scripts/05_classify.py --seq ...).
Outputs (git-ignored): outputs/05_classify/compare_env{e}.png, compare_metrics.csv
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from seatcount.experiment import cache_for_mode, pdr_cache
from seatcount.layout import SEAT_COLORS, SEATS, configure_style
from seatcount.plots import draw_trajs

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
SRC3 = ROOT / "outputs" / "03_anchors" / "route8"
OUT = ROOT / "outputs" / "05_classify"
VARIANTS = {"seq3": "Step 3 の系列", "seq4h": "ハイブリッドの系列"}


def main() -> None:
    configure_style()
    trajs = pd.read_csv(SRC3 / "aligned_trajectories.csv")
    anchors = pd.read_csv(SRC3 / "anchors.csv")
    inv = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")[
        "inventory"
    ]
    cls = {v: pd.read_csv(OUT / v / "classification.csv", keep_default_na=False) for v in VARIANTS}
    reps = {v: pd.read_csv(OUT / v / "representatives.csv") for v in VARIANTS}
    metrics = pd.concat(
        [pd.read_csv(OUT / v / "metrics.csv").assign(sequence=VARIANTS[v]) for v in VARIANTS]
    )
    metrics.to_csv(OUT / "compare_metrics.csv", index=False, encoding="utf-8-sig")

    for env in (1, 2):
        names = []
        for v in VARIANTS:
            r = reps[v]
            for s in r.seq[(r.environment == env) & r.representative]:
                if s not in names:
                    names.append(s)
        rows = [*names, ""]  # "" = excluded
        fig, axes = plt.subplots(len(rows), 2, figsize=(17, 6.0 * len(rows)), squeeze=False)
        for j, (v, label) in enumerate(VARIANTS.items()):
            c = cls[v][cls[v].environment == env]
            r = reps[v][reps[v].environment == env]
            is_rep = set(r.seq[r.representative])
            m = metrics[(metrics.environment == env) & (metrics.sequence == label)]
            mp = m[m.method.str.startswith("提案")].iloc[0]
            axes[0, j].set_title("")
            fig.text(
                0.27 + 0.5 * j,
                1.0,
                f"{label}\n採用率 {mp.adoption:.2f}・純度 {mp.purity:.2f}"
                f"・代表系列 {int(mp.n_reps)} 個",
                ha="center",
                va="bottom",
                fontsize=15,
            )
            for i, name in enumerate(rows):
                ax = axes[i, j]
                if name and name not in is_rep:
                    ax.axis("off")
                    ax.text(
                        0.5,
                        0.5,
                        f"{name}\nはこの系列では代表系列にならない",
                        ha="center",
                        va="center",
                        fontsize=13,
                        transform=ax.transAxes,
                        color="#777",
                    )
                    continue
                mem = c[c.proposed == name]
                head = f"代表系列 {name}" if name else "どこにも分類されない(除外)"
                draw_trajs(
                    ax,
                    trajs[trajs.trial_id.isin(mem.trial_id)],
                    inv,
                    "ax",
                    "ay",
                    head,
                    anchors[anchors.environment == env],
                )
                cnt = mem.seat.value_counts().sort_index()
                info = "  ".join(f"席{s}:{n}" for s, n in cnt.items()) or "(なし)"
                if name and len(mem):
                    top = mem.truth.value_counts()
                    info += f"\n純度 {top.iloc[0] / len(mem):.2f}(多数派の席群:{top.index[0]})"
                ax.text(
                    0.01,
                    0.01,
                    info,
                    transform=ax.transAxes,
                    fontsize=10,
                    va="bottom",
                    bbox=dict(fc="white", ec="#999", alpha=0.85),
                )
        for s in SEATS:
            axes[0, 0].plot([], [], c=SEAT_COLORS[s], lw=2, label=f"席{s}(正解)")
        axes[0, 0].legend(loc="upper left", fontsize=9, ncol=2)
        fig.suptitle(f"環境{env}:分類結果の比較(色 = 正解の席、× = 終点)", fontsize=17, y=1.03)
        fig.tight_layout()
        fig.savefig(OUT / f"compare_env{env}.png", dpi=80, bbox_inches="tight")
        plt.close(fig)
    cols = [
        "environment",
        "sequence",
        "method",
        "n_reps",
        "adoption",
        "purity",
        "correct",
        "adoption_len1",
        "adoption_len3",
        "adoption_len4",
    ]
    print(metrics[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

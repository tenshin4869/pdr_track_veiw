"""Step 11: paper-style results of the seat count (proposed: k by evenly spaced clouds).

Reads the outputs of scripts/06za_seat_count.py (setting G = proposed, seats.grid_k;
setting B = previous midpoint rule, same sigma / pitch / sharing) and writes
- table_counts.csv  : seats per furniture type and per environment (truth / proposed / previous)
- table_routes.csv  : k per representative route
- table_metrics.csv : k accuracy, sharing decisions, count errors
- fig_counts.png    : bar chart of the counts
- fig_topview.png   : the two environments' top views of the proposed method side by side
Labels (true seats) are used only for evaluation.

Usage: uv run python scripts/11_seat_count_results.py
Outputs (git-ignored): outputs/11_results/
"""

from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import configure_style

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "06_seats" / "seat_count_final"
OUT = ROOT / "outputs" / "11_results"
TRUE_SEATS = {"counter": 4, "table": 4}  # experiment room: counter seats 1-4, table seats 5-8
TYPE_JA = {"counter": "カウンター", "table": "テーブル"}
METHOD = {"G": "提案(等間隔の雲)", "B": "従来(広がりの中点)"}


def counts(setting: str) -> pd.DataFrame:
    r = pd.read_csv(SRC / f"routes_{setting}.csv")
    s = pd.read_csv(SRC / f"shares_{setting}.csv")
    rows = []
    for env, g in r.groupby("environment"):
        typ = dict(zip(g.route, g.seat_type, strict=True))
        sh = s[s.environment == env]
        for t in ("counter", "table"):
            k = int(g[g.seat_type == t].k.sum())
            n_sh = int(sum(typ[a] == t for a in sh.route_a))  # a share removes one seat
            rows.append(dict(environment=env, seat_type=t, k_sum=k, shares=n_sh, est=k - n_sh))
    return pd.DataFrame(rows)


def main():
    configure_style()
    OUT.mkdir(parents=True, exist_ok=True)
    summ = pd.read_csv(SRC / "summary.csv").set_index(["setting", "environment"])

    # table 1: counts
    cg, cb = counts("G"), counts("B")
    t1 = cg[["environment", "seat_type", "est"]].rename(columns={"est": "proposed"})
    t1["previous"] = cb.est.to_numpy()
    t1["truth"] = t1.seat_type.map(TRUE_SEATS)
    tot = t1.groupby("environment")[["proposed", "previous", "truth"]].sum().reset_index()
    tot["seat_type"] = "total"
    t1 = pd.concat([t1, tot]).sort_values(["environment", "seat_type"], kind="stable")
    t1["err_proposed"] = t1.proposed - t1.truth
    t1["err_previous"] = t1.previous - t1.truth
    t1 = t1[
        [
            "environment",
            "seat_type",
            "truth",
            "proposed",
            "err_proposed",
            "previous",
            "err_previous",
        ]
    ]
    t1.to_csv(OUT / "table_counts.csv", index=False, encoding="utf-8-sig")

    # table 2: routes
    rg = pd.read_csv(SRC / "routes_G.csv")
    rb = pd.read_csv(SRC / "routes_B.csv")
    t2 = rg[["environment", "route", "seat_type", "n", "true_seats", "k_true", "k"]].rename(
        columns={"k": "k_proposed"}
    )
    t2["k_previous"] = rb.k.to_numpy()
    t2.to_csv(OUT / "table_routes.csv", index=False, encoding="utf-8-sig")

    # table 3: metrics
    rows = []
    for st in ("G", "B"):
        r = pd.read_csv(SRC / f"routes_{st}.csv")
        tt = t1[t1.seat_type == "total"]
        est = tt.proposed if st == "G" else tt.previous
        rows.append(
            dict(
                method=METHOD[st],
                k_correct=int((r.k == r.k_true).sum()),
                k_routes=len(r),
                k_over=int((r.k > r.k_true).sum()),
                k_under=int((r.k < r.k_true).sum()),
                shares=int(summ.loc[st].shares.sum()),
                shares_correct=int(summ.loc[st].shares_correct.sum()),
                shares_missed=int(summ.loc[st].missed_shares.sum()),
                count_env1=int(est.iloc[0]),
                count_env2=int(est.iloc[1]),
                mae_total=float(np.mean(np.abs(est.to_numpy() - tt.truth.to_numpy()))),
                mae_type=float(
                    np.mean(
                        np.abs(
                            (
                                t1[t1.seat_type != "total"].proposed
                                if st == "G"
                                else t1[t1.seat_type != "total"].previous
                            ).to_numpy()
                            - t1[t1.seat_type != "total"].truth.to_numpy()
                        )
                    )
                ),
            )
        )
    t3 = pd.DataFrame(rows)
    t3.to_csv(OUT / "table_metrics.csv", index=False, encoding="utf-8-sig")
    print(t1.to_string(index=False))
    print(t2.to_string(index=False))
    print(t3.to_string(index=False))

    # figure: counts
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    w = 0.26
    for ax, env in zip(axs, (1, 2), strict=True):
        d = t1[t1.environment == env].set_index("seat_type").loc[["counter", "table", "total"]]
        x = np.arange(3)
        for i, (col, lab, c) in enumerate(
            [
                ("truth", "正解", "#444444"),
                ("proposed", METHOD["G"], "#009E73"),
                ("previous", METHOD["B"], "#BBBBBB"),
            ]
        ):
            bars = ax.bar(x + (i - 1) * w, d[col], w, label=lab, color=c)
            ax.bar_label(bars, fontsize=9, padding=2)
        ax.set_xticks(x, ["カウンター", "テーブル", "店全体"])
        ax.set_title(f"環境{env}", fontsize=11)
        ax.set_ylim(0, 12)
        ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("席数")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "fig_counts.png", dpi=200)
    plt.close(fig)

    # figure: top views side by side
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.6))
    for ax, env in zip(axs, (1, 2), strict=True):
        ax.imshow(mpimg.imread(SRC / f"env{env}_G.png"))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig_topview.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

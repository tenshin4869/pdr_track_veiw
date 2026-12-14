"""Step 11: paper-style results of the seat count (k by evenly spaced clouds).

Reads the outputs of scripts/06za_seat_count.py and writes
- table_counts.csv  : seats per furniture type and per environment (truth / estimate)
- table_routes.csv  : k per representative route
- table_metrics.csv : k accuracy, sharing decisions, count errors
- fig_counts.png    : bar chart of the counts
- fig_topview.png   : the two environments' top views side by side
Environment 1 = no floor guide (指示なし), environment 2 = floor guide (指示あり).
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
GUIDE = {1: "指示なし", 2: "指示あり"}


def counts() -> pd.DataFrame:
    r = pd.read_csv(SRC / "routes.csv")
    s = pd.read_csv(SRC / "shares.csv")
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
    summ = pd.read_csv(SRC / "summary.csv")

    # table 1: counts
    t1 = counts()[["environment", "seat_type", "est"]]
    t1["truth"] = t1.seat_type.map(TRUE_SEATS)
    tot = t1.groupby("environment")[["est", "truth"]].sum().reset_index()
    tot["seat_type"] = "total"
    t1 = pd.concat([t1, tot]).sort_values(["environment", "seat_type"], kind="stable")
    t1["err"] = t1.est - t1.truth
    t1 = t1[["environment", "seat_type", "truth", "est", "err"]]
    t1.to_csv(OUT / "table_counts.csv", index=False, encoding="utf-8-sig")

    # table 2: routes
    r = pd.read_csv(SRC / "routes.csv")
    t2 = r[["environment", "route", "seat_type", "n", "true_seats", "k_true", "k"]]
    t2.to_csv(OUT / "table_routes.csv", index=False, encoding="utf-8-sig")

    # table 3: metrics
    tt = t1[t1.seat_type == "total"]
    ty = t1[t1.seat_type != "total"]
    t3 = pd.DataFrame(
        [
            dict(
                k_correct=int((r.k == r.k_true).sum()),
                k_routes=len(r),
                k_over=int((r.k > r.k_true).sum()),
                k_under=int((r.k < r.k_true).sum()),
                shares=int(summ.shares.sum()),
                shares_correct=int(summ.shares_correct.sum()),
                shares_missed=int(summ.missed_shares.sum()),
                count_env1=int(tt.est.iloc[0]),
                count_env2=int(tt.est.iloc[1]),
                mae_total=float(np.mean(np.abs(tt.err))),
                mae_type=float(np.mean(np.abs(ty.err))),
            )
        ]
    )
    t3.to_csv(OUT / "table_metrics.csv", index=False, encoding="utf-8-sig")
    print(t1.to_string(index=False))
    print(t2.to_string(index=False))
    print(t3.to_string(index=False))

    # figure: counts
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    w = 0.36
    for ax, env in zip(axs, (1, 2), strict=True):
        d = t1[t1.environment == env].set_index("seat_type").loc[["counter", "table", "total"]]
        x = np.arange(3)
        for i, (col, lab, c) in enumerate(
            [("truth", "正解", "#444444"), ("est", "推定", "#009E73")]
        ):
            bars = ax.bar(x + (i - 0.5) * w, d[col], w, label=lab, color=c)
            ax.bar_label(bars, fontsize=9, padding=2)
        ax.set_xticks(x, ["カウンター", "テーブル", "店全体"])
        ax.set_title(f"環境{env}({GUIDE[env]})", fontsize=11)
        ax.set_ylim(0, 12)
        ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel("席数")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "fig_counts.png", dpi=200)
    plt.close(fig)

    # figure: top views side by side
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.6))
    for ax, env in zip(axs, (1, 2), strict=True):
        ax.imshow(mpimg.imread(SRC / f"env{env}.png"))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig_topview.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Step 6p: seat count per furniture with a seat-type share distance (requirements S5-S7).

Route8 mode, Step-3 sequences. Seat type from S2-S4 (06l); k of each route from its spread
(sigma-a, prior pitch per type); candidates merged within each furniture under
share distance = factor[type] x unit, unit = sigma of the environment or the pitch of the type
(user decision 2026-10-16: tables share too, condition per seat type, measured with the
environment's error or the pitch). The tentative factors are NOT tuned; the scan shows what
other factors would give. Truth (evaluation only): 4 counter + 4 table seats per environment;
true shared seats: environment 1 counter 1 (seat 2), otherwise 0.
Usage: uv run python scripts/06p_seat_count.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Outputs (git-ignored): outputs/06_seats/seat_count/{seat_count.png, scan.png, candidates.csv,
  summary.csv, scan.csv}
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import configure_style, draw_layout
from seatcount.seats import (
    SeatCountConfig,
    SeatTypeConfig,
    block_relations,
    count_seats,
    describe_blocks,
    furniture_groups,
    share_distance,
    spread_counts,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "seat_count"
TYPE_COL = {"counter": "#0072B2", "table": "#D55E00"}
TYPE_JA = {"counter": "カウンター", "table": "テーブル"}
ROUTE_COL = ["#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#CC79A7"]
TRUE_SEATS = {"counter": 4, "table": 4}
TRUE_SHARED = {(1, "counter"): 1, (1, "table"): 0, (2, "counter"): 0, (2, "table"): 0}
UNIT_JA = {"sigma": "σ(その環境の誤差)", "pitch": "Δ(席種の間隔)"}


def load():
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    envs = {}
    for env in (1, 2):
        g = pts[pts.environment == env]
        p = {r: m[["px", "py"]].to_numpy() for r, m in g.groupby("route")}
        b = describe_blocks(p)
        grp = furniture_groups(b, block_relations(b, SeatTypeConfig()))
        true_k = {}
        for r, m in g.groupby("route"):
            vc = m.seat.value_counts()
            true_k[r] = int((vc >= 10).sum())
        envs[env] = (g, p, grp, true_k)
    return envs


def summarise(env, out, true_k) -> list:
    rows = []
    for t, m in out.groupby("seat_type"):
        k = m.groupby("route").k.first()
        rows.append(
            dict(
                environment=env,
                seat_type=t,
                sum_k=int(k.sum()),
                true_sum_k=int(sum(true_k[r] for r in k.index)),
                k_correct=f"{sum(k[r] == true_k[r] for r in k.index)}/{len(k)}",
                merged=int(k.sum() - m.seat_id.nunique()),
                true_merged=TRUE_SHARED[(env, t)],
                seats=int(m.seat_id.nunique()),
                true_seats=TRUE_SEATS[t],
            )
        )
    return rows


def figure(envs, results, cfg, name) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(22, 9.5))
    for ax, env in zip(axes, (1, 2), strict=True):
        g, p, grp, true_k = envs[env]
        out = results[env]
        draw_layout(ax)
        col = dict(zip(sorted(p), ROUTE_COL, strict=True))
        for r, xy in p.items():
            ax.scatter(xy[:, 0], xy[:, 1], s=5, c=col[r], alpha=0.12)
        for _, c in out.iterrows():
            ax.scatter(c.x, c.y, s=90, c=col[c.route], edgecolors="k", zorder=6, marker="s")
            ax.plot([c.x, c.seat_x], [c.y, c.seat_y], c="k", lw=1, zorder=5)
        seats = out.groupby("seat_id").first()
        for _, s in seats.iterrows():
            n = (out.seat_id == s.name).sum()
            ax.scatter(
                s.seat_x,
                s.seat_y,
                s=420,
                facecolors="none",
                edgecolors=TYPE_COL[s.seat_type],
                lw=3 if n > 1 else 1.5,
                zorder=7,
            )
        lines = []
        for t, m in out.groupby("seat_type"):
            k = m.groupby("route").k.first()
            lines.append(
                f"{TYPE_JA[t]}:系列の席数 {'+'.join(map(str, k))} = {k.sum()}、"
                f"共有 {k.sum() - m.seat_id.nunique()} → {m.seat_id.nunique()} 席"
                f"(正解 {TRUE_SEATS[t]})"
            )
        for r in sorted(p):
            kk = out[out.route == r].k.iloc[0]
            lines.append(
                f"■ {r.replace(' → ', '→')}:k = {kk}(正解 {true_k[r]})"
                + (" ○" if kk == true_k[r] else " ×")
            )
        ax.text(
            -0.4,
            -1.4,
            "\n".join(lines),
            fontsize=11,
            va="bottom",
            bbox=dict(fc="white", ec="#ccc", alpha=0.9),
        )
        ax.set_xlim(-0.5, 8.5)
        ax.set_ylim(-1.5, 6.0)
        ax.set_title(f"環境{env}", loc="left", fontsize=15, weight="bold")
    share_txt = "、".join(
        f"{TYPE_JA[t]} {cfg.share_factor[t]:g} × {UNIT_JA[cfg.share_unit]}"
        for t in ("counter", "table")
    )
    fig.suptitle(
        f"席数の推定:■ = 系列ごとの席の候補(色 = 代表系列)、○ = 数えた席(太い ○ = 共有された席)\n"
        f"共有の距離 = {share_txt}。席の間隔 Δ = カウンター {cfg.pitch_m['counter']} m・"
        f"テーブル {cfg.pitch_m['table']} m(仮)",
        fontsize=15,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=65, bbox_inches="tight")
    plt.close(fig)


def scan(envs, base) -> pd.DataFrame:
    rows = []
    grids = {"sigma": np.arange(0, 3.01, 0.25), "pitch": np.arange(0, 2.01, 0.1)}
    for unit, grid in grids.items():
        for f in grid:
            cfg = replace(base, share_unit=unit, share_factor={"counter": f, "table": f})
            for env, (_, p, grp, true_k) in envs.items():
                out = count_seats(p, grp, cfg)
                sigma = next(iter(spread_counts(p).values()))["sigma"]
                for row in summarise(env, out, true_k):
                    row |= dict(
                        unit=unit,
                        factor=round(float(f), 2),
                        dist_m=share_distance(row["seat_type"], sigma, cfg),
                    )
                    rows.append(row)
    return pd.DataFrame(rows)


def scan_figure(df, cfg) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(18, 11), sharey=True)
    for i, unit in enumerate(("sigma", "pitch")):
        for j, t in enumerate(("counter", "table")):
            ax = axes[i, j]
            for env, mk in ((1, "o"), (2, "s")):
                m = df[(df.unit == unit) & (df.seat_type == t) & (df.environment == env)]
                ax.plot(m.factor, m.seats, marker=mk, c=TYPE_COL[t], lw=2, label=f"環境{env}")
                ax.plot(
                    m.factor,
                    m.sum_k,
                    ls=":",
                    c=TYPE_COL[t],
                    lw=1,
                    marker=mk,
                    ms=4,
                    alpha=0.6,
                    label=f"環境{env}:共有前(系列の席数の和)",
                )
            ax.axhline(TRUE_SEATS[t], c="k", ls="--", lw=1)
            ax.text(ax.get_xlim()[1], TRUE_SEATS[t] + 0.1, "正解 4 席", ha="right", fontsize=11)
            if cfg.share_unit == unit:
                ax.axvline(cfg.share_factor[t], c="#1f7a4d", lw=2)
                ax.text(
                    cfg.share_factor[t],
                    0.3,
                    " 今の仮の値",
                    color="#1f7a4d",
                    fontsize=11,
                )
            ax.set_xlabel(f"共有の距離 = 倍率 × {UNIT_JA[unit]}")
            ax.set_ylabel("家具の席数")
            ax.set_ylim(0, 8)
            ax.set_title(
                f"{TYPE_JA[t]}:物差し = {UNIT_JA[unit]}", loc="left", fontsize=13, weight="bold"
            )
            ax.legend(fontsize=9, loc="upper right")
    fig.suptitle(
        "共有の距離の倍率を変えたときの家具の席数(実線 = 共有後、点線 = 共有前)", fontsize=15
    )
    fig.tight_layout()
    fig.savefig(OUT / "scan.png", dpi=65, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    envs = load()
    base = SeatCountConfig()
    allc, alls = [], []
    for unit, name in (("sigma", "seat_count"), ("pitch", "seat_count_pitch")):
        cfg = base if unit == base.share_unit else replace(base, share_unit=unit)
        if unit == "pitch":  # same distances as the sigma defaults, expressed in pitches
            cfg = replace(cfg, share_factor={"counter": 1.2, "table": 0.6})
        res = {}
        for env, (_, p, grp, true_k) in envs.items():
            res[env] = count_seats(p, grp, cfg)
            allc.append(res[env].assign(environment=env, unit=unit))
            alls += [r | dict(unit=unit) for r in summarise(env, res[env], true_k)]
        figure(envs, res, cfg, name)
    summary = pd.DataFrame(alls)
    print(summary.to_string(index=False))
    pd.concat(allc).to_csv(OUT / "candidates.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    sc = scan(envs, base)
    sc.to_csv(OUT / "scan.csv", index=False, encoding="utf-8-sig")
    ok = sc.groupby(["unit", "seat_type", "factor"]).apply(
        lambda m: bool((m.seats == m.true_seats).all()), include_groups=False
    )
    for (unit, t), m in ok.groupby(level=[0, 1]):
        good = [f for (_, _, f), v in m.items() if v]
        print(f"{unit:5s} {t:7s}: factors giving 4 seats in both environments: {good}")
    scan_figure(sc, base)


if __name__ == "__main__":
    main()

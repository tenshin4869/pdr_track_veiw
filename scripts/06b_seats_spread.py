"""Step 6b: seat counting, revision A (k from the spread) + D (share seats only between routes
with the same last anchor), route8 mode, Step-3 sequences.

Seat points: "終点" = endpoint corrected with all anchors but the last (scripts/06_seats.py),
"曲がり地点" = the last anchored turn point (corrected with the anchors before it).
Sensitivity to the seat-pitch prior (0.8 / 0.9 / 1.0 m) and to the merge rule (D vs any route).
Evaluation only (labels): seats of a route = true seats with >= 10 trajectories in it; total 8.
Usage: uv run python scripts/06b_seats_spread.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py), outputs/03_anchors/route8/turns.csv
Outputs (git-ignored): outputs/06_seats/spread/{blocks.png, k_raw.png, sensitivity.csv, routes.csv}
"""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import SEATS, configure_style, draw_layout
from seatcount.seats import SeatConfig, assemble, spread_counts

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "spread"
FEATURES = {"終点(最後のアンカーだけ補正しない)": ("px", "py"), "最後の曲がり地点": ("ax", "ay")}
ROUTE_COLS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#882255", "#56B4E9"]


def run(pts: pd.DataFrame, env: int, cols, cfg: SeatConfig, rule: str):
    g = pts[pts.environment == env]
    routes = list(g.route.value_counts().index)
    res = spread_counts({r: g[g.route == r][list(cols)].to_numpy() for r in routes}, cfg)
    last = {r: r.split(" → ")[-1] for r in routes}
    seats = assemble(
        {r: v["seats"] for r, v in res.items()}, cfg, last_anchor=last if rule == "D" else None
    )
    truth = {}
    for r in routes:
        vc = g[g.route == r].seat.value_counts()
        truth[r] = sorted(vc.index[vc >= 10])
    return routes, res, seats, truth


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    t = pd.read_csv(ROOT / "outputs" / "03_anchors" / "route8" / "turns.csv", keep_default_na=False)
    last = (
        t[t.anchor_id != ""].sort_values(["trial_id", "t_mid"]).groupby("trial_id").tail(1)
    ).set_index("trial_id")[["ax", "ay"]]
    pts = pts.set_index("trial_id").join(last).reset_index()

    sens, route_rows = [], []
    for fname, cols in FEATURES.items():
        for pitch in (0.8, 0.9, 1.0):
            cfg = replace(SeatConfig(), seat_pitch_m=pitch)
            for rule in ("D", "any"):
                for env in (1, 2):
                    routes, res, seats, truth = run(pts, env, cols, cfg, rule)
                    k_ok = sum(res[r]["k"] == len(truth[r]) for r in routes)
                    sens.append(
                        dict(
                            feature=fname,
                            pitch=pitch,
                            merge=rule,
                            environment=env,
                            estimated=seats.seat_id.nunique(),
                            true=len(SEATS),
                            sum_k=sum(v["k"] for v in res.values()),
                            routes_k_correct=f"{k_ok}/{len(routes)}",
                        )
                    )
                    if rule == "D":
                        for r in routes:
                            route_rows.append(
                                dict(
                                    feature=fname,
                                    pitch=pitch,
                                    environment=env,
                                    route=r,
                                    sd=res[r]["sd"],
                                    sigma=res[r]["sigma"],
                                    k_raw=res[r]["k_raw"],
                                    k=res[r]["k"],
                                    k_true=len(truth[r]),
                                    true_seats=truth[r],
                                )
                            )
    s, rr = pd.DataFrame(sens), pd.DataFrame(route_rows)
    s.to_csv(OUT / "sensitivity.csv", index=False, encoding="utf-8-sig")
    rr.to_csv(OUT / "routes.csv", index=False, encoding="utf-8-sig")
    print(s.to_string(index=False))
    print(rr[rr.pitch == 0.9].round(2).to_string(index=False))

    # top views at pitch 0.9, rule D
    cfg = SeatConfig()
    fig, axes = plt.subplots(2, 2, figsize=(22, 17))
    for i, (fname, cols) in enumerate(FEATURES.items()):
        for j, env in enumerate((1, 2)):
            ax = axes[i, j]
            routes, res, seats, truth = run(pts, env, cols, cfg, "D")
            g = pts[pts.environment == env]
            draw_layout(ax)
            for n, r in enumerate(routes):
                c = ROUTE_COLS[n % len(ROUTE_COLS)]
                m = g[g.route == r]
                ax.scatter(m[cols[0]], m[cols[1]], s=8, c=c, alpha=0.3)
                v = res[r]
                u, w = v["axis"], np.array([-v["axis"][1], v["axis"][0]]) * 0.2
                e0, e1 = v["seats"][0] - u * 0.35, v["seats"][-1] + u * 0.35
                poly = np.array([e0 + w, e1 + w, e1 - w, e0 - w, e0 + w])
                ax.fill(poly[:, 0], poly[:, 1], color=c, alpha=0.3)
                ax.plot(
                    poly[:, 0],
                    poly[:, 1],
                    c=c,
                    lw=2,
                    label=f"{r}:1×{v['k']}(計算値 {v['k_raw']:.2f}、正解 {len(truth[r])} 席)",
                )
                ax.scatter(v["seats"][:, 0], v["seats"][:, 1], s=70, c=c, edgecolors="k", zorder=6)
            pos = seats.groupby("seat_id")[["seat_x", "seat_y"]].first()
            for _, p in pos.iterrows():
                ax.scatter(
                    p.seat_x, p.seat_y, s=380, facecolors="none", edgecolors="k", lw=2, zorder=7
                )
            ax.set_xlim(-0.5, 8.5)
            ax.set_ylim(-1.5, 6.0)
            ax.set_title(
                f"環境{env}・席の点 = {fname}\n"
                f"推定 {seats.seat_id.nunique()} 席 / 正解 {len(SEATS)} 席"
                f"(席の間隔 {cfg.seat_pitch_m} m、σ = {res[routes[0]]['sigma']:.2f} m)",
                loc="left",
                fontsize=13,
            )
            ax.legend(loc="upper left", fontsize=9)
    fig.suptitle(
        "改良 A+D:広がりから各経路の席数 k を求め(ブロック)、"
        "最後のアンカーが同じ経路どうしだけ組み立てる",
        fontsize=16,
    )
    fig.tight_layout()
    fig.savefig(OUT / "blocks.png", dpi=65, bbox_inches="tight")
    plt.close(fig)

    # k_raw vs true k
    fig, axes = plt.subplots(1, 2, figsize=(20, 6.5), sharey=True)
    for ax, (fname, _) in zip(axes, FEATURES.items(), strict=True):
        d = rr[(rr.feature == fname) & (rr.pitch == 0.9)].reset_index(drop=True)
        lab = [f"環境{e}\n{r}" for e, r in zip(d.environment, d.route, strict=True)]
        x = np.arange(len(d))
        ax.bar(x - 0.2, d.k_raw, 0.4, color="#0072B2", label="計算した k(四捨五入前)")
        ax.bar(x + 0.2, d.k_true, 0.4, color="#bbbbbb", label="正解の席数")
        for y in (1.5, 2.5):
            ax.axhline(y, c="#a3342a", ls=":", lw=1)
        ax.set_xticks(x, lab, fontsize=8, rotation=60, ha="right")
        ax.set_title(
            f"席の点 = {fname}(席の間隔 0.9 m)\n点線 = 四捨五入の境目(1.5、2.5)", loc="left"
        )
        ax.legend(fontsize=10)
    axes[0].set_ylabel("席数")
    fig.tight_layout()
    fig.savefig(OUT / "k_raw.png", dpi=75, bbox_inches="tight")


if __name__ == "__main__":
    main()

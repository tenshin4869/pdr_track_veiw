"""Step 6s: check of the share distance of the hand-to-hand joining of 06e (evaluation only).

The share distance is set from reasoning (0.5 x pitch of the seat type, HandShareConfig);
this scan does NOT choose it. Everything as in scripts/06e except the share distance, which
is varied as factor x pitch to show how far the reasoned value is from where right and wrong
joins appear in this data. Joins between blocks of each seat type are judged right (both ends
are the same true seat) or wrong. Labels for evaluation only.
Usage: uv run python scripts/06s_hand_share_scan.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Outputs (git-ignored): outputs/06_seats/hand_share/{scan.png, scan.csv}
"""

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import configure_style
from seatcount.seats import (
    HandShareConfig,
    SeatConfig,
    SeatTypeConfig,
    assemble_hands,
    block_relations,
    describe_blocks,
    furniture_groups,
    hand_share_distances,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "hand_share"
TYPE_JA = {"counter": "カウンター", "table": "テーブル"}
TRUE_SEATS = {"counter": 4, "table": 4}
FACTORS = np.round(np.arange(0, 2.01, 0.05), 3)  # share distance in units of the pitch

_spec = importlib.util.spec_from_file_location("hands", ROOT / "scripts" / "06d_assembly_hands.py")
hands = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hands)


def seat_types(g: pd.DataFrame) -> dict:
    pts = {r: m[["px", "py"]].to_numpy() for r, m in g.groupby("route")}
    b = describe_blocks(pts)
    grp = furniture_groups(b, block_relations(b, SeatTypeConfig()))
    return dict(zip(grp.route, grp.seat_type, strict=True))


def run(g, ratio, cfg):
    routes, res, tag, truth = hands.parts(g, cfg)
    types = seat_types(g)
    sigma = next(iter(res.values()))["sigma"]
    dist = hand_share_distances(types, HandShareConfig(share_ratio=ratio))
    out = assemble_hands(res, dist, cfg)
    return out, res, truth, types, sigma


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cfg = SeatConfig()
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    rows = []
    for env in (1, 2):
        g = pts[pts.environment == env]
        for f in FACTORS:
            out, res, truth, types, sigma = run(g, f, cfg)
            for t in ("counter", "table"):
                m = out[out.route.map(types) == t]
                right = wrong = 0
                for _, grp in m.groupby("seat_id"):
                    if len(grp) > 1:
                        ts = {truth[x] for x in zip(grp.route, grp.peak, strict=True)}
                        right += len(ts) == 1
                        wrong += len(ts) > 1
                rows.append(
                    dict(
                        environment=env,
                        seat_type=t,
                        factor=f,
                        dist_m=f * HandShareConfig().pitch_m[t],
                        sigma=sigma,
                        blocks=int(sum(res[r]["k"] for r in res if types[r] == t)),
                        seats=int(m.seat_id.nunique()),
                        right=right,
                        wrong=wrong,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scan.csv", index=False, encoding="utf-8-sig")
    for (env, t), m in df.groupby(["environment", "seat_type"]):
        ch = m[(m[["right", "wrong"]].diff().abs().sum(axis=1) > 0) | (m.factor == 0)]
        print(f"env{env} {t}: sigma {m.sigma.iloc[0]:.2f}")
        print(
            ch[["factor", "dist_m", "blocks", "seats", "right", "wrong"]]
            .round(2)
            .to_string(index=False)
        )

    fig, axes = plt.subplots(1, 2, figsize=(20, 7), sharey=True)
    cur = HandShareConfig().share_ratio
    for ax, t in zip(axes, ("counter", "table"), strict=True):
        for env, mk in ((1, "o"), (2, "s")):
            m = df[(df.environment == env) & (df.seat_type == t)]
            ax.plot(m.factor, m.right, marker=mk, c="#1f7a4d", lw=2, label=f"環境{env}:正しい共有")
            ax.plot(
                m.factor,
                m.wrong,
                marker=mk,
                c="#a3342a",
                lw=2,
                ls="--",
                label=f"環境{env}:誤った共有",
            )
        ax.axvline(cur, c="#555", lw=1.5, ls=":")
        ax.text(cur, 2.6, f" 理屈で決めた値\n {cur:g}Δ", fontsize=11, color="#555")
        truth_n = {
            "counter": "正しい共有は環境1 で 1 件、環境2 で 0 件",
            "table": "正しい共有は両環境とも 0 件",
        }
        ax.set_title(
            f"{TYPE_JA[t]}:共有の距離 = 倍率 × Δ({truth_n[t]})",
            loc="left",
            fontsize=14,
            weight="bold",
        )
        ax.set_xlabel("倍率(隣の席との間隔 Δ の何倍以内なら端の席を共有するか)")
        ax.set_ylabel("共有した件数")
        ax.set_ylim(-0.2, 3.2)
        ax.set_yticks([0, 1, 2, 3])
        ax.legend(fontsize=10, loc="upper left")
    s1, s2 = (df[df.environment == e].sigma.iloc[0] for e in (1, 2))
    fig.suptitle(
        "手と手の結合(06e)で、共有の距離を変えたときの共有の件数(確認用。値は理屈で 0.5Δ に決めた)"
        f"(Δ:カウンター {HandShareConfig().pitch_m['counter']} m・テーブル "
        f"{HandShareConfig().pitch_m['table']} m、σ:環境1 = {s1:.2f} m、環境2 = {s2:.2f} m)",
        fontsize=15,
    )
    fig.tight_layout()
    fig.savefig(OUT / "scan.png", dpi=65, bbox_inches="tight")


if __name__ == "__main__":
    main()

"""Step 6z: number of seats k per representative route with the midpoint thresholds (S4).

Expected spread of a route with k seats (equal people per seat, seat pitch D, one-seat
spread sigma): s_k = sqrt(sigma^2 + D^2 (k^2 - 1) / 12). The boundary between k and k + 1
is (s_k + s_{k+1}) / 2, i.e. the k whose s_k is nearest to the measured s is chosen
(requirements 2026-11-05/06). sigma from the one-seat calibration (scripts/09_kousei_sigma.py),
D per seat type (user decision 2026-11-06), times the PDR stretch measured in the calibration.
The seat type is the ESTIMATED one (S3, seats.furniture_groups). Labels for evaluation only.

Usage: uv run python scripts/06z_k_midpoint.py
Needs outputs/06_seats/seat_points.csv (scripts/06_seats.py).
Outputs (git-ignored): outputs/06_seats/k_midpoint/{k_table.csv, k_thresholds.png}
"""

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.layout import configure_style
from seatcount.seats import block_relations, describe_blocks, furniture_groups

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "06_seats" / "k_midpoint"
TYPE_JA = {"counter": "カウンター", "table": "テーブル"}
TYPE_COL = {"counter": "#0072B2", "table": "#D55E00"}


@dataclass(frozen=True)
class KConfig:
    # Tentative values (requirements D2), not tuned on the experiment.
    sigma_m: float = 0.5745  # one-seat spread, calibration 2026-11-06 (provisional)
    pitch_real_m: dict = field(
        default_factory=lambda: {"counter": 0.60, "table": 0.50}
    )  # seat pitch per type in the real room (user decision 2026-11-06, sources to be checked)
    stretch: float = 1.12  # PDR distances are this much longer (calibration, first 3 m)
    max_k: int = 3  # user hypothesis 2026-11-06: a route confuses at most 3 neighbouring seats


def expected_s(k: np.ndarray, sigma: float, pitch: float) -> np.ndarray:
    """s_k = sqrt(sigma^2 + pitch^2 (k^2 - 1) / 12) (requirements S4)."""
    return np.sqrt(sigma**2 + pitch**2 * (k**2 - 1) / 12)


def choose_k(s: float, sigma: float, pitch: float, max_k: int) -> int:
    """k whose expected spread is nearest to s (= midpoint thresholds)."""
    ks = np.arange(1, max_k + 1)
    return int(ks[np.argmin(np.abs(expected_s(ks, sigma, pitch) - s))])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    cfg = KConfig()
    pts = pd.read_csv(ROOT / "outputs" / "06_seats" / "seat_points.csv")
    pitch = {t: p * cfg.stretch for t, p in cfg.pitch_real_m.items()}
    ks = np.arange(1, cfg.max_k + 1)
    rows = []
    for env, g in pts.groupby("environment"):
        b = describe_blocks({r: m[["px", "py"]].to_numpy() for r, m in g.groupby("route")})
        grp = furniture_groups(b, block_relations(b)).set_index("route")
        for _, blk in b.iterrows():
            t = grp.seat_type[blk.route]
            vc = g[g.route == blk.route].seat.value_counts()
            rows.append(
                dict(
                    environment=env,
                    route=blk.route,
                    seat_type=t,
                    n=int(blk.n),
                    s=blk.s,
                    k=choose_k(blk.s, cfg.sigma_m, pitch[t], cfg.max_k),
                    k_true=int((vc >= 10).sum()),  # evaluation only
                    true_seats="・".join(str(int(x)) for x in sorted(vc.index[vc >= 10])),
                )
            )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "k_table.csv", index=False, encoding="utf-8-sig")
    for t, p in pitch.items():
        sk = expected_s(ks, cfg.sigma_m, p)
        bounds = (sk[:-1] + sk[1:]) / 2
        print(f"{t}: pitch {p:.3f} m, s_k {np.round(sk, 3)}, boundaries {np.round(bounds, 3)}")
    print(tab.round(3).to_string(index=False))
    print("k correct:", int((tab.k == tab.k_true).sum()), "/", len(tab))

    # figure: threshold bands per seat type, each route's s on them
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), sharex=True)
    for ax, t in zip(axes, ("counter", "table"), strict=True):
        sk = expected_s(ks, cfg.sigma_m, pitch[t])
        bounds = np.r_[0.0, (sk[:-1] + sk[1:]) / 2, 2.0]
        for i, k in enumerate(ks):
            ax.axvspan(bounds[i], bounds[i + 1], color=plt.cm.Greys(0.08 + 0.1 * i), zorder=0)
            ax.text(
                (max(bounds[i], 0.4) + min(bounds[i + 1], 1.3)) / 2,
                1.02,
                f"k = {k}",
                ha="center",
                transform=ax.get_xaxis_transform(),
                fontsize=11,
                weight="bold",
            )
            ax.axvline(sk[i], color="#999", ls=":", lw=1)
        for b_ in bounds[1:-1]:
            ax.axvline(b_, color="k", lw=1.2)
        sel = tab[tab.seat_type == t].reset_index(drop=True)
        for j, r in sel.iterrows():
            y = len(sel) - j
            ok = r.k == r.k_true
            ax.plot(r.s, y, "o", ms=10, color=TYPE_COL[t], mec="k")
            ax.text(
                r.s + 0.015,
                y + 0.18,
                f"環境{r.environment} {r.route.replace(' → ', '→')}  s = {r.s:.2f}"
                f" → k = {r.k}(正解 {r.k_true}{' ○' if ok else ' ×'})",
                fontsize=9,
                color="#1f7a4d" if ok else "#a3342a",
            )
        ax.set_ylim(0.3, len(sel) + 0.9)
        ax.set_yticks([])
        ax.set_xlim(0.4, 1.3)
        ax.set_xlabel("代表系列の広がり s (m)")
        ax.set_title(
            f"{TYPE_JA[t]}:Δ = {cfg.pitch_real_m[t]:.2f} × {cfg.stretch} = {pitch[t]:.3f} m"
            f"\n点線 = 予想 s_k({', '.join(f'{v:.2f}' for v in sk)})、実線 = 境目",
            fontsize=11,
            pad=24,
        )
    fig.suptitle(
        f"席数 k の判定(予想の中間、σ = {cfg.sigma_m:.2f} m、席種は推定値。正解は確認用)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(OUT / "k_thresholds.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()

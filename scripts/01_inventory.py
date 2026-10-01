"""Step 1: build the recording inventory, run basic data checks, draw the room layout.

Usage: uv run python scripts/01_inventory.py
Outputs (git-ignored): outputs/01_inventory/
"""

import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seatcount.io import SENSOR_FILES, build_inventory, load_recording
from seatcount.layout import configure_style, draw_layout

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
OUT = ROOT / "outputs" / "01_inventory"


def diagnose(path: str) -> dict:
    """Per-recording sensor summary: duration, sampling rate, pauses, device."""
    rec = load_recording(path)
    d: dict = {}
    for key in SENSOR_FILES.values():
        if key not in rec:
            d[f"{key}_hz"] = np.nan
            continue
        t = rec[key]["t"].to_numpy()
        d[f"{key}_hz"] = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else np.nan
        if key == "gyro":
            d["duration_s"] = t[-1] - t[0]
            d["max_gap_s"] = float(np.diff(t).max()) if len(t) > 1 else np.nan
    ev = rec.get("events")
    d["n_pause_events"] = int((ev["event"] == "PAUSE").sum()) if ev is not None else -1
    with zipfile.ZipFile(path) as z:
        dev = pd.read_csv(z.open("meta/device.csv")).set_index("property")["value"]
    d["device_model"] = dev.get("deviceModel", "")
    return d


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    inv = build_inventory(DATA)
    diag = pd.DataFrame([diagnose(p) for p in inv["path"]])
    inv = pd.concat([inv, diag], axis=1)
    inv["duplicate"] = inv["sha256"].duplicated(keep=False)
    inv.to_csv(OUT / "inventory.csv", index=False, encoding="utf-8-sig")

    counts = inv.pivot_table(
        index="subject", columns=["environment", "route"], values="trial_id", aggfunc="count"
    )
    counts.to_csv(OUT / "counts.csv", encoding="utf-8-sig")

    print(f"recordings: {len(inv)}  subjects: {sorted(inv.subject.unique())}")
    print(f"cells != 5 recordings: {int((counts != 5).sum().sum())} (of {counts.size})")
    print(f"duplicate files: {int(inv.duplicate.sum())}")
    print(f"devices: {inv.device_model.value_counts().to_dict()}")
    print(f"missing sensors: {inv.filter(like='_hz').isna().sum()[lambda s: s > 0].to_dict()}")
    print("sampling rate [Hz] (median / min):")
    for c in inv.filter(like="_hz").columns:
        print(f"  {c:16s} {inv[c].median():6.1f} / {inv[c].min():6.1f}")
    print(f"duration [s]: {inv.duration_s.describe()[['min', '50%', 'max']].round(1).to_dict()}")
    print(f"max sample gap > 0.5 s: {int((inv.max_gap_s > 0.5).sum())}")
    print(f"pause events: {inv.n_pause_events.value_counts().to_dict()}")

    configure_style()
    fig, ax = plt.subplots(figsize=(10, 7))
    draw_layout(ax)
    ax.set_xlim(-0.5, 6.8)
    ax.set_ylim(-0.5, 4.3)
    ax.set_title("実験環境・正解席配置")
    fig.savefig(OUT / "00_experiment_layout.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

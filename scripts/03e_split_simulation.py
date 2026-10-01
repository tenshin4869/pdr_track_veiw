"""Step 3e: validate the anchor split rule on synthetic clusters (false splits / detection).

Usage: uv run python scripts/03e_split_simulation.py
Prints the share of clusters split per scenario (300 repetitions each).
"""

import numpy as np

from seatcount.anchors import AnchorConfig, split_cluster

CFG = AnchorConfig(split=True, min_trajectories=20)
REPS = 300


def main() -> None:
    rng = np.random.default_rng(3)
    scenarios = {
        "1つの山・正規分布 n=120": lambda: rng.normal(0, (0.4, 0.3), (120, 2)),
        "1つの山・裾の重い分布 t(4) n=120": lambda: rng.standard_t(4, (120, 2)) * (0.3, 0.22),
        "1つの山・裾の重い分布 t(3) n=120": lambda: rng.standard_t(3, (120, 2)) * (0.3, 0.22),
        "1つの山・裾の重い分布 t(3) n=300": lambda: rng.standard_t(3, (300, 2)) * (0.3, 0.22),
        "2つの山 0.8 m 100+40": lambda: np.vstack(
            [rng.normal((0, 0), 0.33, (100, 2)), rng.normal((0.8, 0), 0.33, (40, 2))]
        ),
        "2つの山 1.0 m 100+40": lambda: np.vstack(
            [rng.normal((0, 0), 0.33, (100, 2)), rng.normal((1.0, 0), 0.33, (40, 2))]
        ),
        "2つの山 1.2 m 100+40": lambda: np.vstack(
            [rng.normal((0, 0), 0.35, (100, 2)), rng.normal((1.2, 0), 0.35, (40, 2))]
        ),
        "2つの山 1.2 m 100+25": lambda: np.vstack(
            [rng.normal((0, 0), 0.35, (100, 2)), rng.normal((1.2, 0), 0.35, (25, 2))]
        ),
        "2つの山 2.4 m 80+60(実寸約2 m)": lambda: np.vstack(
            [rng.normal((0, 0), 0.35, (80, 2)), rng.normal((2.4, 0.3), 0.35, (60, 2))]
        ),
        "2つの山・裾の重い分布 1.2 m": lambda: np.vstack(
            [rng.standard_t(3, (100, 2)) * 0.25, rng.standard_t(3, (40, 2)) * 0.25 + (1.2, 0)]
        ),
    }
    for name, gen in scenarios.items():
        split = 0
        for _ in range(REPS):
            xy = gen()
            split += len(split_cluster(xy, np.arange(len(xy)).astype(str), CFG)[0]) > 1
        print(f"{name:34s} 分割された割合 {split / REPS:.3f}")


if __name__ == "__main__":
    main()

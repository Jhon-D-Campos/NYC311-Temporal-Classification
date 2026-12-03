"""Compare model performance across two historical periods."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

PERIODS = {
    "enero": "2025-01-01",
    "diciembre_enero": "2024-12-01",
}

END_DATE = "2025-02-01"
RESULTS = Path("results")

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
]


def run_experiment(name, start):
    """Train and evaluate models for one period."""
    env = os.environ.copy()
    env["NYC311_START_DATE"] = start
    env["NYC311_END_DATE"] = END_DATE

    print(f"\n=== EXPERIMENTO: {name} ===", flush=True)

    subprocess.run(
        [sys.executable, "train.py"],
        env=env,
        check=True,
    )

    directory = RESULTS / f"{start}_{END_DATE}"

    result = pd.read_csv(directory / "test.csv")
    result.insert(0, "period", name)

    return result


def compare():
    """Run both experiments and compare final metrics."""
    tables = [run_experiment(name, start) for name, start in PERIODS.items()]

    comparison = pd.concat(tables, ignore_index=True)

    comparison.to_csv(
        RESULTS / "period_comparison.csv",
        index=False,
    )

    differences = pd.DataFrame(
        {
            "metric": METRICS,
            "enero": comparison.loc[0, METRICS].to_numpy(),
            "diciembre_enero": comparison.loc[1, METRICS].to_numpy(),
        }
    )

    differences["difference"] = differences["diciembre_enero"] - differences["enero"]

    differences.to_csv(
        RESULTS / "period_differences.csv",
        index=False,
    )

    print("\n=== COMPARACION FINAL ===")
    print(comparison.to_string(index=False))

    print("\n=== DIFERENCIAS ===")
    print(differences.to_string(index=False))


if __name__ == "__main__":
    compare()

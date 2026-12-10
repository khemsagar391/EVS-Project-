"""Combine final_results.csv from several seeds into mean and standard deviation."""
import argparse
import csv
from pathlib import Path

import numpy as np

METRICS = ["IoU", "F1", "patch_MAE_pp", "scene_MAE_pp"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="results/aggregate.csv")
    args = parser.parse_args()

    runs = sorted(Path(args.results).glob("seed_*/final_results.csv"))
    if not runs:
        raise FileNotFoundError(f"No seed_*/final_results.csv under {args.results}")
    by_config = {}
    for path in runs:
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                by_config.setdefault(row["config"], []).append({m: float(row[m]) for m in METRICS})

    rows = []
    for config, values in by_config.items():
        row = {"config": config, "n_seeds": len(values)}
        for m in METRICS:
            arr = np.array([v[m] for v in values])
            row[f"{m}_mean"] = float(arr.mean())
            row[f"{m}_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        rows.append(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Aggregated {len(runs)} runs into {out}")


if __name__ == "__main__":
    main()

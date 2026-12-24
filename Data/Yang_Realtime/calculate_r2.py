import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "data"
MODELS = {
    "Function": "predicted_function_mm",
    "MLP 5f": "predicted_mlp_mm",
    "LSTM Full": "predicted_lstm_mm",
}

def main():
    results = []
    skipped = []
    for path in sorted(ROOT.glob("*/trial_*/predictions.csv")):
        samples = []
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("common_valid", "").lower() != "true":
                    continue
                try:
                    values = [float(row["finger_width_mm"])] + [
                        float(row[column]) for column in MODELS.values()
                    ]
                except (ValueError, TypeError, KeyError):
                    continue
                if all(math.isfinite(value) for value in values):
                    samples.append(values)
        if len(samples) < 2:
            skipped.append(str(path))
            continue
        mean = sum(row[0] for row in samples) / len(samples)
        sst = sum((row[0] - mean) ** 2 for row in samples)
        if sst == 0:
            skipped.append(str(path))
            continue
        for index, model in enumerate(MODELS, 1):
            r2 = 1 - sum((row[0] - row[index]) ** 2 for row in samples) / sst
            results.append({
                "Group": path.parent.parent.name, "Trial": path.parent.name,
                "Model": model, "Frames": len(samples), "R2": r2,
            })
    results.sort(key=lambda row: row["R2"], reverse=True)
    with (ROOT / "r2_ranking.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Rank", "Group", "Trial", "Model", "Frames", "R2"])
        writer.writeheader()
        writer.writerows({"Rank": rank, **row} for rank, row in enumerate(results, 1))
    groups = defaultdict(list)
    for row in results:
        groups[row["Group"], row["Model"]].append(row["R2"])
    summary = [
        {"Group": group, "Model": model, "Trials": len(values), "MeanR2": sum(values) / len(values)}
        for (group, model), values in groups.items()
    ]
    summary.sort(key=lambda row: (row["Group"], -row["MeanR2"]))
    with (ROOT / "r2_group_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Group", "Model", "Trials", "MeanR2"])
        writer.writeheader()
        writer.writerows(summary)
    print(f"{len(results)} model results; {len(skipped)} skipped trials")
    for row in summary:
        print(row["Group"], row["Model"], row["Trials"], f'{row["MeanR2"]:.6f}')
    for row in results[:3]:
        print(row["Group"], row["Trial"], row["Model"], f'{row["R2"]:.6f}')

if __name__ == "__main__":
    main()

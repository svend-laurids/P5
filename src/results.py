import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from utility import dir_root, write_json


def read_json(path: Path):
    return json.loads(path.read_text())


def run_complete(folder: Path) -> bool:

    return (
        (folder / "fit_done").exists()
        and (folder / "test_done").exists()
    )


def collect_run(folder: Path) -> dict:

    config = read_json(folder / "config.json")
    model = read_json(folder / "model.json")
    train = read_json(folder / "train.json")
    val = read_json(folder / "val.json")
    test = read_json(folder / "test.json")

    epochs = sorted(train.keys() & val.keys(), key=int)

    valid_epochs = [
        epoch for epoch in epochs
        if math.isfinite(val[epoch]["val_loss"])
    ]

    if not valid_epochs:
        raise ValueError(f"No valid epochs: {folder}")

    best_epoch = min(
        valid_epochs,
        key=lambda epoch: val[epoch]["val_loss"]
    )

    durations = [
        train[epoch]["duration"]
        for epoch in epochs
    ]

    result = {
        "run": folder.name,
        "seed_train": config["seed_train"],
        "num_parameters": model["num_parameters"],
        "num_epochs": len(epochs),
        "best_epoch": int(best_epoch) + 1,
        "total_duration": sum(durations),
        "mean_epoch_duration": mean(durations),
        **val[best_epoch],
        **test,
    }

    if not all(
        math.isfinite(value)
        for value in result.values()
        if isinstance(value, (int, float))
    ):
        raise ValueError(f"Non-finite results: {folder}")

    return result


def summarize_runs(runs: list[dict]) -> dict:

    if not runs:
        return {}

    num_parameters = runs[0]["num_parameters"]

    if any(
        run["num_parameters"] != num_parameters
        for run in runs
    ):
        raise ValueError("Inconsistent parameter counts")

    summary = {
        "num_parameters": num_parameters,
    }

    metrics = [
        key for key in runs[0]
        if key not in {
            "run",
            "seed_train",
            "num_parameters",
        }
    ]

    for metric in metrics:

        values = [run[metric] for run in runs]

        summary[metric] = {
            "mean": mean(values),
            "std": stdev(values) if len(values) > 1 else None,
        }

    return summary


def collect_experiment(folder: Path) -> dict:

    config = read_json(folder / "config.json")

    num_runs = config["num_runs"]

    runs = []

    for i in range(num_runs):

        run_folder = folder / f"run_{i}"

        if not run_complete(run_folder):
            continue

        run_config = read_json(run_folder / "config.json")

        expected_config = config.copy()
        expected_config.pop("num_runs")
        expected_config["seed_train"] += i

        if run_config != expected_config:
            raise ValueError(
                f"Configuration mismatch: {run_folder}"
            )

        runs.append(collect_run(run_folder))

    summary = {
        "experiment": folder.name,
        "config": config,
        "num_runs": num_runs,
        "completed_runs": len(runs),
        "complete": len(runs) == num_runs,
        "statistics": summarize_runs(runs),
        "runs": runs,
    }

    write_json(folder / "summary.json", summary)

    print(
        f"{folder.name}: "
        f"{len(runs)}/{num_runs} completed runs"
    )

    return summary


def flatten_summary(summary: dict) -> dict:

    result = {
        "experiment": summary["experiment"],
        **summary["config"],
        "completed_runs": summary["completed_runs"],
        "complete": summary["complete"],
    }

    for metric, value in summary["statistics"].items():

        if isinstance(value, dict):

            result[f"{metric}_mean"] = value["mean"]
            result[f"{metric}_std"] = value["std"]

        else:

            result[metric] = value

    return result


def find_best(summaries: list[dict]) -> dict:

    complete = [
        summary
        for summary in summaries
        if summary["complete"]
    ]

    metrics = sorted({
        metric
        for summary in complete
        for metric in summary["statistics"]
        if metric.startswith(("val_", "test_"))
    })

    best = {}

    for metric in metrics:

        candidates = [
            summary
            for summary in complete
            if metric in summary["statistics"]
        ]

        winner = min(
            candidates,
            key=lambda summary:
                summary["statistics"][metric]["mean"]
        )

        best[metric] = {
            "experiment": winner["experiment"],
            **winner["statistics"][metric],
        }

    return best

def save_csv(path: Path, rows: list[dict]):

    if not rows:
        path.unlink(missing_ok=True)
        return

    fields = list(dict.fromkeys(
        key
        for row in rows
        for key in row
    ))

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(rows)


def collect_grid(folder: Path):

    experiments = sorted(
        path
        for path in folder.iterdir()
        if path.is_dir()
        and (path / "config.json").is_file()
    )

    summaries = [
        collect_experiment(experiment)
        for experiment in experiments
    ]

    rows = [
        flatten_summary(summary)
        for summary in summaries
    ]

    save_csv(folder / "results.csv", rows)

    best = find_best(summaries)

    write_json(folder / "best.json", best)

    print(f"\nConfigurations: {len(summaries)}")

    print(
        "Completed configurations:",
        sum(summary["complete"] for summary in summaries)
    )

    print(
        "Completed runs:",
        sum(summary["completed_runs"] for summary in summaries)
    )

    print(f"\nSaved: {folder / 'results.csv'}")
    print(f"Saved: {folder / 'best.json'}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=str, required=True)
    args = parser.parse_args()

    folder = dir_root() / "experiments" / args.folder

    is_grid = (folder / "grid.json").is_file()
    is_single = (folder / "config.json").is_file()

    if is_grid and is_single:
        raise ValueError(f"Ambiguous experiment folder: {folder}")

    if is_grid:
        collect_grid(folder)

    elif is_single:
        collect_experiment(folder)

    else:
        raise ValueError(f"Invalid experiment folder: {folder}")

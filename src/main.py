import argparse
import json
from pathlib import Path

from utility import dir_root, write_json
from train import train


def run_complete(folder: Path) -> bool:

    return (
        (folder / "fit_done").exists()
        and (folder / "test_done").exists()
    )


def run_experiment(folder: Path):

    config = json.loads(
        (folder / "config.json").read_text()
    )

    num_runs = config["num_runs"]
    seed_train = config["seed_train"]

    if type(num_runs) is not int or num_runs < 1:
        raise ValueError("num_runs must be a positive integer")

    if type(seed_train) is not int or seed_train < 0:
        raise ValueError("seed_train must be a non-negative integer")

    # Prepare all run configurations
    runs = []

    for i in range(num_runs):

        run_folder = folder / f"run_{i}"

        run_config = config.copy()
        run_config.pop("num_runs")
        run_config["seed_train"] = seed_train + i

        run_folder.mkdir(exist_ok=True)

        config_path = run_folder / "config.json"

        if config_path.is_file():

            existing = json.loads(config_path.read_text())

            if existing != run_config:
                raise ValueError(
                    f"Configuration mismatch: {run_folder}"
                )

        else:

            if any(run_folder.iterdir()):
                raise ValueError(
                    f"Missing configuration: {run_folder}"
                )

            write_json(config_path, run_config)

        runs.append(run_folder)

    # Execute incomplete runs
    remaining = [
        run_folder
        for run_folder in runs
        if not run_complete(run_folder)
    ]

    print(f"\nExperiment: {folder.name}")
    print(f"Completed runs: {num_runs - len(remaining)}/{num_runs}")

    for run_folder in remaining:

        i = runs.index(run_folder)
        seed = seed_train + i

        print(
            f"\n[{i + 1}/{num_runs}] "
            f"Started: {run_folder.name} "
            f"(seed={seed})",
            flush=True,
        )

        train(run_folder)

        print(
            f"[{i + 1}/{num_runs}] "
            f"Completed: {run_folder.name}",
            flush=True,
        )

    print(f"\nExperiment completed: {folder.name}")


def run_grid(folder: Path):

    experiments = sorted(
        path
        for path in folder.iterdir()
        if path.is_dir()
        and (path / "config.json").is_file()
    )

    total = len(experiments)

    print(f"Grid: {folder.name}")
    print(f"Configurations: {total}")

    for i, experiment in enumerate(experiments, start=1):

        print(
            f"\n[{i}/{total}] Configuration: {experiment.name}",
            flush=True,
        )

        run_experiment(experiment)

    print(f"\nGrid completed: {folder.name}")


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
        run_grid(folder)

    elif is_single:
        run_experiment(folder)

    else:
        raise ValueError(f"Invalid experiment folder: {folder}")

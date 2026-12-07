import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from utility import dir_root


def read_json(path: Path):
    return json.loads(path.read_text())


def load_run(folder: Path) -> dict:

    config = read_json(folder / "config.json")
    train = read_json(folder / "train.json")
    val = read_json(folder / "val.json")

    epochs = sorted(
        train.keys() & val.keys(),
        key=int,
    )

    if not epochs:
        raise ValueError(f"No completed epochs: {folder}")

    valid_epochs = [
        epoch
        for epoch in epochs
        if np.isfinite(val[epoch]["val_loss"])
    ]

    if not valid_epochs:
        raise ValueError(f"No valid epochs: {folder}")

    best_epoch = min(
        valid_epochs,
        key=lambda epoch: val[epoch]["val_loss"],
    )

    return {
        "folder": folder,
        "seed_train": config["seed_train"],
        "epochs": epochs,
        "best_epoch": best_epoch,
        "train": train,
        "val": val,
    }


def load_runs(folder: Path) -> list[dict]:

    config = read_json(folder / "config.json")

    runs = []

    for i in range(config["num_runs"]):

        run_folder = folder / f"run_{i}"

        if not (run_folder / "fit_done").exists():
            continue

        runs.append(load_run(run_folder))

    return runs

def get_metrics(runs: list[dict]) -> list[str]:

    metrics = []

    for run in runs:

        for epoch in run["epochs"]:

            train_metrics = {
                key.removeprefix("train_")
                for key in run["train"][epoch]
                if key.startswith("train_")
            }

            val_metrics = {
                key.removeprefix("val_")
                for key in run["val"][epoch]
                if key.startswith("val_")
            }

            metrics.append(train_metrics & val_metrics)

    return sorted(set.intersection(*metrics))


def get_curve(
    run: dict,
    stage: str,
    metric: str,
    elapsed_time: bool = False,
):

    epochs = run["epochs"]

    if elapsed_time:

        x = np.array([
            run["train"][epoch]["elapsed"] / 60
            for epoch in epochs
        ])

    else:

        x = np.array([
            int(epoch) + 1
            for epoch in epochs
        ])

    y = np.array([
        run[stage][epoch][f"{stage}_{metric}"]
        for epoch in epochs
    ])

    return x, y

def plot_run(
    run: dict,
    metric: str,
    elapsed_time: bool = False,
):

    fig, ax = plt.subplots(figsize=(8, 5))

    for stage, label in [
        ("train", "Training"),
        ("val", "Validation"),
    ]:

        x, y = get_curve(
            run,
            stage,
            metric,
            elapsed_time,
        )

        ax.plot(
            x,
            y,
            label=label,
            linewidth=1.5,
        )

    best_index = run["epochs"].index(
        run["best_epoch"]
    )

    ax.axvline(
        x[best_index],
        color="gray",
        linestyle="--",
        linewidth=1,
        label="Best checkpoint",
    )

    ax.set_xlabel(
        "Elapsed time (minutes)"
        if elapsed_time
        else "Epoch"
    )

    ax.set_ylabel(
        "MSE loss"
        if metric == "loss"
        else metric.upper()
    )

    ax.set_title(
        f"Training and validation "
        f"(seed={run['seed_train']})"
    )

    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    return fig

def aggregate_curves(
    runs: list[dict],
    stage: str,
    metric: str,
    elapsed_time: bool = False,
):

    curves = [
        get_curve(run, stage, metric, elapsed_time)
        for run in runs
    ]

    if elapsed_time:

        start = max(x[0] for x, _ in curves)
        end = min(x[-1] for x, _ in curves)

        if start > end:
            raise ValueError("No common time range")

        x_common = np.linspace(start, end, 200)

        values = np.stack([
            np.interp(x_common, x, y)
            for x, y in curves
        ])

    else:

        x_common = curves[0][0]

        for x, _ in curves[1:]:

            x_common = np.intersect1d(
                x_common,
                x,
            )

        if len(x_common) == 0:
            raise ValueError("No common epochs")

        values = np.stack([
            y[np.searchsorted(x, x_common)]
            for x, y in curves
        ])

    mean = np.mean(values, axis=0)

    std = (
        np.std(values, axis=0, ddof=1)
        if len(runs) > 1
        else None
    )

    return x_common, mean, std

def plot_aggregate(
    runs: list[dict],
    metric: str,
    elapsed_time: bool = False,
):

    x, mean, std = aggregate_curves(
        runs,
        "val",
        metric,
        elapsed_time,
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    line, = ax.plot(
        x,
        mean,
        label="Mean validation",
        linewidth=1.5,
    )

    if std is not None:

        ax.fill_between(
            x,
            mean - std,
            mean + std,
            color=line.get_color(),
            alpha=0.15,
            label="±1 SD",
        )

    ax.set_xlabel(
        "Elapsed time (minutes)"
        if elapsed_time
        else "Epoch"
    )

    ax.set_ylabel(
        "Validation MSE loss"
        if metric == "loss"
        else f"Validation {metric.upper()}"
    )

    ax.set_title(
        f"Validation performance ({len(runs)} runs)"
    )

    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    return fig

def save_plot(fig, path: Path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:

        fig.savefig(
            path,
            dpi=150,
            bbox_inches="tight",
        )

        print(f"Saved: {path}")

    finally:

        plt.close(fig)


def generate_run_plots(run: dict):

    output = run["folder"] / "plots"

    for metric in get_metrics([run]):

        save_plot(
            plot_run(run, metric),
            output / f"{metric}.png",
        )

        save_plot(
            plot_run(run, metric, elapsed_time=True),
            output / f"{metric}_time.png",
        )


def generate_aggregate_plots(
    folder: Path,
    runs: list[dict],
):

    output = folder / "plots"

    for metric in get_metrics(runs):

        save_plot(
            plot_aggregate(runs, metric),
            output / f"val_{metric}.png",
        )

        try:

            fig = plot_aggregate(
                runs,
                metric,
                elapsed_time=True,
            )

        except ValueError as error:

            print(f"Skipping time plot: {error}")
            continue

        save_plot(
            fig,
            output / f"val_{metric}_time.png",
        )


def plot_experiment(folder: Path):

    runs = load_runs(folder)

    if not runs:
        print(f"No completed training runs: {folder}")
        return

    for run in runs:

        generate_run_plots(run)

    generate_aggregate_plots(folder, runs)


def plot_grid(folder: Path):

    experiments = sorted(
        path
        for path in folder.iterdir()
        if path.is_dir()
        and (path / "config.json").is_file()
    )

    for experiment in experiments:

        plot_experiment(experiment)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--folder",
        type=str,
        required=True,
    )

    args = parser.parse_args()

    folder = dir_root() / "experiments" / args.folder

    if (folder / "grid.json").is_file():

        plot_grid(folder)

    elif (folder / "config.json").is_file():

        config = read_json(folder / "config.json")

        if "num_runs" in config:

            plot_experiment(folder)

        else:

            generate_run_plots(load_run(folder))

    else:

        raise ValueError(f"Invalid folder: {folder}")

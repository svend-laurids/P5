import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_distribution(data: dict, epoch: int, statistic: str):
    fig, ax = plt.subplots(figsize=(8, 5))

    for layer, stats in data[str(epoch)].items():
        edges = np.array(stats["histogram"]["edges"])
        counts = np.array(stats["histogram"]["counts"])
        widths = np.diff(edges)
        if counts.size == 0 or counts.sum() <= 0 or np.any(widths <= 0):
            raise ValueError(f"Invalid histogram for {layer} at epoch {epoch}")
        density = counts / (counts.sum() * widths)

        ax.stairs(density, edges, label=layer, linewidth=1.5)
        ax.scatter((edges[:-1] + edges[1:]) / 2, density, s=5, color=ax.patches[-1].get_edgecolor())

    ax.set_xlabel(statistic.replace("_", " ").capitalize())
    ax.set_ylabel("Probability density")
    ax.set_title(f"{statistic.replace(chr(95), chr(32)).capitalize()} distributions — Epoch {epoch}")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_evolution(data: dict, statistic: str, log: bool = False):
    epochs = sorted(data, key=int)
    layers = sorted({name for row in data.values() for name in row})
    x = np.array([int(epoch) for epoch in epochs])

    fig, ax = plt.subplots(figsize=(8, 5))

    for layer in layers:
        mean = np.array([data[epoch].get(layer, {}).get("mean", np.nan) for epoch in epochs])
        std = np.array([data[epoch].get(layer, {}).get("std", np.nan) for epoch in epochs])

        if log:
            ax.plot(x, np.where(std > 0, std, np.nan), marker="o", label=layer)
            continue

        line, = ax.plot(x, mean, marker="o", label=layer)
        ax.fill_between(x, mean - std, mean + std,
                        color=line.get_color(), alpha=0.15)
        if len(x) == 1:
            ax.errorbar(x, mean, yerr=std, fmt="none",
                        color=line.get_color(), capsize=4)

    ax.set_xlabel("Epoch")
    if log:
        if not any(stats["std"] > 0 for row in data.values() for stats in row.values()):
            raise ValueError("Logarithmic plot requires positive standard deviations")
        ax.set_yscale("log")
        ax.set_ylabel("Standard deviation")
        ax.set_title(f"{statistic.replace('_', ' ').capitalize()} evolution (standard deviation)")
    else:
        ax.set_ylabel(statistic.replace("_", " ").capitalize())
        ax.set_title("Evolution (mean ± standard deviation)")
    ax.legend()
    fig.tight_layout()
    return fig



def plot_curves(train: dict, val: dict, test: dict, metric: str):
    fig, ax = plt.subplots(figsize=(8, 5))

    for stage, data in [("train", train), ("val", val)]:
        key = f"{stage}_{metric}"
        epochs = sorted(data, key=int)
        ax.plot([int(epoch) for epoch in epochs],
                [data[epoch][key] for epoch in epochs],
                marker="o", label="Training" if stage == "train" else "Validation")

    if f"test_{metric}" in test:
        best_epoch = min(val, key=lambda epoch: val[epoch]["val_loss"])
        ax.scatter(int(best_epoch), test[f"test_{metric}"],
                   marker="x", s=80, label="Test (best checkpoint)")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss" if metric == "loss" else metric.upper())
    ax.set_title("Training and validation curves")
    ax.legend()
    fig.tight_layout()
    return fig


def generate_plots(folder: Path):
    output = folder / "plots"
    output.mkdir(exist_ok=True)

    def save(fig, name):
        path = output / f"{name}.png"
        try:
            fig.savefig(path, dpi=150, bbox_inches="tight")
            print(f"Saved plot: {path}")
        finally:
            plt.close(fig)

    for statistic in ("activations", "weight_gradients", "backprop_gradients"):
        path = folder / f"{statistic}.json"
        if not path.is_file():
            print(f"Skipping missing file: {path.name}")
            continue
        data = {epoch: row for epoch, row in json.loads(path.read_text()).items() if row}
        if not data:
            print(f"Skipping empty file: {path.name}")
            continue

        groups = {statistic: data}
        if statistic == "weight_gradients":
            names = sorted({name for row in data.values() for name in row})
            for name in names:
                group = name.split(".messagepassing.")[-1] if ".messagepassing." in name else name
                key = f"weight_gradients_{group}"
                groups.setdefault(key, {})
                for epoch, row in data.items():
                    if name in row:
                        groups[key].setdefault(epoch, {})[name] = row[name]

        for name, measurements in groups.items():
            epochs = sorted(measurements, key=int)
            for epoch in dict.fromkeys((epochs[0], epochs[-1])):
                save(plot_distribution(measurements, int(epoch), statistic),
                     f"{name}_distribution_{epoch}")
            save(plot_evolution(measurements, statistic), f"{name}_evolution")
            if statistic != "activations":
                if any(stats["std"] > 0 for row in measurements.values() for stats in row.values()):
                    save(plot_evolution(measurements, statistic, log=True), f"{name}_evolution_log")
                else:
                    print(f"Skipping logarithmic plot for {name}: all standard deviations are zero")

    train_path = folder / "train.json"
    val_path = folder / "val.json"
    test_path = folder / "test.json"
    if not train_path.is_file() or not val_path.is_file():
        print("Skipping learning curves: missing train.json or val.json")
        return
    train = json.loads(train_path.read_text())
    val = json.loads(val_path.read_text())
    test = json.loads(test_path.read_text()) if test_path.is_file() else {}
    if not train or not val:
        print("Skipping learning curves: empty training or validation log")
        return
    metrics = set.intersection(*[{key.removeprefix("train_") for key in row if key.startswith("train_")} for row in train.values()])
    metrics &= set.intersection(*[{key.removeprefix("val_") for key in row if key.startswith("val_")} for row in val.values()])
    for metric in sorted(metrics):
        save(plot_curves(train, val, test, metric), f"curves_{metric}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=str, required=True)
    parser.add_argument("--grid", type=str, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    experiments = root / "experiments"

    if args.grid is not None:
        grid = experiments / args.grid

        if not (grid / "grid.json").is_file():
            parser.error(f"Invalid grid folder: {grid}")

        folder = grid / args.folder
    else:
        folder = experiments / args.folder

    if (folder / "grid.json").is_file():
        parser.error("Select an individual experiment using --grid GRID --folder EXPERIMENT")

    if not (folder / "config.json").is_file():
        parser.error(f"Invalid experiment folder: {folder}")

    if args.grid is None and (folder.parent / "grid.json").is_file():
        parser.error("Grid experiments require --grid GRID --folder EXPERIMENT")

    generate_plots(folder)


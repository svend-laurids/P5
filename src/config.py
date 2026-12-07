import argparse
import json
from pathlib import Path
from itertools import product

from utility import dir_root

type Value = int | float | str | bool | None

config: dict[str, Value] = {
    "learning_rate":                    0.001,
    "activation":                       "tanh",
    "max_epochs":                       200,
    "patience":                         25,
    "min_delta":                        0.0,
    "stage_type":                       "none",
    "has_dropout":                      True,
    "has_activation":                   True,
    "has_batchnorm":                    True,
    "dim_in":                           11,
    "dim_inner":                        96,
    "label_target":                     11,
    "num_runs":                         2,
    "seed_split":                       42,
    "seed_train":                       42,
    "train_ratio":                      0.8,
    "val_ratio":                        0.1,
    "standardize_labels":               True,
    "optimizer":                        "adam",
    "weight_decay":                     0.0,
    "aggregation":                      "add",
    "batch_size":                       128,
    "num_workers":                      0,
    "dropout_rate":                     0.1,
    "batchnorm_epsilon":                1e-5,
    "batchnorm_momentum":               0.1,
    "num_layers":                       3,
    "graph_pooling":                    "mean",
    "num_bases":                        None,
    "message_passing":                  "film",
    "relation_type":                    "bond_degree",
}

grid: dict[str, list[Value]] = {
    "learning_rate": [0.001, 0.0005],
    "dim_inner": [64, 128],
    "num_layers": [3,5,7]
}

def validate(is_grid: bool):
    if is_grid:
        unknown = set(grid) - set(config)

        if unknown:
            raise ValueError(f"Unknown grid parameters: {sorted(unknown)}")

        for key, values in grid.items():
            if not values:
                raise ValueError(f"Empty grid parameter: {key}")

def write_config(path: Path, params: dict):
    if path.exists():
        existing = json.loads(path.read_text())

        if existing != params:
            raise ValueError(f"Configuration mismatch: {path}")

        return

    path.write_text(json.dumps(params, indent=4))

def configure(folder: Path, is_grid: bool = False):
    validate(is_grid)

    folder.mkdir(parents=True, exist_ok=True)

    if is_grid:
        write_config(folder / "grid.json", config | grid)

        for values in product(*grid.values()):
            params = dict(zip(grid.keys(), values))

            experiment = folder / "_".join(
                f"{k}={v}" for k, v in params.items()
            )

            experiment.mkdir(parents=True, exist_ok=True)

            write_config(
                experiment / "config.json",
                config | params,
            )
    else:
        write_config(folder / "config.json", config)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=str, required=True)
    parser.add_argument("--grid", action="store_true")
    args = parser.parse_args()

    folder = dir_root() / "experiments" / args.folder

    if args.grid:
        if (folder / "config.json").exists():
            parser.error(f"Folder already contains a single experiment: {folder}")
    else:
        if (folder / "grid.json").exists():
            parser.error(f"Folder already contains a grid: {folder}")

    configure(folder, is_grid=args.grid)

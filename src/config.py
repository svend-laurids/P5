import argparse
import json
from pathlib import Path
from itertools import product

from utility import dir_root

type Value = int | float | str | bool | None

config: dict[str, Value] = {
    "learning_rate":                    0.001,
    "activation":                       "tanh",
    "max_epochs":                       2,
    "patience":                         10,
    "min_delta":                        0.0,
    "stage_type":                       "none",
    "has_dropout":                      True,
    "has_activation":                   True,
    "has_batchnorm":                    True,
    "dim_in":                           11,
    "dim_inner":                        64,
    "label_target":                     0,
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
    "has_weights_bond":                 False,
    "has_weights_atom":                 False,
    "has_weights_atom_adj":             False,
    "has_weights_degree_bucket":        False,
    "has_weights_degree_bucket_adj":    False,
    "has_weights_motif":                False,
    "has_weights_motif_adj":            False,
    "num_layers":                       4,
    "graph_pooling":                    "mean",
    "num_bases":                        4,
}

grid: dict[str, list[Value]] = {
    "basis_decomposition":          ["none", "shared", "seperate"],
}

required: set[str] = {
    "learning_rate",
    "activation",
    "max_epochs",
    "patience",
    "min_delta",
    "stage_type",
    "has_dropout",
    "has_activation",
    "has_batchnorm",
    "dim_in",
    "dim_inner",
    "label_target",
    "seed_split",
    "seed_train",
    "train_ratio",
    "val_ratio",
    "standardize_labels",
    "optimizer",
    "weight_decay",
    "aggregation",
    "batch_size",
    "num_workers",
    "dropout_rate",
    "batchnorm_epsilon",
    "batchnorm_momentum",
    "has_weights_bond",
    "has_weights_atom",
    "has_weights_atom_adj",
    "has_weights_degree_bucket",
    "has_weights_degree_bucket_adj",
    "has_weights_motif",
    "has_weights_motif_adj",
    "num_layers",
    "graph_pooling",
    "basis_decomposition",
    "num_bases",
}

def validate(is_grid: bool):
    config_keys = set(config)
    grid_keys = set(grid) if is_grid else set()

    duplicate = config_keys & grid_keys
    missing = required - (config_keys | grid_keys)
    unknown = (config_keys | grid_keys) - required

    if duplicate:
        raise ValueError(f"Duplicate parameters: {sorted(duplicate)}")

    if missing:
        raise ValueError(f"Missing parameters: {sorted(missing)}")

    if unknown:
        raise ValueError(f"Unknown parameters: {sorted(unknown)}")

    if is_grid:
        for key, values in grid.items():
            if not values:
                raise ValueError(f"Empty grid parameter: {key}")

def configure(folder: Path, is_grid: bool = False):
    validate(is_grid)

    folder.mkdir(parents=True, exist_ok=True)

    if is_grid:
        (folder / "grid.json").write_text(json.dumps(config | grid, indent=4))

        for values in product(*grid.values()):
            params = dict(zip(grid.keys(), values))

            experiment = folder / "_".join(f"{k}={v}" for k, v in params.items())

            experiment.mkdir(parents=True, exist_ok=True)

            (experiment / "config.json").write_text(json.dumps(config | params, indent=4))
    else:
        (folder / "config.json").write_text(json.dumps(config, indent=4))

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

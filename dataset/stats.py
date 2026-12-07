from pathlib import Path

import torch

from torch_geometric.data import InMemoryDataset
from torch_geometric.utils import degree, to_networkx

ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "uv.lock").is_file()
)

DATASET_PATH = ROOT / "dataset" / "data" / "qm9.pt"

def standardize_labels(dataset):
    dataset.train_label_mean = dataset._data.y.mean(dim=0)
    dataset.train_label_std = dataset._data.y.std(dim=0, unbiased=False).clamp_min(1e-8)

    dataset._data.y = (dataset._data.y - dataset.train_label_mean) / dataset.train_label_std

def relation_statistics(dataset):
    attributes = {
        "edge_type": 3,
        "edge_type_degree": 3,
        "edge_type_random": 3,
        "edge_type_bond_degree": 7,
    }

    for name, num_relations in attributes.items():
        edge_type = getattr(dataset._data, name)

        if edge_type.dtype != torch.long:
            raise ValueError(f"Invalid dtype: {name}")

        if not ((edge_type >= 0) & (edge_type < num_relations)).all():
            raise ValueError(f"Invalid relation IDs: {name}")

        counts = torch.bincount(
            edge_type,
            minlength=num_relations,
        )

        frequencies = counts.float() / counts.sum()

        print(f"\n{name}")

        for i in range(num_relations):
            print(
                f"Relation {i}: "
                f"{counts[i].item():8d} "
                f"({frequencies[i].item():.4%})"
            )

def validate_random_types(dataset):
    for i, graph in enumerate(dataset):
        degree_counts = torch.bincount(
            graph.edge_type_degree,
            minlength=3,
        )

        random_counts = torch.bincount(
            graph.edge_type_random,
            minlength=3,
        )

        if not torch.equal(degree_counts, random_counts):
            raise ValueError(
                f"Relation counts differ in graph {i}"
            )

    print("Random relation counts validated")

if __name__ == "__main__":
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Annotated QM9 dataset not found: {DATASET_PATH}"
        )

    dataset = InMemoryDataset()
    dataset.load(str(DATASET_PATH))

    relation_statistics(dataset)
    validate_random_types(dataset)

    standardize_labels(dataset)

    print(dataset.train_label_mean)
    print(dataset.train_label_std)

    print(dataset.y)

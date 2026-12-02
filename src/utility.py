from pathlib import Path
import json

import torch
from torch_geometric.data import InMemoryDataset
from torch_geometric.loader import DataLoader

def dir_root():
    return next(
        p for p in Path(__file__).resolve().parents
        if (p / "uv.lock").is_file()
    )

def dataset_load():
    dataset = InMemoryDataset()
    dataset.load(str(dir_root() / "dataset" / "data" / "qm9-annotated.pt"))
    return dataset

def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=4))
    temporary.replace(path)

def tensor_statistics(tensor, num_bins: int = 100) -> dict:
    values = tensor.detach().flatten().to(device="cpu", dtype=torch.float32)

    if values.numel() == 0:
        raise ValueError("Cannot calculate statistics of an empty tensor")

    if not torch.isfinite(values).all():
        raise ValueError("Tensor contains non-finite values")

    percentiles = torch.quantile(values, torch.tensor([0.02, 0.50, 0.98]))

    counts, edges = torch.histogram(values, bins=num_bins)

    return {
        "count": values.numel(),
        "mean": values.mean().item(),
        "std": values.std(unbiased=False).item(),
        "min": values.min().item(),
        "max": values.max().item(),
        "percentile_02": percentiles[0].item(),
        "percentile_50": percentiles[1].item(),
        "percentile_98": percentiles[2].item(),
        "histogram": {
            "edges": edges.tolist(),
            "counts": counts.to(torch.int64).tolist(),
        },
    }

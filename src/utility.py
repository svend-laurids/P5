from pathlib import Path
import json

from torch_geometric.data import InMemoryDataset

def dir_root():
    return next(
        p for p in Path(__file__).resolve().parents
        if (p / "uv.lock").is_file()
    )

def dataset_load():
    dataset = InMemoryDataset()

    dataset.load(str(dir_root() / "dataset" / "data" / "qm9.pt"))

    return dataset

def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=4))
    temporary.replace(path)

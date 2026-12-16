from pathlib import Path
from typing import override

import torch
from lightning.pytorch import LightningDataModule
from torch_geometric.loader import DataLoader

from utility import dataset_load

class DataModule(LightningDataModule):
    def __init__(self, params: dict, folder: Path):
        super().__init__()

        self.params = params
        self.folder = folder
        self.dataset = dataset_load()

        if params["label_target"] != "all":
            if type(params["label_target"]) is not int or not 0 <= params["label_target"] < 19:
                raise ValueError("label_target must be 'all' or an integer in [0, 18]")
            self.dataset._data.y = self.dataset._data.y[:, params["label_target"]:params["label_target"] + 1]
            self.dataset._data_list = None

        self.generator = torch.Generator().manual_seed(params["seed_split"])

        permutation = torch.randperm(len(self.dataset), generator=self.generator)

        if not (
            params["train_ratio"] > 0
            and params["val_ratio"] > 0
            and params["train_ratio"] + params["val_ratio"] < 1
        ):
            raise ValueError("Invalid dataset split ratios")

        train_size = 1300
        val_size = 130
        test_size = 130 

        train_end = train_size
        val_end = train_end + val_size
        test_end = val_end + test_size

        if not 0 < train_end < val_end < test_end <= len(self.dataset):
            raise ValueError("Invalid dataset split sizes")

        self.train_indices = permutation[:train_end]
        self.val_indices = permutation[train_end:val_end]
        self.test_indices = permutation[val_end:test_end]

#        train_end = int(len(self.dataset) * params["train_ratio"])
#        val_end = int(len(self.dataset) * (params["train_ratio"] + params["val_ratio"]))
#
#        if not 0 < train_end < val_end < len(self.dataset):
#            raise ValueError("Dataset splits must be nonempty")
#
#        self.train_indices = permutation[:train_end]
#        self.val_indices = permutation[train_end:val_end]
#        self.test_indices = permutation[val_end:]

        if params["standardize_labels"]:
            y = self.dataset._data.y
            train_y = y[self.train_indices]

            self.label_mean = train_y.mean(dim=0)
            self.label_std = train_y.std(dim=0, unbiased=False).clamp_min(1e-8)

            self.dataset._data.y = (y - self.label_mean) / self.label_std
            self.dataset._data_list = None

            if not torch.isfinite(self.dataset._data.y).all():
                raise ValueError("Non-finite standardized labels")

        self.train_dataset = self.dataset[self.train_indices]
        self.val_dataset = self.dataset[self.val_indices]
        self.test_dataset = self.dataset[self.test_indices]

    @override
    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.params["batch_size"],
            shuffle=True,
            num_workers=self.params["num_workers"],
        )

    @override
    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.params["batch_size"],
            shuffle=False,
            num_workers=self.params["num_workers"],
        )

    @override
    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.params["batch_size"],
            shuffle=False,
            num_workers=self.params["num_workers"],
        )

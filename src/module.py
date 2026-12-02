from typing import override

import torch
from torch import nn, Tensor
from torch_geometric.data import Batch
from lightning.pytorch import LightningModule

from model import TGNN

class Module(LightningModule):
    def __init__(self, params: dict):
        super().__init__()

        self.params = params
        self.model = TGNN(params)
        self.loss_fn = nn.MSELoss()

    @override
    def forward(self, batch: Batch) -> Tensor:
        return self.model(batch)

    def step(self, batch: Batch, stage: str) -> Tensor:
        prediction = self(batch)
        target = batch.y

        loss = self.loss_fn(prediction, target)

        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, batch_size=batch.num_graphs, logger=False)

        with torch.no_grad():
            error = prediction - target

            if self.params["standardize_labels"]:
                std = self.trainer.datamodule.label_std.to(error)
                error = error * std

            mae = error.abs().mean(dim=0)

            if self.params["label_target"] == "all":
                for i, value in enumerate(mae):
                    self.log(f"{stage}_mae_{i}", value, on_step=False, on_epoch=True, batch_size=batch.num_graphs, logger=False)
            else:
                self.log(f"{stage}_mae_{self.params['label_target']}", mae[0], on_step=False, on_epoch=True, batch_size=batch.num_graphs, logger=False)

        return loss

    @override
    def training_step(self, batch: Batch, batch_idx: int) -> Tensor:
        return self.step(batch, "train")

    @override
    def validation_step(self, batch: Batch, batch_idx: int) -> Tensor:
        return self.step(batch, "val")

    @override
    def test_step(self, batch: Batch, batch_idx: int) -> Tensor:
        return self.step(batch, "test")

    @override
    def configure_optimizers(self) -> torch.optim.Optimizer:
        match self.params["optimizer"]:
            case "adam":
                return torch.optim.Adam(
                    self.parameters(),
                    lr=self.params["learning_rate"],
                    weight_decay=self.params["weight_decay"],
                )
            case "adamw":
                return torch.optim.AdamW(
                    self.parameters(),
                    lr=self.params["learning_rate"],
                    weight_decay=self.params["weight_decay"],
                )
            case "sgd":
                return torch.optim.SGD(
                    self.parameters(),
                    lr=self.params["learning_rate"],
                    weight_decay=self.params["weight_decay"],
                )
            case _:
                raise ValueError(f"Unknown optimizer: {self.params['optimizer']}")


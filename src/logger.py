import json
from pathlib import Path
from typing import override
from time import perf_counter

from lightning.pytorch import Callback, Trainer, LightningModule

from utility import write_json, tensor_statistics

class LoggerCallback(Callback):
    def __init__(self, folder: Path):
        super().__init__()
        self.folder = folder

        self.activations = {}
        self.backprop_gradients = {}
        self.hooks = []

    def gradient_hook(self, name: str):
        def hook(gradient):
            self.backprop_gradients[name] = tensor_statistics(gradient)
        return hook

    def activation_hook(self, name: str):
        def hook(module, inputs, output):
            self.activations[name] = tensor_statistics(output)
            inputs[0].register_hook(self.gradient_hook(name))
        return hook

    @override
    def on_train_batch_start(self, trainer: Trainer, pl_module: LightningModule, batch, batch_idx: int) -> None:
        if batch_idx != 0:
            return

        self.activations = {}
        self.backprop_gradients = {}

        for i, layer in enumerate(pl_module.model.mpnn.layers):
            hook = layer.activation.register_forward_hook(self.activation_hook(f"layer_{i}"))

            self.hooks.append(hook)

    @override
    def on_train_batch_end(self, trainer: Trainer, pl_module: LightningModule, outputs, batch, batch_idx: int) -> None:
        if batch_idx != 0:
            return

        # Activations
        for hook in self.hooks:
            hook.remove()

        self.hooks.clear()

        path = self.folder / "activations.json"

        data = json.loads(path.read_text()) if path.exists() else {}

        data[str(trainer.current_epoch)] = self.activations

        write_json(path, data)

        # Weight gradients
        self.weight_gradients = {}

        for name, parameter in pl_module.named_parameters():
            if parameter.grad is not None:
                self.weight_gradients[name] = tensor_statistics(parameter.grad)

        path = self.folder / "weight_gradients.json"

        data = json.loads(path.read_text()) if path.exists() else {}

        data[str(trainer.current_epoch)] = self.weight_gradients

        write_json(path, data)

        # Back-propagated gradients
        path = self.folder / "backprop_gradients.json"

        data = json.loads(path.read_text()) if path.exists() else {}

        data[str(trainer.current_epoch)] = self.backprop_gradients

        write_json(path, data)

    @override
    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        path = self.folder / "model.json"

        data = {
            "num_parameters": sum(p.numel() for p in pl_module.parameters() if p.requires_grad)
        }

        write_json(path, data)

    @override
    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.epoch_start = perf_counter()

    @override
    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        path = self.folder / "train.json"

        data = json.loads(path.read_text()) if path.exists() else {}

        data[str(trainer.current_epoch)] = {
            name: value.item()
            for name, value in trainer.callback_metrics.items()
            if name.startswith("train_")
        }

        data[str(trainer.current_epoch)]["duration"] = (
            perf_counter() - self.epoch_start
        )

        write_json(path, data)

    @override
    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if trainer.sanity_checking:
            return

        path = self.folder / "val.json"

        data = json.loads(path.read_text()) if path.exists() else {}

        data[str(trainer.current_epoch)] = {
            name: value.item()
            for name, value in trainer.callback_metrics.items()
            if name.startswith("val_")
        }

        write_json(path, data)

    @override
    def on_test_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        path = self.folder / "test.json"

        data = {
            name: value.item()
            for name, value in trainer.callback_metrics.items()
            if name.startswith("test_")
        }

        write_json(path, data)

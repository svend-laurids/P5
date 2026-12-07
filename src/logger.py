import json
import math

from pathlib import Path
from typing import override
from time import perf_counter
from datetime import timedelta
from statistics import mean

from lightning.pytorch import Callback, Trainer, LightningModule
from lightning.pytorch.callbacks import EarlyStopping

from utility import write_json

REPORT_INTERVAL = 5
ETA_WINDOW = 5

def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def format_duration(seconds: float) -> str:
    return str(timedelta(seconds=round(max(0, seconds))))


def get_metrics(trainer: Trainer, prefix: str) -> dict:
    return {
        name: value.item()
        for name, value in trainer.callback_metrics.items()
        if name.startswith(prefix)
    }


class LoggerCallback(Callback):
    def __init__(self, folder: Path):
        super().__init__()

        self.folder = folder

        self.train_data = {}
        self.val_data = {}

        self.epoch_start = None

    @override
    def on_train_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        params = pl_module.params

        # Recover completed epochs when resuming.
        # Discard entries beyond the restored checkpoint.
        self.train_data = {
            epoch: row
            for epoch, row in read_json(self.folder / "train.json").items()
            if int(epoch) < trainer.current_epoch
        }

        self.val_data = {
            epoch: row
            for epoch, row in read_json(self.folder / "val.json").items()
            if int(epoch) < trainer.current_epoch
        }

        write_json(self.folder / "train.json", self.train_data)
        write_json(self.folder / "val.json", self.val_data)

        num_parameters = sum(
            p.numel()
            for p in pl_module.parameters()
            if p.requires_grad
        )

        write_json(
            self.folder / "model.json",
            {"num_parameters": num_parameters},
        )

        print(
            f"\nTraining: {params['message_passing']} | "
            f"{params['relation_type']} | "
            f"target={params['label_target']} | "
            f"seed={params['seed_train']}",
            flush=True,
        )

        print(
            f"Parameters: {num_parameters:,} | "
            f"Max epochs: {trainer.max_epochs} | "
            f"Patience: {params['patience']}",
            flush=True,
        )

        if trainer.current_epoch > 0:
            print(
                f"Resuming after {trainer.current_epoch} epochs",
                flush=True,
            )

    @override
    def on_train_epoch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        self.epoch_start = perf_counter()

    @override
    def on_validation_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        if trainer.sanity_checking:
            return

        epoch = str(trainer.current_epoch)

        self.val_data[epoch] = get_metrics(trainer, "val_")

        write_json(self.folder / "val.json", self.val_data)

    @override
    def on_train_epoch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        duration = perf_counter() - self.epoch_start

        epoch = str(trainer.current_epoch)
        completed = trainer.current_epoch + 1

        self.train_data[epoch] = {
            **get_metrics(trainer, "train_"),
            "duration": duration,
        }

        elapsed = sum(
            row["duration"]
            for row in self.train_data.values()
        )

        self.train_data[epoch]["elapsed"] = elapsed

        write_json(self.folder / "train.json", self.train_data)

        # Determine whether validation loss has improved.
        val_metrics = self.val_data[epoch]
        val_loss = val_metrics["val_loss"]

        previous_losses = [
            row["val_loss"]
            for key, row in self.val_data.items()
            if int(key) < trainer.current_epoch
            and math.isfinite(row["val_loss"])
        ]

        improved = (
            math.isfinite(val_loss)
            and val_loss < min(previous_losses, default=math.inf)
        )

        # Print on improvement, periodically, or when stopping.
        if not (
            improved
            or completed == 1
            or completed % REPORT_INTERVAL == 0
            or completed == trainer.max_epochs
            or trainer.should_stop
        ):
            return

        # Rolling average of recent epoch durations.
        recent_epochs = sorted(
            self.train_data,
            key=int,
        )[-ETA_WINDOW:]

        average_duration = mean(
            self.train_data[key]["duration"]
            for key in recent_epochs
        )

        remaining_epochs = max(
            0, trainer.max_epochs - completed
        )

        eta_max = remaining_epochs * average_duration

        # Read the actual Lightning early stopping state.
        early_stopping = next(
            (
                callback
                for callback in trainer.callbacks
                if isinstance(callback, EarlyStopping)
                and callback.monitor == "val_loss"
            ),
            None,
        )

        status = [
            f"[{self.folder.name}]",
            f"Epoch {completed}/{trainer.max_epochs}",
            f"val_loss={val_loss:.6g}",
        ]

        status.extend(
            f"{name}={value:.6g}"
            for name, value in val_metrics.items()
            if name.startswith("val_mae")
        )

        if improved:
            status.append("BEST")

        status.extend([
            f"epoch={format_duration(duration)}",
            f"elapsed={format_duration(elapsed)}",
            f"ETA max={format_duration(eta_max)}",
        ])

        if early_stopping is not None:
            patience = early_stopping.patience
            waiting = early_stopping.wait_count

            remaining_patience = max(0, patience - waiting)

            eta_no_improvement = (
                min(remaining_epochs, remaining_patience)
                * average_duration
            )

            status.extend([
                f"patience={waiting}/{patience}",
                f"ETA no improvement="
                f"{format_duration(eta_no_improvement)}",
            ])

        print(" | ".join(status), flush=True)

    @override
    def on_train_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        elapsed = sum(
            row["duration"]
            for row in self.train_data.values()
        )

        valid_epochs = {
            epoch: row
            for epoch, row in self.val_data.items()
            if math.isfinite(row["val_loss"])
        }

        print("\nTraining finished", flush=True)

        print(
            f"Epochs: {len(self.train_data)}/{trainer.max_epochs} | "
            f"Duration: {format_duration(elapsed)}",
            flush=True,
        )

        if valid_epochs:
            best_epoch = min(
                valid_epochs,
                key=lambda epoch: valid_epochs[epoch]["val_loss"],
            )

            best_metrics = valid_epochs[best_epoch]

            print(
                f"Best epoch: {int(best_epoch) + 1} | "
                + " | ".join(
                    f"{name}={value:.6g}"
                    for name, value in best_metrics.items()
                ),
                flush=True,
            )

    @override
    def on_test_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        print("\nTesting best checkpoint...", flush=True)

    @override
    def on_test_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        data = get_metrics(trainer, "test_")

        write_json(self.folder / "test.json", data)

        print(
            "Test results | "
            + " | ".join(
                f"{name}={value:.6g}"
                for name, value in data.items()
            ),
            flush=True,
        )

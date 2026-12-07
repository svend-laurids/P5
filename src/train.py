import argparse
import json
from pathlib import Path

from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping

from logger import LoggerCallback
from module import Module
from datamodule import DataModule 

def train(folder: Path):
    params = json.loads((folder / "config.json").read_text())

    ckpt_last = folder / "last.ckpt"
    ckpt_best = folder / "best.ckpt"

    marker_fit_done = folder / "fit_done"
    marker_test_done = folder / "test_done"

    if marker_fit_done.exists() and marker_test_done.exists():
        return

    seed_everything(params["seed_train"], workers=True)

    callbacks = []

    callbacks.append(
        ModelCheckpoint(
            dirpath=folder,
            filename="best",
            monitor="val_loss",
            mode="min",
            save_last=True,
            save_top_k=1,
            save_weights_only=False,
            every_n_epochs=1,
            enable_version_counter=False,
        )
    )

    callbacks.append(
        EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=params["patience"],
            min_delta=params["min_delta"],
            check_on_train_epoch_end=True,
        )
    )

    callbacks.append(LoggerCallback(folder))

    trainer = Trainer(
        max_epochs=params["max_epochs"],
        callbacks=callbacks,
        default_root_dir=folder,
        accelerator="auto",
        devices=1,
        deterministic=True,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        check_val_every_n_epoch=1,
        val_check_interval=1.0,
    )

    datamodule = DataModule(params, folder)
    module = Module(params)

    if not marker_fit_done.exists():
        trainer.fit(
            module,
            datamodule=datamodule,
            ckpt_path=ckpt_last if ckpt_last.is_file() else None,
        )

        if trainer.interrupted:
            raise SystemExit(1)

        marker_fit_done.touch()

    if not marker_test_done.exists():
        trainer.test(
            module,
            datamodule=datamodule,
            ckpt_path=ckpt_best,
            verbose=False,
        )

        if trainer.interrupted:
            raise SystemExit(1)

        marker_test_done.touch()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()

    folder = args.folder.resolve()

    if not folder.is_dir():
        parser.error(f"Invalid directory: {folder}")

    train(folder)

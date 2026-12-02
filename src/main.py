from pathlib import Path
import argparse
import sys
import time
import subprocess

from collections import deque
from utility import dir_root
from train import train

def run(folder: Path, num_workers: int = 2):
    if num_workers < 1:
        raise ValueError("Number of workers must be positive")

    pending = deque(
        sorted(
            path for path in folder.iterdir()
            if path.is_dir()
            and (path / "config.json").is_file()
            and not (
                (path / "fit_done").exists()
                and (path / "test_done").exists()
            )
        )
    )

    running = {}

    while pending or running:

        while pending and len(running) < num_workers:
            folder = pending.popleft()

            command = [
                sys.executable,
                "-u",
                str(dir_root() / "src" / "train.py"),
                "--folder",
                str(folder),
            ]
    
            process = subprocess.Popen(command)

            running[process] = folder
            print(f"Started: {folder.name}")

        for process, folder in list(running.items()):
            returncode = process.poll()

            if returncode is None:
                continue

            if returncode == 0:
                print(f"Completed: {folder.name}")
            else:
                print(f"Failed: {folder.name}")

            del running[process]

        time.sleep(0.5)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=str, required=True)
    parser.add_argument("--num_workers", type=int, default=None)
    args = parser.parse_args()

    folder = dir_root() / "experiments" / args.folder

    is_grid = (folder / "grid.json").is_file()
    is_single = (folder / "config.json").is_file()

    if is_grid and is_single:
        raise ValueError(f"Ambiguous experiment folder: {folder}")

    if is_grid:
        num_workers = args.num_workers if args.num_workers is not None else 2
        run(folder, num_workers)
    elif is_single:
        if args.num_workers is not None:
            parser.error("--num_workers is only supported for grids")

        train(folder)
    else:
        raise ValueError(f"Invalid experiment folder: {folder}")

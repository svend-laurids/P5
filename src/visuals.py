import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

folder = Path("experiments/single")

data = json.loads((folder / "activations.json").read_text())

epoch = 0

fig, ax = plt.subplots(figsize=(8, 5))

for layer, stats in data[str(epoch)].items():
    edges = np.array(stats["histogram"]["edges"])
    counts = np.array(stats["histogram"]["counts"])

    density = counts / (counts.sum() * np.diff(edges))

    ax.stairs(density, edges, label=layer)

ax.set_xlabel("Activation value")
ax.set_ylabel("Probability density")
ax.set_title(f"Activation distributions — Epoch {epoch}")
ax.legend()

fig.tight_layout()
plt.show()

import torch
from torch_geometric.datasets import QM9
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.loader import set_dataset_attr
from torch_geometric.graphgym.register import register_loader

def add_types(data):
    data.node_type = data.x[:, :5].argmax(-1)     # atom type
    data.edge_type = data.edge_attr.argmax(-1)    # bond type
    return data

@register_loader('qm9_typed')
def load_qm9(format, name, dataset_dir):
    if format != 'PyG' or name != 'QM9':
        return None

    dataset = QM9(f'{dataset_dir}/{name}', transform=add_types)

    # keep one target, standardised
    target = cfg.qm9.target
    targetValue = dataset._data.y[:, target:target + 1]
    dataset._data.y = (targetValue - targetValue.mean()) / targetValue.std()

    if cfg.qm9.subset > 0:                        # debugging only
        dataset = dataset[:cfg.qm9.subset]

    # fixed random split, independent of the run seed,
    # so every weight-sharing mode sees the same train/val/test molecules
    totalMolecules = len(dataset)
    perm = torch.randperm(totalMolecules, generator=torch.Generator().manual_seed(0))
    totalMolecules_train = int(cfg.dataset.split[0] * totalMolecules)
    totalMolecules_val = int(cfg.dataset.split[1] * totalMolecules)
    splits = {
        'train_graph_index': perm[:totalMolecules_train],
        'val_graph_index': perm[totalMolecules_train:totalMolecules_train + totalMolecules_val],
        'test_graph_index': perm[totalMolecules_train + totalMolecules_val:],
    }
    for key, idx in splits.items():
        set_dataset_attr(dataset, key, idx, len(idx))

    return dataset
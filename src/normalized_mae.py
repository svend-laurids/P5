import csv
import json
import math
from collections import defaultdict
from statistics import mean, stdev

import torch
from utility import dataset_load, dir_root


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = dir_root() / 'experiments'
    dataset = dataset_load()
    y = dataset._data.y
    groups = defaultdict(dict)
    details = []
    split_seed = None
    label_std = None

    for path in sorted(root.glob('*/best.json')):
        target_text, sep, remainder = path.parent.name.partition('_')
        model, sep2, relation = remainder.partition('_')
        if not target_text.isdigit() or not sep or not sep2:
            continue
        target = int(target_text)
        best = json.loads(path.read_text())
        if not best:
            raise ValueError(f'Empty results: {path}')
        winner = best['val_loss']['experiment']
        if any(v['experiment'] != winner for v in best.values()):
            raise ValueError(f'Mixed winners: {path}')
        config = json.loads((path.parent / winner / 'config.json').read_text())
        if config['label_target'] != target:
            raise ValueError(f'Target mismatch: {path}')
        seed = config['seed_split']
        if split_seed is None:
            split_seed = seed
            if len(dataset) < 1560:
                raise ValueError('Dataset too small for original split')
            indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:1300]
            label_std = y[indices].std(dim=0, unbiased=False)
        elif seed != split_seed:
            raise ValueError(f'Different training split: {path}')
        sigma = float(label_std[target])
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError(f'Invalid target standard deviation: {target}: {sigma}')
        metric = best[f'test_mae_{target}']
        mae = float(metric['mean'])
        if not math.isfinite(mae) or mae < 0:
            raise ValueError(f'Invalid MAE: {path}')
        normalized = mae / sigma
        groups[model, relation][target] = normalized
        details.append(dict(model=model, relation_type=relation, target=target,
                            train_label_std=sigma, test_mae_mean=mae,
                            test_mae_std=metric['std'], normalized_mae=normalized,
                            normalized_mae_seed_std=None if metric['std'] is None else float(metric['std']) / sigma))

    if not groups:
        raise ValueError('No matching experiment results found')
    targets = set().union(*(set(g) for g in groups.values()))
    summary = []
    for (model, relation), values in sorted(groups.items()):
        if set(values) != targets:
            raise ValueError(f'Missing targets for {model}/{relation}: {sorted(targets - set(values))}')
        summary.append(dict(model=model, relation_type=relation, num_targets=len(values),
                            normalized_mae_mean=mean(values.values()),
                            normalized_mae_std=stdev(values.values()) if len(values) > 1 else None))
    summary.sort(key=lambda row: row['normalized_mae_mean'])
    write_csv(root / 'training_label_std.csv', [dict(target=t, train_label_std=float(s)) for t, s in enumerate(label_std)])
    write_csv(root / 'normalized_mae_targets.csv', details)
    write_csv(root / 'normalized_mae_summary.csv', summary)
    for row in summary:
        print(row)
    print(f'Training split seed: {split_seed}; evaluated targets: {sorted(targets)}')


if __name__ == '__main__':
    main()

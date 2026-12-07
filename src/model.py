from typing import override

import torch
from torch import nn, Tensor
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool, global_add_pool

from messagepassing import TMessagePassing


class TLayer(nn.Module):
    def __init__(self, params: dict, dim_in: int, dim_out: int):
        super().__init__()

        self.messagepassing = TMessagePassing(params, dim_in, dim_out)

        if params["has_batchnorm"]:
            self.batchnorm = nn.BatchNorm1d(
                dim_out,
                eps=params["batchnorm_epsilon"],
                momentum=params["batchnorm_momentum"],
            )
        else:
            self.batchnorm = nn.Identity()

        if params["has_activation"]:
            match params["activation"]:
                case "relu":
                    self.activation = nn.ReLU()
                case "leaky_relu":
                    self.activation = nn.LeakyReLU()
                case "gelu":
                    self.activation = nn.GELU()
                case "elu":
                    self.activation = nn.ELU()
                case "tanh":
                    self.activation = nn.Tanh()
                case _:
                    raise ValueError(f"Unknown activation: {params['activation']}")
        else:
            self.activation = nn.Identity()

        if params["has_dropout"]:
            self.dropout = nn.Dropout(p=params["dropout_rate"])
        else:
            self.dropout = nn.Identity()

    @override
    def forward(self, batch: Batch) -> Batch:
        batch.x = self.dropout(batch.x)
        batch.x = self.messagepassing(batch)
        batch.x = self.batchnorm(batch.x)
        batch.x = self.activation(batch.x)

        return batch


class TMPNN(nn.Module):
    def __init__(self, params: dict):
        super().__init__()
        self.params = params

        if params["stage_type"] not in {"none", "skipsum", "skipconcat"}:
            raise ValueError(f"Unknown stage type: {params['stage_type']}")

        if params["num_layers"] < 1:
            raise ValueError("num_layers must be positive")

        if params["stage_type"] == "skipsum" and params["dim_in"] != params["dim_inner"]:
            self.skip_projection = nn.Parameter(torch.empty(params["dim_in"], params["dim_inner"]))

        self.layers = nn.ModuleList()

        for i in range(params["num_layers"]):
            if params["stage_type"] == "skipconcat":
                layer_dim_in = params["dim_in"] + i * params["dim_inner"]
            else:
                layer_dim_in = params["dim_in"] if i == 0 else params["dim_inner"]

            self.layers.append(TLayer(params, layer_dim_in, params["dim_inner"]))

        self.reset_parameters()

    @override
    def forward(self, batch: Batch) -> Batch:
        for i, layer in enumerate(self.layers):
            x = batch.x
            batch = layer(batch)

            if self.params["stage_type"] == "skipsum":
                if x.size(1) != batch.x.size(1):
                    x = x @ self.skip_projection

                batch.x = x + batch.x

            elif self.params["stage_type"] == "skipconcat":
                if i < self.params["num_layers"] - 1:
                    batch.x = torch.cat([x, batch.x], dim=1)

        return batch

    def reset_parameters(self):
        for parameter in self.parameters(recurse=False):
            nn.init.xavier_uniform_(parameter)


class TGNN(nn.Module):
    def __init__(self, params: dict):
        super().__init__()
        self.params = params

        if params["label_target"] == "all":
            dim_out = 19
        else:
            dim_out = 1

        self.mpnn = TMPNN(params)
        self.readout = nn.Linear(params["dim_inner"], dim_out)

        self.reset_parameters()

    @override
    def forward(self, batch: Batch) -> Tensor:
        batch = self.mpnn(batch)

        match self.params["graph_pooling"]:
            case "mean":
                x = global_mean_pool(batch.x, batch.batch)
            case "add":
                x = global_add_pool(batch.x, batch.batch)
            case _:
                raise ValueError(f"Unknown pooling: {self.params['graph_pooling']}")

        return self.readout(x)

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

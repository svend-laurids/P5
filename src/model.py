from typing import override

import torch
from torch import nn, Tensor
from torch_geometric.data import Data, Batch
from torch_geometric.nn import MessagePassing, global_mean_pool, global_add_pool

class TMessagePassing(MessagePassing):
    def __init__(self, params: dict, dim_in: int, dim_out: int):
        super().__init__(aggr=params["aggregation"], node_dim=0)
        self.params = params

        self.loop = nn.Parameter(torch.empty(dim_in, dim_out))
        self.weights = nn.Parameter(torch.empty(dim_in, dim_out))

        families = {
            "weights_bond": 4,
            "weights_atom": 5,
            "weights_atom_adj": 5,
            "weights_degree_bucket": 5,
            "weights_degree_bucket_adj": 5,
            "weights_motif": 11,
            "weights_motif_adj": 11,
        }

        self.families = {
            name: count
            for name, count in families.items()
            if params[f"has_{name}"]
        }

        match params["basis_decomposition"]:
            case "none":
                for name, count in self.families.items():
                    self.register_parameter(name, nn.Parameter(torch.empty(count, dim_in, dim_out)))

            case "shared":
                self.bases = nn.Parameter(torch.empty(params["num_bases"], dim_in, dim_out))
                for name, count in self.families.items():
                    self.register_parameter(f"coefficients_{name}", nn.Parameter(torch.empty(count, params["num_bases"])))

            case "separate":
                for name, count in self.families.items():
                    self.register_parameter(f"bases_{name}", nn.Parameter(torch.empty(params["num_bases"], dim_in, dim_out)))
                    self.register_parameter(f"coefficients_{name}", nn.Parameter(torch.empty(count, params["num_bases"])))

            case _:
                raise ValueError(f"Unknown basis decomposition: {params['basis_decomposition']}")

#        if params["has_weights_bond"]:
#            self.weights_bond = nn.Parameter(torch.empty(4, dim_in, dim_out))
#
#        if params["has_weights_atom"]:
#            self.weights_atom = nn.Parameter(torch.empty(5, dim_in, dim_out))
#
#        if params["has_weights_atom_adj"]:
#            self.weights_atom_adj = nn.Parameter(torch.empty(5, dim_in, dim_out))
#
#        if params["has_weights_degree_bucket"]:
#            self.weights_degree_bucket = nn.Parameter(torch.empty(5, dim_in, dim_out))
#
#        if params["has_weights_degree_bucket_adj"]:
#            self.weights_degree_bucket_adj = nn.Parameter(torch.empty(5, dim_in, dim_out))
#
#        if params["has_weights_motif"]:
#            self.weights_motif = nn.Parameter(torch.empty(11, dim_in, dim_out))
#
#        if params["has_weights_motif_adj"]:
#            self.weights_motif_adj = nn.Parameter(torch.empty(11, dim_in, dim_out))
#
        self.reset_parameters()
         
    @override
    def reset_parameters(self):
        super().reset_parameters()

        for name, parameter in self.named_parameters(recurse=False):
            if name.startswith("coefficients_"):
                nn.init.normal_(parameter, mean=0.0, std=self.params["num_bases"] ** -0.5)

            elif parameter.ndim == 2:
                nn.init.xavier_uniform_(parameter)

            elif parameter.ndim == 3:
                for matrix in parameter:
                    nn.init.xavier_uniform_(matrix)

    def get_weights(self, name: str) -> Tensor:
        match self.params["basis_decomposition"]:
            case "none":
                return getattr(self, name)

            case "shared":
                bases = self.bases

            case "separate":
                bases = getattr(self, f"bases_{name}")

            case _:
                raise ValueError(f"Unknown basis decomposition: " f"{self.params['basis_decomposition']}")

        coefficients = getattr(self, f"coefficients_{name}")

        return torch.einsum("rb,bio->rio", coefficients, bases)

    @override
    def forward(self, graph: Data) -> Tensor:
        messages = self.propagate(
            graph.edge_index,
            x=graph.x,
            edge_type=graph.edge_type,
            node_type=graph.node_type,
            node_degree=graph.degrees,
            node_graphlet4=graph.graphlet4,
        )

        loop = graph.x @ self.loop

        return loop + messages

    @override
    def message(self, x_j, edge_type, node_type_i, node_type_j, node_degree_i, node_degree_j, node_graphlet4_i, node_graphlet4_j) -> Tensor:
        messages = x_j @ self.weights

        if self.params["has_weights_bond"]:
            weights = self.get_weights("weights_bond")
            messages += torch.bmm(x_j.unsqueeze(1), weights[edge_type]).squeeze(1)

        if self.params["has_weights_atom"]:
            weights = self.get_weights("weights_atom")
            messages += torch.bmm(x_j.unsqueeze(1), weights[node_type_i]).squeeze(1)

        if self.params["has_weights_atom_adj"]:
            weights = self.get_weights("weights_atom_adj")
            messages += torch.bmm(x_j.unsqueeze(1), weights[node_type_j]).squeeze(1)

        if self.params["has_weights_degree_bucket"]:
            weights = self.get_weights("weights_degree_bucket")
            messages += torch.bmm(x_j.unsqueeze(1), weights[node_degree_i.long() - 1]).squeeze(1)

        if self.params["has_weights_degree_bucket_adj"]:
            weights = self.get_weights("weights_degree_bucket_adj")
            messages += torch.bmm(x_j.unsqueeze(1), weights[node_degree_j.long() - 1]).squeeze(1)

        if self.params["has_weights_motif"]:
            weights = self.get_weights("weights_motif")
            for i in range(11):
                mask = node_graphlet4_i[:, i + 4] > 0
                messages[mask] += x_j[mask] @ weights[i]

        if self.params["has_weights_motif_adj"]:
            weights = self.get_weights("weights_motif_adj")
            for i in range(11):
                mask = node_graphlet4_j[:, i + 4] > 0
                messages[mask] += x_j[mask] @ weights[i]

        return messages

class TLayer(nn.Module):
    def __init__(self, params: dict, dim_in: int, dim_out: int):
        super().__init__()

        self.messagepassing = TMessagePassing(params, dim_in, dim_out)

        if params["has_batchnorm"]:
            self.batchnorm = nn.BatchNorm1d(dim_out, eps=params["batchnorm_epsilon"], momentum=params["batchnorm_momentum"])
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
        batch.x = self.messagepassing(batch)
        batch.x = self.batchnorm(batch.x)
        batch.x = self.activation(batch.x)
        batch.x = self.dropout(batch.x)

        return batch

class TMPNN(nn.Module):
    def __init__(self, params: dict):
        super().__init__()
        self.params = params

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


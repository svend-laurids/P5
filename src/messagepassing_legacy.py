from typing import override

import torch
from torch import nn, Tensor
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing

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

        if params["basis_decomposition"] != "none" and params["num_bases"] < 1:
            raise ValueError("num_bases must be positive")

        match params["basis_decomposition"]:
            case "none":
                for name, count in self.families.items():
                    self.register_parameter(name, nn.Parameter(torch.empty(count, dim_in, dim_out)))

            case "shared":
                if self.families:
                    self.bases = nn.Parameter(torch.empty(params["num_bases"], dim_in, dim_out))
                    for name, count in self.families.items():
                        self.register_parameter(f"coefficients_{name}", nn.Parameter(torch.empty(count, params["num_bases"])))

            case "separate":
                for name, count in self.families.items():
                    self.register_parameter(f"bases_{name}", nn.Parameter(torch.empty(params["num_bases"], dim_in, dim_out)))
                    self.register_parameter(f"coefficients_{name}", nn.Parameter(torch.empty(count, params["num_bases"])))

            case _:
                raise ValueError(f"Unknown basis decomposition: {params['basis_decomposition']}")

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


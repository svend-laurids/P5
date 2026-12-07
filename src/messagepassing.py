from typing import override

import torch
from torch import nn, Tensor
from torch_geometric.data import Data
from torch_geometric.nn import RGCNConv, RGATConv, FiLMConv
from basis_film import BasisFiLMConv

RELATIONS = {
    "none":        (None, 1),
    "bond":        ("edge_type", 3),
    "degree":      ("edge_type_degree", 3),
    "random":      ("edge_type_random", 3),
    "bond_degree": ("edge_type_bond_degree", 7),
}

class TMessagePassing(nn.Module):
    def __init__(self, params: dict, dim_in: int, dim_out: int):
        super().__init__()

        relation_type = params["relation_type"]

        if relation_type not in RELATIONS:
            raise ValueError(f"Unknown relation type: {relation_type}")

        self.edge_attr, self.num_relations = RELATIONS[relation_type]

        num_bases = params.get("num_bases", None)

        if num_bases is not None:
            if not 1 <= num_bases <= self.num_relations:
                raise ValueError("Invalid number of bases")

        match params["message_passing"]:
            case "rgcn":
                self.conv = RGCNConv(
                    in_channels=dim_in,
                    out_channels=dim_out,
                    num_relations=self.num_relations,
                    aggr=params["aggregation"],
                    num_bases=num_bases,
                )

            case "rgat":
                self.conv = RGATConv(
                    in_channels=dim_in,
                    out_channels=dim_out,
                    num_relations=self.num_relations,
                    edge_dim=None,
                    heads=1,
                    concat=False,
                    attention_mechanism="across-relation",
                    attention_mode="additive-self-attention",
                    aggr=params["aggregation"],
                    num_bases=num_bases,
                )

            case "film":
                if num_bases is None:
                    self.conv = FiLMConv(
                        in_channels=dim_in,
                        out_channels=dim_out,
                        num_relations=self.num_relations,
                        aggr=params["aggregation"],
                    )
                else:
                    self.conv = BasisFiLMConv(
                        in_channels=dim_in,
                        out_channels=dim_out,
                        num_relations=self.num_relations,
                        num_bases=num_bases,
                        aggr=params["aggregation"],
                    )

            case _:
                raise ValueError(f"Unknown message passing: {params['message_passing']}")

    @override
    def forward(self, graph: Data) -> Tensor:
        if self.edge_attr is None:
            edge_type = torch.zeros_like(graph.edge_index[0])
        else:
            edge_type = getattr(graph, self.edge_attr)

        return self.conv(graph.x, graph.edge_index, edge_type)

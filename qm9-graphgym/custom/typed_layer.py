import torch, torch.nn as nn
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_layer
from torch_geometric.nn import MessagePassing

class TypedConv(MessagePassing):
    def __init__(self, d_in, d_out, mode, totalNodeType=5, totalEdgeTypes=4):
        super().__init__(aggr=cfg.gnn.agg, node_dim=0)
        self.mode, self.totalNodeType, self.totalEdgeTypes = mode, totalNodeType, totalEdgeTypes
        totalWeightMatrices = {'shared': 1,
                               'sum': totalNodeType + totalEdgeTypes + totalNodeType,
                               'product': totalNodeType * totalEdgeTypes * totalNodeType}[mode]
        W = torch.empty(totalWeightMatrices, d_in, d_out)
        for k in range(totalWeightMatrices):
            nn.init.xavier_uniform_(W[k])                 # FIX 1: each matrix initialised on its own
        self.W = nn.Parameter(W)
        self.W0 = nn.Linear(d_in, d_out)                  # self term, eq. 2.10

    def forward(self, x, edge_index, node_type, edge_type):
        xw = torch.einsum('nd,kdo->nko', x, self.W)
        return self.propagate(edge_index, xw=xw, nt=node_type, et=edge_type) + self.W0(x)

    def message(self, xw_j, nt_i, nt_j, et):
        e = torch.arange(xw_j.size(0), device=xw_j.device)
        if self.mode == 'shared':
            return xw_j[e, 0]
        if self.mode == 'sum':     # layout: [5 receiver-node | 4 edge | 5 sender-node]
            return (xw_j[e, nt_i]
                    + xw_j[e, self.totalNodeType + et]
                    + xw_j[e, self.totalNodeType + self.totalEdgeTypes + nt_j])   # FIX 3: sender block
        matrixIndex = (nt_i * self.totalEdgeTypes + et) * self.totalNodeType + nt_j  # renamed, was totalWeightMatrices
        return xw_j[e, matrixIndex]

@register_layer('typedconv')
class TypedConvLayer(nn.Module):
    def __init__(self, layer_config, **kwargs):
        super().__init__()
        self.model = TypedConv(layer_config.dim_in, layer_config.dim_out, cfg.gnn.weight_sharing,
                               totalNodeType=cfg.gnn.n_node_types,      # FIX 2: take the counts from the config
                               totalEdgeTypes=cfg.gnn.n_edge_types)

    def forward(self, batch):
        batch.x = self.model(batch.x, batch.edge_index, batch.node_type, batch.edge_type)
        return batch
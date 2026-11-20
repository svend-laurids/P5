import networkx as nx
import orbit_count

import torch
from torch_geometric.datasets import QM9
from torch_geometric.utils import to_networkx
from torch_geometric.data import InMemoryDataset

from pathlib import Path
path_root = Path(__file__).parent.parent.parent
path_QM9 = path_root.joinpath('data/QM9')
path_QM9_type_annotated = path_QM9.joinpath('type-annotated/data.pt')

def graph_graphlets(graph, n):
    G = nx.Graph(to_networkx(graph))
    node_count = orbit_count.node_orbit_counts(G, graphlet_size=n)
    return node_count

def graph_degrees(graph):
    degrees = torch.zeros(graph.num_nodes)
    for edge in graph.edge_index[0]:
        degrees[edge] += 1
    return degrees

def process(dataset, path):
    type_annotated_dataset = [] 

    # for each subgraph
    for i, graph in enumerate(dataset):
        #count degrees
        graph.degrees = graph_degrees(graph)

        # count 4 graphlets.
        graph.graphlet4 = torch.tensor(graph_graphlets(graph, 4))

        # count 4 graphlets.
        graph.graphlet5 = torch.tensor(graph_graphlets(graph, 5))

        # EDGE TYPES
        # graph.edge_attr is a list of list. list with |edge| rows and |edge_attr| columns
        # i.e. [edges, edge features]
        # We make a torch of all edges and store them initially with zeros.
        graph.edge_type = torch.zeros(graph.edge_attr.shape[0], dtype=torch.int)

        # we iterate through each row with edge attributes (i.e. for each edge)
        for n_edge, edge in enumerate(graph.edge_attr):

            # We iterate through edge attributes in a row (in an edge)
            for n_attr, attr in enumerate(edge):
                # only one of the edge attributes is 1, so we map it to its index.
                if attr > 0:
                    graph.edge_type[n_edge] = n_attr
            

        # NODE TYPES
        # makes a torch with n-elements where n is the amount of nodes. 
        # the values are limited to unique atoms e.g. H=1, C=6, N=7, O=8, F=9. 
        graph.node_type = torch.zeros_like(graph.z)

        # we loop through each val and default the indexing: H=0, C=1, N=2, O=3, F=4. 
        for n_z, z in enumerate(graph.z):
            match z:
                case 1: # 
                    graph.node_type[n_z] = 0
                case 6:
                    graph.node_type[n_z] = 1
                case 7:
                    graph.node_type[n_z] = 2
                case 8:
                    graph.node_type[n_z] = 3
                case 9:
                    graph.node_type[n_z] = 4 

        # we have modified node_type, edge_type, degree, graphlet4 and graphlet 5 for each disconnected graph (molecules).
        # Now we append it to type annotated data set.
        type_annotated_dataset.append(graph)
        if i % round(dataset.len()/100.0) == 0:
            print(f"{(i/dataset.len())*100.0}%")
            print(f"{graph}")

    InMemoryDataset.save(type_annotated_dataset, path)
    print("Done!")

def main():
    dataset = QM9(root=path_QM9)
    process(dataset, path_QM9_type_annotated)

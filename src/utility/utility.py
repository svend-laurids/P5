import torch
from torch_geometric.utils import to_networkx
from torch_geometric.loader import DataLoader
from torch_geometric.data import InMemoryDataset
from torch_geometric.datasets import QM9

import matplotlib.pyplot as plt
import networkx as nx
import orbit_count

from pathlib import Path
path_root = Path(__file__).parent.parent.parent
path_QM9 = path_root.joinpath('data/QM9')
path_QM9_type_annotated = path_QM9.joinpath('type-annotated/data.pt')

# loads the QM9 dataset. it is stored in P5\data\QM9 i.e. neighhbour to src folder.
def load_QM9():
    return QM9(root=path_QM9)

# loads the preprocessed QM9 with type annotations.
def load():
    dataset = InMemoryDataset()
    dataset.load(path_QM9_type_annotated)
    return dataset 

# plots a graph visually
def graph_plot(graph):
    G = to_networkx(graph)
    nx.draw(G, with_labels=True, node_color='skyblue', node_size=1000, font_size=14, edge_color='gray')
    plt.show()

# Computes the orbits that all nodes participate in.
def graph_graphlets(graph, n):
    G = nx.Graph(to_networkx(graph))
    node_count = orbit_count.node_orbit_counts(G, graphlet_size=n)
    return node_count

# function that counts degrees for each node.
def graph_degrees(graph):

    # computes a torch full of zeros for all nodes.
    degrees = torch.zeros(graph.num_nodes)

    # GraphGym is directed. its edge index is a list of two lists. [0] the outgoing edges and [1] incomming
    # We loop through index 0 for all outgoing edges. QM9 is undirected so it contains both edges in index 0.
    # E.g. (A -> B) and (B -> A)

    # We count the amount of edges for all nodes in edge index. The remaining nodes have 0's.
    for edge in graph.edge_index[0]:
        degrees[edge] += 1
    return degrees


# function to store stats from preprocessing.
def stats(dataset):
    # dictionary
    stats = { 
        degree : 0,
        graphlet4 : 0,
        graphlet5 : 0 
    }

    # loop through each disconnected graph / molecule in dataset
    for i, graph in enumerate(dataset):
        
        # loop through degree property of graph and counts the degrees.
        for degree in graph.degrees:
            stats['degree'] = stats['degree'] + 1

        # loops through all nodes in a 4-node motiff/graphlet and counts them.
        for node in graph.graphlet4:
            for n, motif in enumerate(node):
                if motif > 0:
                    stats['graphlet4'] = stats['graphlet4'] + 1

        # loops through all nodes in a 5-node motiff/graphlet and counts them.
        for node in graph.graphlet5:
            for n, motif in enumerate(node):
                if motif > 0:
                    stats['graphlet5'] = stats['graphlet5'] + 1

    # returns stats of total degrees of dataset, number of 4-node and 5-node motiffs / graphlets 
    return stats

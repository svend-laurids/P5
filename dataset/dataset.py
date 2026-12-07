from pathlib import Path
from tempfile import TemporaryDirectory

# import networkx as nx
# import orbit_count
import torch
from tqdm import tqdm

from torch_geometric.data import InMemoryDataset
from torch_geometric.datasets import QM9
from torch_geometric.utils import degree
# from torch_geometric.utils import to_networkx

ROOT = next(
    p for p in Path(__file__).resolve().parents
    if (p / "uv.lock").is_file()
)

OUTPUT_PATH = ROOT / "dataset" / "data" / "qm9.pt"

# ATOM_TYPES = {
#     1: 0,  # Hydrogen
#     6: 1,  # Carbon
#     7: 2,  # Nitrogen
#     8: 3,  # Oxygen
#     9: 4,  # Fluorine
# }

NUM_BOND_TYPES = 3
NUM_DEGREE_TYPES = 3
NUM_BOND_DEGREE_TYPES = 7
MAX_DEGREE = 5
SEED_RANDOM_TYPES = 42

DEGREE_TYPES = torch.tensor([
    -1,  # Degree 0 (invalid)
     0,  # Degree 1
     1,  # Degree 2
     1,  # Degree 3
     2,  # Degree 4
     2,  # Degree 5
], dtype=torch.long)

BOND_DEGREE_TYPES = torch.tensor([
    [0, 1,  2],  # Single
    [3, 4, -1],  # Double
    [5, 6, -1],  # Triple
], dtype=torch.long)

generator = torch.Generator()
generator.manual_seed(SEED_RANDOM_TYPES)

# def graph_graphlets(graph, n):
#     G = nx.Graph(to_networkx(graph))
#     counts = orbit_count.node_orbit_counts(G, graphlet_size=n)
#     return torch.as_tensor(counts)

def graph_degrees(graph):
    return degree(
        graph.edge_index[0],
        num_nodes=graph.num_nodes,
        dtype=torch.long,
    )

def graph_edge_types(graph):
    edge_types = graph.edge_attr.argmax(dim=-1)

    if not ((edge_types >= 0) & (edge_types < NUM_BOND_TYPES)).all():
        raise ValueError("Unexpected bond type")

    return edge_types

# def graph_node_types(graph):
#     node_types = torch.zeros_like(graph.z)
#
#     for atomic_number, node_type in ATOM_TYPES.items():
#         node_types[graph.z == atomic_number] = node_type
#
#     return node_types


def graph_degree_edge_types(graph):
    degrees = graph.degrees

    if not ((degrees >= 1) & (degrees <= MAX_DEGREE)).all():
        raise ValueError("Unexpected node degree")

    return DEGREE_TYPES[degrees[graph.edge_index[0]]]

def graph_bond_degree_edge_types(graph):
    edge_types = BOND_DEGREE_TYPES[
        graph.edge_type,
        graph.edge_type_degree,
    ]

    if (edge_types < 0).any():
        raise ValueError("Unexpected bond-degree combination")

    return edge_types

def graph_random_edge_types(graph):
    permutation = torch.randperm(
        graph.num_edges,
        generator=generator,
    )

    return graph.edge_type_degree[permutation]

def annotate_graph(graph):
    graph.degrees = graph_degrees(graph)

    graph.edge_type = graph_edge_types(graph)
    graph.edge_type_degree = graph_degree_edge_types(graph)
    graph.edge_type_random = graph_random_edge_types(graph)
    graph.edge_type_bond_degree = graph_bond_degree_edge_types(graph)

    return graph

def process(dataset, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    annotated_dataset = [
        annotate_graph(graph)
        for graph in tqdm(dataset, desc="Annotating QM9")
    ]

    InMemoryDataset.save(annotated_dataset, str(path))

    print(f"Saved {len(annotated_dataset)} graphs to {path}")

def main():
    if OUTPUT_PATH.exists():
        print(f"Dataset already exists: {OUTPUT_PATH}")
        return

    with TemporaryDirectory() as tmp_dir:
        dataset = QM9(root=tmp_dir)
        process(dataset, OUTPUT_PATH)

if __name__ == "__main__":
    main()

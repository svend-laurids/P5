import torch
from torch_geometric.data import Data
from torch_geometric.nn import FiLMConv

from messagepassing import TMessagePassing
from basis_film import BasisFiLMConv


def count_parameters(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def verify_message_passing():
    torch.manual_seed(42)

    num_nodes = 32
    num_edges = 128

    unused_rgat_parameters = {
        "conv.w",
        "conv.l1",
        "conv.b1",
        "conv.l2",
        "conv.b2",
    }

    for dim_in, dim_out in [(11, 96), (96, 96)]:
        graph = Data(
            x=torch.randn(num_nodes, dim_in),
            edge_index=torch.randint(
                num_nodes, (2, num_edges)
            ),
            edge_type=torch.arange(num_edges) % 3,
            edge_type_degree=torch.arange(num_edges) % 3,
            edge_type_random=torch.randperm(num_edges) % 3,
            edge_type_bond_degree=torch.arange(num_edges) % 7,
        )

        print(f"\nDimensions: {dim_in} -> {dim_out}")

        for architecture in ["rgcn", "rgat", "film"]:
            for relation_type, num_bases in [
                ("bond", None),
                ("degree", None),
                ("random", None),
                ("bond_degree", None),
                ("bond_degree", 3),
            ]:
                params = {
                    "message_passing": architecture,
                    "relation_type": relation_type,
                    "num_bases": num_bases,
                    "aggregation": "add",
                }

                model = TMessagePassing(
                    params, dim_in, dim_out
                )

                out = model(graph)

                assert out.shape == (num_nodes, dim_out)
                assert torch.isfinite(out).all()

                loss = out.square().mean()
                loss.backward()

                for name, parameter in model.named_parameters():
                    if not parameter.requires_grad:
                        continue

                    if (
                        architecture == "rgat"
                        and name in unused_rgat_parameters
                    ):
                        assert parameter.grad is None, name
                        continue

                    assert parameter.grad is not None, name
                    assert torch.isfinite(parameter.grad).all(), name

                print(
                    f"{architecture:5s} | "
                    f"{relation_type:12s} | "
                    f"bases={str(num_bases):4s} | "
                    f"params={count_parameters(model):8,d} | "
                    "OK"
                )


def verify_film_equivalence():
    torch.manual_seed(42)

    dim_in = 11
    dim_out = 96
    num_relations = 7

    original = FiLMConv(
        in_channels=dim_in,
        out_channels=dim_out,
        num_relations=num_relations,
        aggr="add",
    )

    decomposed = BasisFiLMConv(
        in_channels=dim_in,
        out_channels=dim_out,
        num_relations=num_relations,
        num_bases=num_relations,
        aggr="add",
    )

    with torch.no_grad():
        decomposed.lin_skip.load_state_dict(
            original.lin_skip.state_dict()
        )

        decomposed.film_skip.load_state_dict(
            original.film_skip.state_dict()
        )

        decomposed.basis_lin.coefficients.copy_(
            torch.eye(num_relations)
        )

        decomposed.basis_film.coefficients.copy_(
            torch.eye(num_relations)
        )

        for r in range(num_relations):
            decomposed.basis_lin.bases[r].copy_(
                original.lins[r].weight
            )

            decomposed.basis_film.bases[r].copy_(
                original.films[r].weight
            )

            decomposed.basis_film.bias[r].copy_(
                original.films[r].bias
            )

    x = torch.randn(32, dim_in)
    edge_index = torch.randint(32, (2, 128))
    edge_type = torch.arange(128) % num_relations

    original.eval()
    decomposed.eval()

    with torch.no_grad():
        out_original = original(x, edge_index, edge_type)
        out_decomposed = decomposed(x, edge_index, edge_type)

    torch.testing.assert_close(
        out_original,
        out_decomposed,
        rtol=1e-5,
        atol=1e-6,
    )

    print("\nFiLM numerical equivalence: OK")
    print(
        "Maximum absolute difference:",
        (out_original - out_decomposed).abs().max().item()
    )


if __name__ == "__main__":
    verify_message_passing()
    verify_film_equivalence()

    print("\nAll verification tests passed.")

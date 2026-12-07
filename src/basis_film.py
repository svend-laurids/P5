import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch_geometric.nn import FiLMConv


class BasisLinear(nn.Module):
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        num_relations: int,
        num_bases: int,
        bias: bool = True,
    ):
        super().__init__()

        self.bases = nn.Parameter(
            torch.empty(num_bases, dim_out, dim_in)
        )

        self.coefficients = nn.Parameter(
            torch.empty(num_relations, num_bases)
        )

        if bias:
            self.bias = nn.Parameter(
                torch.empty(num_relations, dim_out)
            )
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        for basis in self.bases:
            nn.init.xavier_uniform_(basis)

        nn.init.xavier_uniform_(self.coefficients)

        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self) -> Tensor:
        return torch.einsum(
            "rb,boi->roi",
            self.coefficients,
            self.bases,
        )

class BasisFiLMConv(FiLMConv):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_relations: int,
        num_bases: int,
        aggr: str = "mean",
    ):
        if not 1 <= num_bases <= num_relations:
            raise ValueError("Invalid number of bases")

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            num_relations=num_relations,
            aggr=aggr,
        )

        self.num_bases = num_bases

        del self.lins
        del self.films

        self.basis_lin = BasisLinear(
            dim_in=in_channels,
            dim_out=out_channels,
            num_relations=num_relations,
            num_bases=num_bases,
            bias=False,
        )

        self.basis_film = BasisLinear(
            dim_in=in_channels,
            dim_out=2 * out_channels,
            num_relations=num_relations,
            num_bases=num_bases,
            bias=True,
        )

    def reset_parameters(self):
        if hasattr(self, "basis_lin"):
            self.lin_skip.reset_parameters()
            self.film_skip.reset_parameters()

            self.basis_lin.reset_parameters()
            self.basis_film.reset_parameters()
        else:
            super().reset_parameters()

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
    ) -> Tensor:

        beta, gamma = self.film_skip(x).split(
            self.out_channels, dim=-1
        )

        out = gamma * self.lin_skip(x) + beta

        if self.act is not None:
            out = self.act(out)

        weights = self.basis_lin()
        film_weights = self.basis_film()

        for r in range(self.num_relations):
            mask = edge_type == r

            beta, gamma = F.linear(
                x,
                film_weights[r],
                self.basis_film.bias[r],
            ).split(self.out_channels, dim=-1)

            out = out + self.propagate(
                edge_index[:, mask],
                x=F.linear(x, weights[r]),
                beta=beta,
                gamma=gamma,
            )

        return out

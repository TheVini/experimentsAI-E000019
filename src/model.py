import math
import torch
import torch.nn as nn


class DenseSiLU(nn.Module):
    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        nn.init.normal_(self.lin.weight, std=init_mult / math.sqrt(d_in)); nn.init.zeros_(self.lin.bias)

    def forward(self, x):
        return nn.functional.silu(self.lin(x))


class LogMul(nn.Module):
    """Log-domain multiplicative (product-unit) layer: h_j = exp(sum_i w_ij * log p_i + b_j), with p_i = softplus(a_i x_i + c_i) + eps
    a strictly positive learned reparametrization of each input, so the layer is a linear map in the log domain followed by exp.
    The exponent is clamped to [-6, 6] and the output standardized by a non-affine BatchNorm (as in the Wav-KAN layer of E000012)."""

    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        self.a = nn.Parameter(torch.ones(d_in))
        self.c = nn.Parameter(torch.zeros(d_in))
        self.lin = nn.Linear(d_in, d_out)
        nn.init.normal_(self.lin.weight, std=init_mult / math.sqrt(d_in)); nn.init.zeros_(self.lin.bias)
        self.bn = nn.BatchNorm1d(d_out, affine=False)

    def forward(self, x):
        p = nn.functional.softplus(self.a * x + self.c) + 1e-3
        return self.bn(torch.exp(self.lin(torch.log(p)).clamp(-6.0, 6.0)))


class Mix(nn.Module):
    def __init__(self, d_in, h, init_mult=1.0):
        super().__init__()
        self.dense, self.log = DenseSiLU(d_in, h // 2, init_mult), LogMul(d_in, h // 2, init_mult)

    def forward(self, x):
        return torch.cat([self.dense(x), self.log(x)], -1)


class FitNet(nn.Module):
    """d_in -> hidden(64) -> hidden(64) -> 1. Arms differ only in the first hidden layer."""

    def __init__(self, arm, d_in, init_mult=1.0, h=64):
        super().__init__()
        first = {"mlp": DenseSiLU(d_in, h, init_mult), "logmul": LogMul(d_in, h, init_mult), "logmix": Mix(d_in, h, init_mult)}[arm]
        self.net = nn.Sequential(first, DenseSiLU(h, h, init_mult), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)

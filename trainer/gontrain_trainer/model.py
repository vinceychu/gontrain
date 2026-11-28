"""Gontrain neural network — fully convolutional policy/value/score/ownership net.

Implements the architecture contract in DESIGN.md ("Network" section).

Training model (`use_bn=True`) has BatchNorm2d after every conv; the exported
GTNN folds BN into the conv weight/bias, and `load_gtnn` builds the
inference-only model (`use_bn=False`) with conv+bias only.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_gpool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Global pooling over on-board points only.

    x:    [n, ch, N, N]
    mask: [n, 1, N, N] (plane 0, 1 on board / 0 off board)
    returns [n, 2*ch] = concat(masked mean, masked max) per channel.
    """
    m = mask.to(x.dtype)
    denom = m.sum(dim=(2, 3)).clamp_min(1.0)  # [n, 1]
    mean = (x * m).sum(dim=(2, 3)) / denom  # [n, ch]
    neg = torch.finfo(x.dtype).min
    x_masked = x.masked_fill(m == 0, neg)
    mx = x_masked.amax(dim=(2, 3))  # [n, ch]
    return torch.cat([mean, mx], dim=1)


class _Conv(nn.Module):
    """conv (+ optional BN). Inference model uses conv bias only."""

    def __init__(self, cin: int, cout: int, k: int, use_bn: bool):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=k // 2, bias=True)
        self.bn = nn.BatchNorm2d(cout) if use_bn else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        return x


class _Block(nn.Module):
    def __init__(self, F_: int, use_bn: bool, global_pool: bool):
        super().__init__()
        self.conv1 = _Conv(F_, F_, 3, use_bn)
        self.conv2 = _Conv(F_, F_, 3, use_bn)
        self.gpool = nn.Linear(2 * F_, F_) if global_pool else None

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        a = F.relu(x)
        h = self.conv1(a)
        if self.gpool is not None:
            g = self.gpool(masked_gpool(F.relu(h), mask))
            h = h + g[:, :, None, None]
        h = self.conv2(F.relu(h))
        return x + h


class GoNet(nn.Module):
    """Gontrain net. Works on any board size N (fully convolutional).

    forward(planes, globals) -> dict with:
      policy_logits  [n, N*N+1]
      value_logits   [n, 2]        (index 0 = side-to-move win logit, DESIGN.md)
      score          [n]          (points, side to move; = 20 * o[2])
      ownership      [n, N*N]      (tanh)
    """

    def __init__(self, C: int = 12, G: int = 5, F: int = 64, B: int = 6,
                 P: int = 32, V: int = 32, H: int = 64, use_bn: bool = True):
        super().__init__()
        self.C, self.G, self.F, self.B, self.P, self.V, self.H = C, G, F, B, P, V, H
        self.use_bn = use_bn

        self.trunk_conv = _Conv(C, F, 3, use_bn)
        self.trunk_glin = nn.Linear(G, F)

        self.blocks = nn.ModuleList(
            _Block(F, use_bn, global_pool=(i % 3 == 2)) for i in range(B)
        )

        self.policy_conv = _Conv(F, P, 1, use_bn)
        self.policy_conv2 = _Conv(P, 1, 1, use_bn)
        self.policy_pass = nn.Linear(2 * P, 1)

        self.value_conv = _Conv(F, V, 1, use_bn)
        self.value_own = _Conv(V, 1, 1, use_bn)
        self.value_fc1 = nn.Linear(2 * V, H)
        self.value_fc2 = nn.Linear(H, 3)

    def forward(self, planes: torch.Tensor, globals_: torch.Tensor) -> dict:
        # planes: [n, C, N, N]; globals_: [n, G]
        mask = planes[:, 0:1]  # on-board mask
        t = self.trunk_conv(planes)
        t = t + self.trunk_glin(globals_)[:, :, None, None]
        for blk in self.blocks:
            t = blk(t, mask)
        t = F.relu(t)

        p = F.relu(self.policy_conv(t))
        point_logits = self.policy_conv2(p).flatten(1)  # [n, N*N]
        n = planes.shape[0]
        nn_ = planes.shape[-1]
        pass_logit = self.policy_pass(masked_gpool(p, mask))  # [n, 1]
        policy_logits = torch.cat([point_logits, pass_logit], dim=1)

        v = F.relu(self.value_conv(t))
        ownership = torch.tanh(self.value_own(v).flatten(1))  # [n, N*N]
        u = F.relu(self.value_fc1(masked_gpool(v, mask)))
        o = self.value_fc2(u)  # [n, 3]

        return {
            "policy_logits": policy_logits,
            "value_logits": o[:, :2],
            "score": 20.0 * o[:, 2],
            "ownership": ownership,
        }

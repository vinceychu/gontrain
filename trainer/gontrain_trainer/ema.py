"""EMA (exponential moving average) of model weights for eval/export.

KataGo-style: the network being trained keeps its raw weights; a shadow copy
tracks an EMA over all floating-point parameters and buffers (including BN
running stats). The EMA net is what gets exported to GTNN — it is noticeably
stronger than the raw weights at the same step count.
"""

from __future__ import annotations

import torch


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            self.shadow[k] = v.detach().clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            s = self.shadow.get(k)
            if s is not None and v.is_floating_point():
                s.mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        for k, v in sd.items():
            if k in self.shadow and v.is_floating_point():
                self.shadow[k].copy_(v.float())

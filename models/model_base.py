from dataclasses import dataclass
from typing import Any
import torch.nn as nn


@dataclass
class BaseModelOutput:
    logits: nn.Tensor
    loss: nn.Tensor

class BaseModel(nn.Module):
    def __init__(self):
        super.__init__(BaseModel)
        self.loss_func = None

    def compute_loss(self, outputs, targets):
        loss = self.loss_func(outputs, targets)
        return loss

    def forward(self, inputs, labels):
        return BaseModelOutput()

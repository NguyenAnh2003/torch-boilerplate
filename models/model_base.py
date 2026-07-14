from dataclasses import dataclass
from typing import Any, Optional
import torch.nn as nn
import torch


@dataclass
class BaseModelOutput:
    logits: nn.Tensor
    loss: nn.Tensor

class BaseModel(nn.Module):
    def __init__(self):
        super.__init__(BaseModel)
        self.loss_func = nn.CrossEntropyLoss()

    def compute_loss(self, outputs, targets):
        raise ValueError("Not Implement yet")

    def forward(self, inputs: torch.Tensor, labels: Optional[torch.Tensor] = None):
        raise ValueError("Not Implement yet")
from dataclasses import dataclass
from typing import Any, Optional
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

    def forward(self, inputs, labels: Optional[Any] = None):
        
        if labels is not None:
            pass
        
        return BaseModelOutput()

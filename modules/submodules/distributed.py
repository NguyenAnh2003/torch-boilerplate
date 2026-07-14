from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class DistributedContext:
    enabled: bool
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def setup_distributed(backend: str = "nccl") -> DistributedContext:
    """Initialize the default process group if launched via torchrun."""
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return DistributedContext(enabled=False)

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        backend = backend if backend else "nccl"
    else:
        backend = "gloo"

    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return DistributedContext(enabled=True, rank=rank, local_rank=local_rank, world_size=world_size)


def cleanup_distributed(ctx: DistributedContext) -> None:
    if ctx.enabled and dist.is_initialized():
        dist.destroy_process_group()


def reduce_mean(tensor: torch.Tensor, ctx: DistributedContext) -> torch.Tensor:
    """All-reduce a scalar tensor (mean) across processes. No-op if not distributed."""
    if not ctx.enabled:
        return tensor
    reduced = tensor.clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    reduced /= ctx.world_size
    return reduced


def is_main_process(ctx: DistributedContext) -> bool:
    return not ctx.enabled or ctx.rank == 0


def barrier(ctx: DistributedContext) -> None:
    if ctx.enabled:
        dist.barrier()

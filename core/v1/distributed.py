import os

import torch
import torch.distributed as distri


def is_distributed() -> bool:
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def setup_distributed():
    if not is_distributed():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 0, 1, device

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    distri.init_process_group(backend="nccl")
    device = torch.device("cuda", local_rank)
    return rank, local_rank, world_size, device


def cleanup_distributed():
    if distri.is_available() and distri.is_initialized():
        distri.destroy_process_group()


def barrier():
    if distri.is_available() and distri.is_initialized():
        distri.barrier()


def is_main_process() -> bool:
    return not distri.is_initialized() or distri.get_rank() == 0


def reduce_mean(
    tensor: torch.Tensor,
) -> torch.Tensor:
    if not distri.is_initialized():
        return tensor

    tensor = tensor.clone()
    distri.all_reduce(tensor, op=distri.ReduceOp.SUM)
    tensor /= distri.get_world_size()

    return tensor


def reduce_sum(
    tensor: torch.Tensor,
) -> torch.Tensor:
    if not distri.is_initialized():
        return tensor

    tensor = tensor.clone()
    distri.all_reduce(tensor, op=distri.ReduceOp.SUM)

    return tensor

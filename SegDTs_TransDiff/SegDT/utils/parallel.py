import os
import torch
import torch.distributed as dist

_PARALLEL_GROUPS = {}

def init_distributed():
    local_rank = int(os.environ["LOCAL_RANK"])
    global_rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.distributed.init_process_group(
        backend="nccl", 
        rank=global_rank, 
        world_size=world_size,
        device_id=torch.device(local_rank)
    )
    torch.cuda.set_device(local_rank)

    torch.distributed.barrier()
    torch.distributed.all_reduce(torch.rand(1).cuda())

def set_data_parallel_group(data_parallel_group: dist.ProcessGroup):
    _PARALLEL_GROUPS["data_parallel"] = data_parallel_group

def get_data_parallel_group() -> dist.ProcessGroup:
    return _PARALLEL_GROUPS.get("data_parallel", dist.group.WORLD)

def set_sequence_parallel_group(sequence_parallel_group: dist.ProcessGroup):
    _PARALLEL_GROUPS["sequence_parallel"] = sequence_parallel_group

def get_sequence_parallel_group() -> dist.ProcessGroup:
    return _PARALLEL_GROUPS.get("sequence_parallel", None)

__all__ = [
    'init_distributed',
    'set_data_parallel_group',
    'set_sequence_parallel_group',
    'get_data_parallel_group',
    'get_sequence_parallel_group'
]

from typing import Tuple

import os
import torch
import random
import time
import numpy as np
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def get_dtype(precision: str):
    precision_map = {
        "fp32": torch.float,
        "tf32": torch.float,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }
    try:
        return precision_map[precision.lower()]
    except KeyError:
        raise ValueError(f"Invalid precision '{precision}'. Supported precisions are: {', '.join(precision_map.keys())}.")

def requires_grad(model: torch.nn.Module, flag: bool = True) -> None:
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag

def get_current_device(rank):
    current_device = rank
    return torch.device(f"cuda:{current_device}")

def all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM)
    tensor.div_(dist.get_world_size())
    return tensor

def create_tensorboard_writer(exp_dir):
    tensorboard_dir = f"{exp_dir}/tensorboard"
    os.makedirs(tensorboard_dir, exist_ok=True)
    writer = SummaryWriter(tensorboard_dir)
    return writer

def count_model_parameters(model: torch.nn.Module) -> Tuple[int, int]:
    total_params = 0
    trainable_params = 0
    for param in model.parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    return total_params, trainable_params

def format_parameter_count(numel: int) -> str:
    BYTES_IN_GB = 1024 ** 3
    BYTES_IN_MB = 1024 ** 2
    BYTES_IN_KB = 1024

    if numel >= BYTES_IN_GB:
        return f"{numel / BYTES_IN_GB:.2f} GB"
    elif numel >= BYTES_IN_MB:
        return f"{numel / BYTES_IN_MB:.2f} MB"
    elif numel >= BYTES_IN_KB:
        return f"{numel / BYTES_IN_KB:.2f} KB"
    else:
        return f"{numel} B"
    

class Timer:
    def __init__(self, name, log=False):
        self.name = name
        self.start_time = None
        self.end_time = None
        self.log = log

    @property
    def elapsed_time(self):
        return self.end_time - self.start_time

    def __enter__(self):
        torch.cuda.synchronize()
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        dist.barrier()
        torch.cuda.synchronize()
        self.end_time = time.time()
        if self.log:
            print(f"Elapsed time for {self.name}: {self.elapsed_time:.2f} s")




"""Utility functions for MxSeqNet."""

import torch
import torch.nn.functional as F


def softmax_helper(x):
    """Apply softmax along channel dimension."""
    return F.softmax(x, 1)


def no_op():
    """No operation context manager."""
    class NoOp:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    return NoOp()


def maybe_to_torch(d):
    """Convert to torch tensor if not already."""
    if isinstance(d, list):
        return [maybe_to_torch(i) for i in d]
    elif isinstance(d, tuple):
        return tuple([maybe_to_torch(i) for i in d])
    elif isinstance(d, dict):
        return {k: maybe_to_torch(v) for k, v in d.items()}
    elif isinstance(d, torch.Tensor):
        return d
    else:
        return torch.from_numpy(d)


def to_cuda(data, gpu_id=0, non_blocking=True):
    """Move data to CUDA device."""
    if isinstance(data, list):
        return [to_cuda(i, gpu_id, non_blocking) for i in data]
    elif isinstance(data, tuple):
        return tuple([to_cuda(i, gpu_id, non_blocking) for i in data])
    elif isinstance(data, dict):
        return {k: to_cuda(v, gpu_id, non_blocking) for k, v in data.items()}
    elif isinstance(data, torch.Tensor):
        return data.cuda(gpu_id, non_blocking=non_blocking)
    else:
        return data

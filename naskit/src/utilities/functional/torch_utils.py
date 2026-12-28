import os
import sys


def transforms_equal(compose_a, compose_b):
    if len(compose_a.transforms) != len(compose_b.transforms):
        return False

    for idx, _ in compose_a.transforms:
        t_a = compose_a.transforms[idx]
        t_b = compose_b.transforms[idx]

        if type(t_a) != type(t_b):
            return False

        for param in t_a.__dict__:
            if param not in t_b.__dict__:
                # parameters not identical
                return False

            # check equality only on public parameters
            if param[0] != '_':
                if t_a.__dict__[param] != t_b.__dict__[param]:
                    return False

    return True


def is_valid_shape(shape):
    """
    Checks if a tuple is a valid pytorch shape.

    Validates that the shape is a tuple or list of non-negative integers.
    
    Args:
        shape: A tuple or list representing tensor dimensions
        
    Returns:
        bool: whether the shape is valid
    """
    # Check if shape is a tuple or list
    if not isinstance(shape, (tuple, list)):
        return False
    
    # Check if shape is at least 2-dimensional
    if len(shape) < 2:
        return False
    
    # Check if all elements are non-negative integers
    for dim in shape:
        if not isinstance(dim, int) or dim < 0:
            return False
    
    return True


def init_loader_worker(worker_id):
    """
    Prepares a :class:`~torch.utils.data.DataLoader` worker so that it can be
    shut down immediately (passed as the loader's `worker_init_fn`).

    On macOS, PyTorch starts a shared-memory process from within each worker,
    which inherits the pipe that signals that the worker has exited. That
    process outlives the worker, so the loader would wait for 5 seconds per
    worker, every time the data is iterated through.

    Args:
        worker_id (int): the index of the worker (unused)
    """
    if sys.platform != 'darwin':
        return

    # keep the worker's pipes out of any process that it starts
    for descriptor in map(int, os.listdir('/dev/fd')):
        if descriptor <= 2:
            continue    # stdin, stdout and stderr

        try:
            os.set_inheritable(descriptor, False)
        except OSError:
            pass        # only existed while listing the directory

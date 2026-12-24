import random

import numpy as np
import torch

def set_reproducible(random_seed):
    """Seed every random number generator used by NASKit."""

    # python (used by the population and policy-based optimizers)
    random.seed(random_seed)

    # torch
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # numpy
    np.random.seed(random_seed)

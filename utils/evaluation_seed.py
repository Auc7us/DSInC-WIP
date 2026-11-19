import random

import numpy as np
import torch


def seed_generators(seed):
    seed = int(seed)
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be in [0, 2**32)")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

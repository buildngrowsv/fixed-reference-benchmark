from __future__ import annotations

import math
import os
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from common import ckpt
from e3.model import loss_fn

CHECKPOINT_SECONDS = float(os.environ.get("E3_CHECKPOINT_SECONDS", 20 * 60))


def lr_at(step: int, steps: int, peak: float, warmup: int, floor: float = 0.1) -> float:
    if step < warmup:
        return peak * step / max(warmup, 1)
    t = (step - warmup) / max(steps - warmup, 1)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def probe_states(model, probe_ids: np.ndarray, remove=None) -> np.ndarray:
    """Residual states on the probe texts: [L + 1, P * T, D] float16."""
    s = model.states(mx.array(probe_ids), remove)
    L1, P, T, D = s.shape
    return np.array(s.reshape(L1, P * T, D).astype(mx.float16))

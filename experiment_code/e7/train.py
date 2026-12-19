"""E8 data loader with a local fallback for E7_DATA."""
import json
import os
from pathlib import Path

import numpy as np
from e6.train import get_data, DOMAINS


def data(stage,seed):
    if stage=='smoke':
        r=np.random.default_rng(755)
        samples=r.integers(0,8192,(6,6,17),dtype=np.int32)
        val={d:r.integers(0,8192,(4,17),dtype=np.int32) for d in DOMAINS}
        return lambda i:samples[i],val,{'fixture':'synthetic-755'}
    root=Path(os.environ.get('E7_DATA',Path('slices/e8')))
    batch,val,manifest=get_data(root,seed)
    if manifest!=json.loads(Path(__file__).with_name('hashes.json').read_text()):
        raise ValueError('unregistered data')
    return batch,val,manifest

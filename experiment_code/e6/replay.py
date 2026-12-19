"""Budget, digest and likelihood helpers shared with E8."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def safe(stop,folder):
    flags=[folder/'PAUSE',Path.cwd()/'PAUSE',Path.cwd()/'HOLD']
    if 'STUDIO_QUEUE_ROOT' in os.environ: flags.append(Path(os.environ['STUDIO_QUEUE_ROOT'])/'HOLD')
    if 'STUDIO_JOB_DIR' in os.environ: flags.append(Path(os.environ['STUDIO_JOB_DIR'])/'PAUSE')
    if time.monotonic()>=stop or any(f.exists() for f in flags):
        raise RuntimeError('paused or budget reached')
    if sys.platform=='darwin':
        battery=subprocess.check_output(['pmset','-g','batt'],text=True,timeout=8)
        if 'AC Power' not in battery.splitlines()[0]: raise RuntimeError('on battery')
        if subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level'],
                                   text=True,timeout=8).strip()!='1':
            raise RuntimeError('memory pressure')


def nll(logits,y):
    # Bound the temporary float64 arrays to 32 positions per row.
    out=np.zeros(len(y))
    for t in range(0,y.shape[1],32):
        a=logits[:,t:t+32].astype(np.float64)
        a-=a.max(axis=-1,keepdims=True)
        gold=np.take_along_axis(a,y[:,t:t+32,None],axis=-1)[:,:,0]
        out+=(np.log(np.exp(a).sum(axis=-1))-gold).sum(axis=-1)
    return out/y.shape[1]

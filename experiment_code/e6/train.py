"""Batch construction, dimensions and scoring shared with E8."""
import hashlib
import json

import mlx.core as mx
import mlx.nn as nn
import numpy as np


DOMAINS = ("english", "code", "welsh")


SIZES = {"smoke": (128, 6), "34m": (512, 8), "98m": (768, 12),
         "260m": (1280, 12), "1b": (2048, 20)}


def get_data(root, seed):
    hashes=json.loads((root/"hashes.json").read_text())
    arrays={}
    for d in DOMAINS:
        for kind, rows in [("train",32768),("val",64)]:
            key=f"{d}.{kind}.u32"
            p=root/key
            if hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[key]:
                raise ValueError(key)
            a=np.memmap(p, dtype="<u4", mode="r").reshape(rows,513)
            if int(a.max())>=8192:
                raise ValueError("unexpected vocabulary")
            arrays[d,kind]=a
    order=np.random.default_rng(seed+1729).permutation(32768).reshape(-1,8)
    def batch(i):
        return np.stack([arrays[d,"train"][order[i]] for d in DOMAINS],axis=1).reshape(24,513).astype(np.int32)
    return batch, {d:arrays[d,"val"].astype(np.int32) for d in DOMAINS}, hashes


def scores(model, val, rows, mode=None):
    out={}
    for d in DOMAINS:
        by_window=[]
        for c in np.array_split(val[d][:rows], rows//2):
            x=mx.array(c)
            logits,_=model(x[:,:-1],mode)
            loss=nn.losses.cross_entropy(logits.astype(mx.float32),x[:,1:],reduction="none")
            by_window.extend(np.array(loss.mean(axis=1)).tolist())
        if not np.all(np.isfinite(by_window)):
            raise FloatingPointError("invalid evaluation")
        out[d]=by_window
    return out

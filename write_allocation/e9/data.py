"""E9, synthetic symbol binding. Every history produces all eight contrasts."""
import hashlib
from itertools import combinations, permutations, product
import numpy as np

STEPS, BATCH, TEST, LENGTH = 768, 64, 512, 32
SEEDS = (91071, 91093)
NTRAIN = STEPS * BATCH // 8
MODES = ('native','self','same','header','cue','other','equal','off',
         *(f'bind{i}{j}{k}' for i,j,k in product(range(2),repeat=3)), 'restore')

def code(tag, values):
    return hashlib.sha256(b'e9-week1/' + tag + bytes(values)).digest()

def orders():
    sets = sorted(combinations(range(32), 3), key=lambda x: code(b'split',x))
    sets = [s for s in sets if s not in {(i,i+1,i+2) for i in range(8)}]
    train = sorted((y for x in sets[TEST:] for y in permutations(x)),key=lambda y:code(b'train',y))
    test = [min(permutations(x),key=lambda y:code(b'test',y)) for x in sets[:TEST]]
    return train[:NTRAIN], test

def make(triples):
    rows, answers, extras = [], [], []
    for i,t in enumerate(triples):
        block = code(b'noise',t)
        extra = sorted(set(range(32))-set(t),key=lambda x:code(b'alt', t+(x,)))[:4]
        extras.append(extra)
        for flip, cue, question in product(range(2),repeat=3):
            x = [40+(b%32) for b in block]
            x[1:3]=[32+flip,33-flip]
            x[5:11]=[32+cue,34,t[0],t[1],35,t[2]]
            q = 15 if i%2==0 else 31
            x[q]=36+question
            x[q+1:]=[38]*(31-q)
            rows.append(x)
            answers.append(t[2] if question else t[cue^flip])
    return tuple(np.array(z, dtype=np.int32) for z in (rows, answers, extras))

def fingerprint(part):
    return hashlib.sha256(b''.join(x.astype('<i4').tobytes() for x in part)).hexdigest()

def manifests():
    return tuple(make(s) for s in orders())

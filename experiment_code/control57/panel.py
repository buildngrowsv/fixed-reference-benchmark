"""Control 57 string generator, resampling and bounds. Checkpoint inventory excluded."""
import hashlib
import math
from pathlib import Path

import numpy as np


TOKENIZER = '01517103ad0ddc537ba180afb39e71564c072a8834e3982e4ce5d6816c2abf6b'


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    check(path.is_file() and path.resolve() == path, 'file identity')
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def strings(path):
    from tokenizers import Tokenizer
    check(sha(path)==TOKENIZER,'tokenizer')
    tokenizer = Tokenizer.from_file(str(path))
    def make(t,x,y,keys,numbers):
        u = (x+int('11221333'[t]))%8
        w = (y+int('12133123'[t]))%4
        data = [(keys[x],numbers[y]),(keys[u],numbers[w])]
        return data[::1-2*(t&1)]

    def encode(records,miss=False):
        code = ''.join(f"{chr(ord(key)+8) if miss else key} = {number}\n" for key,number in records)
        rows,answers = [],[]
        for query,value in records:
            prompt = code+f'print({query}) # '+tail
            ids = tokenizer.encode(prompt).ids
            answer = tokenizer.encode(prompt+' '+value).ids
            check(answer[:-1]==ids,'label boundary')
            rows.append(ids)
            answers.append(answer[-1])
        return rows,answers

    for b in range(8):
        tail = 'output:' if b<4 else 'when we run the code above the value of this variable will be:'
        for k in range(8):
            for v in range(4):
                r = make(b,k,v,'abcdefgh','1234')
                j = (b+k+v+v)&7
                d = make([5,0,3,6,1,4,7,2][b],j,(b+v+j)&3,'ijklmnop','5678')
                rows,labels = encode(r)
                pairs = [rows]
                for display in (d,list(reversed(d))):
                    pairs += [encode(display)[0],encode(display,True)[0]]
                yield np.array(pairs,'<i4'),np.array(labels,'<i4')


def manifest(families):
    h = hashlib.sha256()
    seen = [set(),set()]
    hist = np.zeros((2,2,2,8192),int)
    total = last = lookup = 0
    for i,(rows,labels) in enumerate(families):
        gap = i//128
        check(rows.shape==(5,2,[15,27][gap]) and labels.shape==(2,), 'shape')
        check((rows[:,:,11:]==rows[0,0,11:]).all(),'tail')
        for n in (0,1,3):
            pair = rows[n]
            check((pair[:,10]==pair[0,[0,4]]).all() and pair[0,10]!=pair[1,10]
                  and pair[0,2]!=pair[0,6],'display')
            if n!=3:
                ident = tuple(sorted(zip(pair[:,10],pair[0,[2,6]])))
                check(ident not in seen[n],'duplicate family')
                seen[n].add(ident)
                for q,row in enumerate(pair):
                    hist[gap,n,q,row[10]] += 1
                    hist[gap,n,q,row[2+4*q]] += 1
            if n:
                fake = pair.copy()
                fake[:,[0,4]] += 8
                check(np.array_equal(fake,rows[n+1]),'absent control')
        check(np.array_equal(rows[1,0,:8].reshape(2,4)[::-1].ravel(),rows[3,0,:8]),'reversal')
        for row,target in zip(rows[0],labels):
            answer = next(row[p+2] for p in (4,0) if row[p]==row[10])
            lookup += int(answer==target)
            last += int(row[6]==target)
            total += 1
        h.update(rows.astype('<i4').tobytes()+labels.astype('<i4').tobytes())
    for cell in hist.reshape(-1,8192):
        check(sorted(cell[cell>0])==[16]*8+[32]*4,'imbalance')
    check((total,lookup,last)==(512,512,256),'baseline')
    return dict(sha256=h.hexdigest(),families=256,nearest=lookup,last=last,questions=total)


def draws():
    check(np.__version__=='2.5.5','NumPy')
    return np.random.Generator(np.random.PCG64(5701)).integers(128,size=(10000,2,128),dtype='<i8')


def draw_hash():
    return hashlib.sha256(draws().tobytes()).hexdigest()


def bounds(gate,bias):
    radius = np.linalg.norm(gate.astype('d'),axis=1)
    out = 1/(1+np.exp(-np.stack([bias-radius,bias+radius])))
    check(out.shape==(2,8) and np.all(out[1]>out[0]),'empty interval')
    return out

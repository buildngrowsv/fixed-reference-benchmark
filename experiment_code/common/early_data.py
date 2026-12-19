"""Reconstruct the E6 and E8 slices without a model or any network calls.

Use PROGRAM_DATA to point to the shared E3 data root. The default only checks
digests. With --out, write to a fresh directory after all checks pass.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import tempfile

from common.paths import DATA

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = '01517103ad0ddc537ba180afb39e71564c072a8834e3982e4ce5d6816c2abf6b'
DOMAINS = ('english','code','welsh')
ROWS = {'train':32768,'val':64}
STUDIES = ('e6','e8')


def read(path):
    return json.loads(path.read_bytes())


def from_text(tok, domain, split):
    import numpy as np
    from common.textdata import documents
    docs = iter(documents(domain,split))
    while batch := list(itertools.islice(docs,64)):
        for item in tok.encode_batch(batch,add_special_tokens=False):
            yield np.asarray(item.ids+[0],dtype='<u4').tobytes()


def from_file(path):
    with path.open('rb') as f:
        while b := f.read(1024*1024):
            yield b


def ranges(chunks, size, check):
    """Split one continuous byte stream even if a boundary falls inside a document."""
    pending = b''
    stream = iter(chunks)
    for study in STUDIES:
        left = size
        while left:
            check()
            if not pending:
                pending = next(stream,b'')
                if not pending:
                    raise ValueError('short token stream')
            take = min(len(pending),left)
            yield study,pending[:take]
            left -= take
            pending = pending[take:]


def collect(factory, manifests, destination=None, check=lambda:None):
    from contextlib import ExitStack
    records = {s:{} for s in STUDIES}
    if destination:
        for study in STUDIES:
            (destination/study).mkdir()
    for domain in DOMAINS:
        for split,rows in ROWS.items():
            key = f'{domain}.{split}.u32'
            size = rows*513*4
            sums = {s:hashlib.sha256() for s in STUDIES}
            with ExitStack() as stack:
                if destination:
                    sinks = {s:stack.enter_context((destination/s/key).open('xb')) for s in STUDIES}
                for study,block in ranges(factory(domain,split),size,check):
                    sums[study].update(block)
                    if destination:
                        sinks[study].write(block)
            for study in STUDIES:
                value = sums[study].hexdigest()
                if value!=manifests[study][key]:
                    raise ValueError(f'{study} digest mismatch for {key}')
                records[study][key] = value
    if records!=manifests:
        raise ValueError('unexpected manifest entries')
    check()
    if destination:
        for study in STUDIES:
            with (destination/study/'hashes.json').open('x') as f:
                print(json.dumps(records[study],sort_keys=True,indent=2),file=f)
    return records


def build(source, out=None, check=lambda:None):
    check()
    manifests = {'e6':read(ROOT/'e6/hashes.json'),'e8':read(ROOT/'e7/hashes.json')}
    tokenizer = DATA/'tokenizers/bpe8k.json'
    if hashlib.sha256(tokenizer.read_bytes()).hexdigest()!=TOKENIZER:
        raise ValueError('wrong E3 tokenizer')
    if source=='text':
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tokenizer))
        if tok.get_vocab_size()!=8192 or tok.token_to_id('<|endoftext|>')!=0:
            raise ValueError('unexpected vocabulary')
        def factory(domain,split):
            return from_text(tok,domain,split)
    elif source=='shards':
        bank = DATA/'tokens/bpe8k'
        if (bank/'TOKENIZER_SHA256').read_text().strip()!=TOKENIZER:
            raise ValueError('wrong shard tokenizer')
        def factory(domain,split):
            return from_file(bank/f'{domain}.{split}.u32')
    else:
        raise ValueError('unknown input')
    if out is None:
        records = collect(factory,manifests,check=check)
    else:
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
            candidate = Path(scratch)/'slices'
            candidate.mkdir()
            records = collect(factory,manifests,candidate,check)
            if out.exists() or out.is_symlink():
                raise FileExistsError(out)
            candidate.rename(out)
    return dict(source=source,tokenizer_sha256=TOKENIZER,hashes=records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',choices=('text','shards'),required=True)
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    print(json.dumps(build(args.source,args.out),indent=2))

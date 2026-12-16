from __future__ import annotations

import hashlib
import json

import numpy as np

from common import textdata
from common.paths import DATA

TOK = "bpe8k"
TRAIN_DOMAINS = ("english", "code", "welsh")
TOKENIZER = DATA / "tokenizers" / "bpe8k.json"


def build_tokenizer(chars_per_domain: int = 60_000_000, log=print) -> dict:
    """Byte-level BPE with 8,192 entries trained on an equal-character mix of the three domains.

    Documents are taken in file order, so the result is deterministic for pinned inputs.
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    if TOKENIZER.exists():
        return json.loads(TOKENIZER.with_suffix(".meta.json").read_text())

    def texts():
        for domain in TRAIN_DOMAINS:
            n = 0
            for doc in textdata.documents(domain, "train"):
                doc = doc[: chars_per_domain - n]
                n += len(doc)
                yield doc
                if n >= chars_per_domain:
                    break
            log(f"tokenizer text: {domain} {n:,} characters")

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=8192, min_frequency=2, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(texts(), trainer=trainer)
    TOKENIZER.parent.mkdir(parents=True, exist_ok=True)
    tmp = TOKENIZER.with_suffix(".tmp")
    tok.save(str(tmp))
    tmp.replace(TOKENIZER)
    meta = dict(vocab=tok.get_vocab_size(), chars_per_domain=chars_per_domain, domains=TRAIN_DOMAINS,
                sha256=hashlib.sha256(TOKENIZER.read_bytes()).hexdigest())
    TOKENIZER.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    return meta

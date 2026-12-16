import json
from common.paths import RAW

SOURCES = {
    "english": dict(train=RAW / "fineweb-edu/sample/10BT/000_00000.parquet", val=None, every=100),
    "welsh": dict(train=RAW / "fineweb-2/data/cym_Latn/train/000_00000.parquet",
                  val=RAW / "fineweb-2/data/cym_Latn/test/000_00000.parquet"),
    "code": dict(train=[RAW / "codeparrot-clean/file-000000000001.json.gz", RAW / "codeparrot-clean/file-000000000002.json.gz"],
                 val=[RAW / "codeparrot-clean-valid/file-000000000054.json.gz"]),
}

def documents(source: str, split: str):
    """Yield raw text documents in a fixed order."""
    spec = SOURCES[source]
    if source == "code":
        import gzip
        for path in spec[split]:
            with gzip.open(path, "rt") as f:
                for line in f:
                    text = json.loads(line)["content"]
                    if text.strip():
                        yield text
        return
    import pyarrow.parquet as pq
    path = spec["train"] if (split == "train" or spec.get("every")) else spec["val"]
    every = spec.get("every")
    index = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=2048):
        for text in batch.column(0).to_pylist():
            if every:
                is_val = index % every == 0
                index += 1
                if is_val != (split == "val"):
                    continue
            yield text

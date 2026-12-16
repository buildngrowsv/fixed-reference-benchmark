# Verifying the depth shortcut study

Start in `depth_shortcuts/`. Use the statistical check to reproduce the reported comparisons from the measured values. Training from scratch is a separate and substantially larger task.

## Check the loss estimates on CPU

The tested environment used Python 3.12 and NumPy 2.5.5. The verifier runs offline once NumPy is installed.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.5.5
python verify.py
```

The expected decisions are **mixed or inconclusive** for the learning advantage and **predominantly scalar recovery** for the secondary intervention, under each of the three overlap rules. The program validates 15 distinct model digests, 5,760 original scores, 720 primary quantities and 486 secondary quantities. Its two calculations use direct paired resampling and row multiplicities. It checks intact restoration and compares against the archived estimates within 10⁻¹². The summary preserves more precision than the article.

- [scores.json](scores.json) contains the design, per-window losses, original case means and independent replay errors for all arms. The two 1B learned replays include the 13 conditions by domain and window. The five original conditions are included in those 13.
- [summary.json](summary.json) contains all three window sets, domain breakdowns, point estimates and intervals. In the training comparisons positive control minus learned values favor learning. In the intervention comparisons positive changes mean damage relative to the same frozen model.
- [split.json](split.json) gives zero-based overlap indices in the 64 validation rows per domain. Evaluation starts at row 16. Exclusions operate on whole windows before resampling. [e6/audit.py](e6/audit.py) scans for exact training matches within individual rows. The offsets do not cross a training row boundary.
- [junctions.json](junctions.json) gives the four endpoint summaries on the same 24 monitoring positions per domain, in embedding, halfway, previous order. Each signal RMS includes the 0.25 factor and its own mixing weight. Divide by the incoming residual RMS, then average ratios across junctions. [e6/source_scale.py](e6/source_scale.py) computes those summaries from the saved float16 states. The released verifier checks the averages. Recomputing activations requires a model run.
- [throughput.json](throughput.json) gives training targets per second as recorded at the last update. In dense, fixed, learned order the rounded 1B values were 4,037, 2,266, 3,271 for seed 61 and 847, 943, 1,012 for seed 62. These are final-segment rates on different devices across seeds, with varying background load, interruptions and scheduling constraints. They do not measure an isolated architecture speedup. Each primary seed kept all three arms on the same device.

The [main comparison](protocols/E6.md) was specified before full training. The [scale controls](protocols/E6-source-controls.md) followed an observation at an intermediate 98M checkpoint. The [group analysis](protocols/E6-group-structure.md) is descriptive. These documents record the sequence of decisions. They were made public with the results and do not constitute a prospective public registry. Primary resampling uses seed 606. The frozen analysis uses seed 61044 and the independent replay’s unrounded scores. Differences in the last digits of shared estimates are expected.

No text, token arrays, model tensors, private logs or device receipts are distributed. The verifier checks the recorded numbers, not the provenance of a physical training run. Replay used the original device for each model and a separate decoder with the same numerical primitives. The code here omits host management, environment logging, unrelated datasets and unrelated training routines. Internal revision identifiers are provenance labels. The public commit pins the files needed for this study.

## Optional data rebuild

Use the six public dataset files at the exact revisions in [sources.json](sources.json), subject to their respective access and use conditions. Save each file under `$PROGRAM_DATA/raw/<dataset basename>/<file>`. For example the English file belongs under `raw/fineweb-edu/sample/10BT/000_00000.parquet`. Check file sizes and SHA-256 digests before processing. Begin with a fresh data root.

```sh
export PROGRAM_DATA="$PWD/data"
export RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=true
python -m pip install tokenizers==0.23.3 pyarrow==26.0.1
python - <<'PY'
import hashlib, json, pyarrow
from pathlib import Path
from e3 import data
from common.early_data import TOKENIZER
pyarrow.set_cpu_count(1)
for entry in json.loads(Path("sources.json").read_bytes()):
    path = data.DATA / "raw" / entry["dataset"].split("/")[-1] / entry["file"]
    with path.open("rb") as f:
        if path.stat().st_size != entry["size"] or hashlib.file_digest(f,"sha256").hexdigest() != entry["sha256"]:
            raise SystemExit(f"Source mismatch at {path}")
if data.build_tokenizer()["sha256"] != TOKENIZER:
    raise SystemExit("Tokenizer digest mismatch")
PY
python -m common.early_data --source text --out slices
```

Train the byte-level BPE on the first 60 million training characters per domain. Withhold every hundredth English document starting at zero. Python uses separate training and validation files, and Welsh uses the source training and test files. The published Python validation source is [CodeParrot Clean Valid](https://huggingface.co/datasets/codeparrot/codeparrot-clean-valid). Append token zero to each encoded document. Each split consists of consecutive disjoint rows of 513 token IDs, which can span document boundaries. Keep the first 32,768 training rows and 64 validation rows per domain. Both the tokenizer and all six slices must match their recorded digests.

## Optional training and replay

The MLX path used version 0.32.4. It requires compatible Apple hardware and ample local storage. Two optimizer and weight slots for a 1B run alone take about 23.2 GiB. Use a separate run directory per arm. The example below runs one actual model. Set the environment variables before starting. The standalone scripts do not schedule jobs or manage device load.

```sh
python -m pip install mlx==0.32.4
export E6_DATA="$PWD/slices/e6"
export STUDIO_JOB_DIR="$PWD/runs/e6-1b-learned-s61"
python -m e6.train --size 1b --arm learned --seed 61 --micro 6 --steps 4096 --hours 36
```

Use seeds 61 and 62 at 1B. The 34m, 98m and 260m sizes use seed 61 only. Each size and seed has dense, fixed and learned runs. The microbatch counts for 34m, 98m, 260m and 1b are 12, 8, 6 and 6 respectively. AdamW uses betas 0.9 and 0.95, weight decay 0.1, global clipping at 1 and a cosine schedule after 204 warmup steps. The 1B peak learning rate is 0.00024. The model stores parameters in float32 and runs its principal matrix products in bfloat16. The same seed sets the training row permutation in every arm. An interrupted run must resume only from its own checkpoint. Only a scored run at 4,096 steps is an endpoint.

To reproduce the independent inference checks, use an empty report destination. The local training script writes the protocol revision marker for the standalone reader. Include `--source-controls` only for the two 1B learned endpoints. Run the comparison on the original device, then inspect the per-case errors. A fresh training run need not produce the exact weights or digests of the original run.

```sh
python -m e6.replay "$STUDIO_JOB_DIR" "$E6_DATA" "$STUDIO_JOB_DIR/replay.json" --seconds 7200 --source-controls
python -m e6.source_scale "$STUDIO_JOB_DIR"
```

The 0.00002 tolerance is per original window within a run. Each independent replay hashes the endpoint and checks that its checkpoint stays unchanged. The additional controls are computed only after the original cases pass. The restored forward pass must reproduce native scores exactly.

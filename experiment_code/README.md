# Memory connections and gate interventions

[Study index](../STUDIES.md) · [E8 paper](../memory_connections/paper.md) · [Control 57 methods note](../gate_eligibility/paper.md) · [Source manifest](manifest.json)

The two studies ask different questions. E8 tests how much the identity of a connection matters after training. Control 57 asks whether exchanging gate settings between two questions changes which answer wins. A change in prediction loss alone cannot establish that a gate selects a record.

## Check the published numbers

Use Python 3.12 from the repository root. The E6 and E8 readers use NumPy 2.5.5 in the selected environment. The Control 57 reader uses the standard library. None needs MLX, training data, model weights or a network connection.

| Study | Saved evidence | What the reader checks |
| --- | --- | --- |
| [E6](../depth_shortcuts/REPRODUCE.md) | [Scores](../depth_shortcuts/scores.json) and [summaries](../depth_shortcuts/summary.json) | Loss contrasts and shortcut interventions |
| [E8](../memory_connections/) | [Window losses and graph choices](../memory_connections/evidence.json) | Paired contrasts, overlaps, repeated conditions and decisions from the saved record |
| [Control 57](../gate_eligibility/) | [Counts by model and suffix length](../gate_eligibility/control57-counts.csv) | Arithmetic and upper bounds on eligible pairs |

```sh
shasum -a 256 -c experiment_code/SHA256SUMS
(cd depth_shortcuts && python3.12 -B verify.py)
python3.12 -I -B memory_connections/reproduce.py memory_connections/evidence.json --sha256 99c679d52c0926c805482c0601c59f9fa15f1bdd9fb34f2fd20fb3e10d93353a
python3.12 -I -B gate_eligibility/control57_ceiling.py
```

The checksums cover the source manifest, the files it lists and the original study files apart from the E6 landing page. Each reader takes the recorded observations as given. None can authenticate the underlying executions.

## E8

Follow the graph from training through inference.

1. [Training loop](e8/main_train.py) and [model](e7/model.py). Two seeds each cover a dense model and six memory variants. The full run uses 4,096 updates, with growth at updates 1,024 and 2,048.
2. [Growth decisions](e8/growth.py). Each step adds four connections. Search takes the candidate with the lowest loss on the first half of a batch. The second half measures the choice without influencing selection. [History reconstruction](e8/main_history.py) checks the resulting assignment.
3. [Interventions](e8/main_train.py) and [separate decoder replay](e8/replay.py). See `controls` for how the trained graph is removed or reassigned. Two condition names can denote the same graph. See [alias checks](e8/review.py) before counting contrasts.
4. [Analysis](e8/analyze.py), [statistical cross-check](e8/check_statistics.py) and [record projection](e8/reduced.py). These describe the original processing. Use the [standalone reader](../memory_connections/reproduce.py) for the public JSON.

For optional reconstruction of the training slices, follow the [E6 source and tokenizer instructions](../depth_shortcuts/REPRODUCE.md#optional-data-rebuild) through tokenizer creation. Keep `PROGRAM_DATA` set to the same absolute directory. Use the two-study builder here for the final slicing step, from the repository root with a fresh output directory.

```sh
(cd experiment_code && python3.12 -m common.early_data --source text --out slices)
```

[Source revisions and digests](../depth_shortcuts/sources.json) identify the six upstream files. Their original access and use terms apply. The builder validates the tokenizer and both sets of slice hashes. The E8 loader uses `E7_DATA` because the study reused the [E7 slice definition](e7/hashes.json). Its local default is `slices/e8` when working inside this directory.

## Control 57

Start with [the text generator and gate bounds](control57/panel.py). The two [decoders](control57/decoder.py) share the [paired intervention schedule](control57/family.py). [Effect calculations](control57/effects.py) define the comparisons and restoration checks. The [count reader](../gate_eligibility/control57_ceiling.py) uses a later, separate calculation. Its upper bound applies to joint success. A donor-only transfer does not require two correct native answers.

## Source boundaries

[The manifest](manifest.json) distinguishes original files, selected definitions and support files reused from the [E6 release](../depth_shortcuts/). Imports are scoped to this directory. The E7 replay excerpt carries over the original domain order. The E7 loader has a portable default path. The Control 57 excerpt retains the synthetic string generator and omits the stored token representation and checkpoint inventory.

The model code uses MLX. The original E8 command line exposes a synthetic fixture only. Full training requires a resource-checking job implementation. Replay and the original analysis expect the corresponding checkpoints and run records. The public package excludes the scheduler, private run records, weights, raw text, token arrays, activations and individual intervention outputs. It supports inspection of the model code and numerical reconstruction at the level of the released evidence.

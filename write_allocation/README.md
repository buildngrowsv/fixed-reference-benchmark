# Which of two values does a model remember?

[Published on Pubroot](https://pubroot.com/ai/llm-benchmarks/swapping-eight-write-weights-switched-which-value-a-transformer-recalled/) · [Paper](paper.md) · [Model and interventions](e9/model.py) · [Data generator](e9/data.py) · [Results](results.json)

In one matched pair both transformers answered every unedited question correctly. Switching off the extra branch left the fixed model at 2,041 out of 2,048 main answers and the adaptive model at 168. Changing the split alone selected a different item. The two write locations were given to the models.

[Submission](https://github.com/buildngrowsv/pubroot-website/issues/649) · [Automated text-only review, 7.6/10](https://github.com/buildngrowsv/pubroot-website/issues/649#issuecomment-7944050737) · [Original evidence](https://github.com/buildngrowsv/fixed-reference-benchmark/tree/c3797659b035ea8d8dd55f2f4025468d4437f627/write_allocation)

## Recount on CPU

From this directory, with Python 3.12 and NumPy 2.5.5, run the following commands. No downloads, model weights or GPU are needed for the recount.

~~~sh
python reproduce.py
python -m unittest e9.test_software.Test.test_reader e9.test_software.Test.test_rule
~~~

The reader checks the training and evaluation manifests, initial parameter digest pairing, replay digests, all aggregate metrics and the registered bootstrap. The reported counts for the target and unrelated questions have denominator 1,024 per row. Family counts have denominator 256. Files use the name `static` for the fixed arm. Each archive contains all 4,096 test rows, with eight adjacent rows per family. The order is dictionary, cue, then question, with the question changing fastest. Even zero-based family numbers use the short delay.

| Array | Dimensions | Meaning |
| --- | --- | --- |
| winner | 17 × 4096 | Highest-scoring class ID before enforcing the tie rule |
| top_gap | 17 × 4096 | Highest score minus runner-up, zero for ties |
| margin | 17 × 4096 | Required class score minus strongest competitor. Opposite donors and crossed replacements use the intervened label |
| share | 4096 × 8 | Original first-value allocations. Donor indices are in the model file |
| native_loss | 4096 | Unedited cross-entropy per row |

The companion JSON for each arm gives 768 rows of mean training loss, batch accuracy, global gradient norm and learning rate. Results include SHA-256 digests of original per-condition score arrays. A separate calculation compared the original scores and exact replay before export. The public data let readers reproduce the counts and check digest equality. They do not include full logits, weights, optimizer files, or private scheduling records.

## Train an independent copy

The original run used Apple silicon, a GPU, MLX 0.32.4, Python 3.12.16 and NumPy 2.5.5. Install MLX and NumPy in an isolated environment first. The full command trains four models in order, writes midpoint and final checkpoints, and refuses an existing output folder. Allow several GiB of disk and sufficient unified memory. Numerical results may vary with software and hardware.

~~~sh
python train.py new-output-directory
~~~

The model, dense blocks, optimizer step, data, scoring, software checks, checkpoint functions and execution loop are copied from the frozen source. The standalone launcher replaces the machine-specific queue, paths, process checks and cap with a new output directory and elapsed-time check. It keeps the 24 GiB MLX allocation bound. The shared model module contains additional architectures. Only the dense block is used here. The software shape test requires MLX. The committed evidence is a record of the original run and is separate from any new run.

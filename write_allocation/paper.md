# Swapping eight write weights switched which value a transformer recalled

## Abstract

Two transformers trained from identical weights answered all 4,096 held-out questions correctly. Disabling an extra memory path left one at 99.66% on the instructed lookup and the other at 8.20%. What had the second model learned to do with that path? We trained four 39.75-million-parameter models on synthetic instructions, with a fixed or input-dependent split of a constant weight between two known value positions. All models retained full causal attention. For each of two initializations, swapping just eight scalar allocations in the adaptive model made it report the opposite value while keeping a separate answer correct. The effect persisted when both candidate embeddings in the path were replaced by values absent from the text. Both adaptive models passed every required test in all 512 held-out families. The interface and candidate positions were supplied. These results isolate a learned selection rule inside that interface and show why identical task scores can conceal different mechanisms.

## A concrete example

On the first held-out example, the text offered **12** and **21**. A separate record contained **22**. The dictionary and cue specified the first offer. The adaptive model from seed 91093 answered 12. We kept the entire input unchanged and copied eight numbers from a run with the opposite dictionary. The answer became 21. The separate question still returned 22.

Then we changed just the two embeddings fed into the extra path to **3** and **9**. Neither symbol was in the text. With the model's original weights for the two offers it answered 3. With the opposite allocation it answered 9. Restoring the unedited computation recovered the original 32 scores exactly.

The matched fixed model also answered 12 initially. It kept answering 12 under the dictionary swap and gave 9 for both allocations of the replacement pair. This is the first family in the released data, with no selection by confidence.

## What the intervention tests

Input-dependent retention is an established design choice. [Gu and Dao](https://arxiv.org/abs/2312.00752) condition state transitions on inputs. [Arora and colleagues](https://arxiv.org/abs/2312.04927) show why strong results on synthetic recall deserve caution when moving to language. Our test uses the logic of [interchange interventions](https://arxiv.org/abs/2106.02997). If a signal represents which value to select, moving it between runs should produce the answer implied by the donor's instruction applied to the recipient's values.

Two things can confound that interpretation. A change in total weight might simply turn up the entire path. Or a model might return an answer it could already see in ordinary attention. We held the scalar total fixed in each group and independently changed the contents available through the branch. The crossed test asks whether the model can use the **same selector on different contents**.

## Design

Each sequence has 32 positions. Two symbols specify a dictionary in either order. A cue matches one symbol and selects that position in a subsequent pair of distinct values. A third distinct value supplies the answer to an unrelated question. There is one question per sequence, at zero-based index 15 or 31. The answer vocabulary contains 32 values. A lookup program that follows the dictionary solves the task exactly.

A family contains all eight combinations of dictionary order, cue and question for one triple of values. We trained on 6,144 ordered triples, or 49,152 sequences. For testing we held out 512 unordered triples, excluding every permutation from training. Both initializations saw the same examples. Each delay has 256 families and 1,024 questions of each kind. The held-out values are familiar symbols in new combinations. A second implementation reconstructed both manifests before training.

All models had 39,751,680 parameters, eight width-640 blocks and unrestricted causal attention. After block four the adaptive model projects the cue state into eight sigmoid weights. The cue precedes both values. Each group receives its own first-value weight p and a second-value weight 1 − p. The model combines the corresponding slices of the two normalized token embeddings. It adds 0.65 times that combined vector at the question before the last two blocks. The branch is computed as a weighted mixture, with no recurrent state update across examples.

The fixed model uses the same projection on a vector of ones. Its eight allocations can change during training and stay constant across examples at inference. Parameter counts match, effective flexibility differs. Both start at equal allocation. Within each seed we matched initial parameter digests, examples, order and optimizer schedule. Each model received 768 updates with batches of 64, optimizing only answer cross-entropy. No selector labels, checkpoint selection or retries. The adaptive model ran first for 91071 and second for 91093.

## Criteria fixed before training

We scored all 17 conditions per row. All winners had to be unique among 32 classes. Every family remained in the denominator.

* **Transfer** required correct native answers, unchanged answers with a donor of identical meaning, and the opposite selection with each of three donors. We changed the dictionary alone, the cue alone, or took the opposite cue from another family at the same delay. Reversing both dictionary and cue preserved meaning. The unrelated answer had to stay correct throughout.
* **Binding** crossed two alternative first values with two alternative second values and two allocations. All four alternative symbols were distinct and missing from the input. Every combination had to yield the selected replacement on the main question and the original third value on the other question.
* **Joint success** required both tests in the same family. Exact replay and restoration were separate integrity checks. Equal allocation and a disabled branch were descriptive interventions.

Each adaptive run had to reach 90% on each native question and 70% complete native families at each delay. The required joint rate was at least 50%, with a paired lower 95% bootstrap endpoint above a 30 percentage point difference from fixed. The fixed control had to show zero transfers. A fixed allocation is identical across donors by construction, so its zero transfer checks the intervention implementation. It supplies no evidence of superiority by itself. Both seeds and both delays had to qualify separately.

## Results

Counts for main questions are out of 1,024 per row. Every model answered all 1,024 unrelated questions correctly in every condition. Loss is mean native cross-entropy over both questions in natural log units. Equal sets every weight to one half. Off disables only the extra path.

| Seed | Allocation | Delay | Native | Equal | Off | Loss |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 91071 | Adaptive | Short | 1,024 | 517 | 145 | 0.000000415 |
| 91071 | Adaptive | Long | 1,024 | 512 | 105 | 0.000000404 |
| 91071 | Fixed | Short | 512 | 509 | 512 | 0.380567 |
| 91071 | Fixed | Long | 512 | 511 | 511 | 0.380382 |
| 91093 | Adaptive | Short | 1,024 | 509 | 105 | 0.000000574 |
| 91093 | Adaptive | Long | 1,024 | 524 | 63 | 0.000000587 |
| 91093 | Fixed | Short | 1,024 | 1,024 | 1,019 | 0.003513 |
| 91093 | Fixed | Long | 1,024 | 1,024 | 1,022 | 0.003789 |

Counts below are complete families out of 256 **at each delay**. The short and long counts were identical.

| Seed | Allocation | Native | Transfer | Binding | Joint | Joint failures |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 91071 | Adaptive | 256 | 256 | 256 | 256 | 0 |
| 91071 | Fixed | 0 | 0 | 0 | 0 | 256 |
| 91093 | Adaptive | 256 | 256 | 256 | 256 | 0 |
| 91093 | Fixed | 256 | 0 | 0 | 0 | 256 |

All four paired differences were 100 percentage points. Each 10,000-draw family bootstrap returned [100, 100] percentage points because every observed difference was identical. Resampling cannot quantify unseen failures at that boundary or uncertainty across training seeds. The two runs reused the same test families.

## What changed inside the models

The most informative comparison is seed 91093. Both models solved every native question. Removing the branch left the fixed model with 2,041 correct target answers out of 2,048 and the adaptive model with 168. More selectively, equalizing the two contributions retained all 2,048 correct answers for fixed and 1,033 for adaptive. Swapping the learned allocation in the adaptive model selected the alternative on every target question. The same-meaning swaps and independent record constrain explanations based on general disruption.

In a descriptive check after scoring, the mean weight on the requested value was 76.29% for 91071 and 76.26% for 91093. Every individual group favored that value, with weights across the two runs ranging from 75.87% to 76.69%. The eight groups may be implementing a single shared decision. We did not test whether a single scalar suffices.

## Limits and next test

The architecture supplies the candidate positions, timing, complementary weights and read location. The learned behavior is how to use this interface given an instruction. It does not establish spontaneous wiring, a necessary role for eight groups, an advantage on natural language or a general need for the branch. Fixed seed 91093 demonstrates an alternative solution. Fixed seed 91071 finished at 50% main accuracy, so two seeds are inadequate to estimate a typical training benefit.

Constant scalar weights in sum still allow the norm and direction of the mixture to change. Equalizing or removing the path can move the model outside training conditions. The donor exchanges keep the allocations within observed values, while replacement inputs deliberately introduce a conflict with the text. These observations establish causal sensitivity at a designed interface. They leave open whether the downstream computation decodes an instruction or simply reads the stronger embedding.

The next discriminating test would give the model several plausible write locations, vary their positions, and withhold the correct addresses. A transferable instruction that selects new contents at unseen locations would extend this result beyond the fixed pair. A failure would locate the evidence more narrowly in the supplied geometry.

## Reproduction

The evidence package includes the generator, independent dictionary reader, model, optimizer loop, training histories and derived per-row outcomes. A separate CPU implementation checked all saved scores, the training records, split hashes and the paired decisions. This is an independent calculation on the same runs. There was no independent replication by another lab.

# When a memory gate test cannot succeed

**A feasibility check for paired retrieval experiments, illustrated with eight early language models**

Suppose a model sees two assignments and we ask for the value of each variable in turn. If it gives the same answer twice, how much can an intervention tell us about its ability to switch between records? Across eight models, the same value stayed ahead when the requested key changed in 1,976 of 2,048 pairs. Swapping the models' own memory gate settings between questions changed 1,112 of 4,096 prediction margins and never reversed a strict preference.

Our joint criterion required at least 26 successful pairs per model and suffix length. At most four pairs were eligible in any such group, even assuming perfect subsequent interventions. We derive the limit from unedited answer counts. The accompanying data reproduce this calculation. The intervention outcomes are recorded observations from the study.

## Two different questions about wiring

An [earlier study](https://github.com/buildngrowsv/fixed-reference-benchmark/blob/09466dd7bf706f57f482f73724f0bad51499a7d1/memory_connections/paper.md) found that reassigning the senders of memory signals raised mean prediction loss more than removing the memory branch in twelve early decoders. A model could adapt to a fixed source without choosing what to retrieve on each question. Here we asked whether changing just the strengths of those signals would shift preference toward the record requested by another question.

We took eight 1.04-billion-parameter models at training update 4,096. They had gained connections in two stages, before updates 1,024 and 2,048. In four models, the training procedure selected connections by loss. The other four received randomly assigned connections. Each policy covered two memory settings, uniform and varied update rates, and two training seeds, 71 and 72. At the midpoint of twenty blocks, eight groups of 256 channels each received a normalized trace from an assigned sender. A learned sigmoid gate scaled each contribution at each position. All models stayed frozen.

## Asking for both records

Each prompt contained two Python-style assignments with distinct single-letter keys and distinct digits. One question requested the first displayed key and the other requested the second. Each prompt ended in a request to print a variable, followed by a comment introducing its output. We compared the next-token logits of the two displayed values, each including a leading space. Accuracy here refers to this forced choice between two digits. A strict preference reversal requires one value to lead before exchange and the other to lead afterward. Changes into or out of a tie can change a margin without meeting that definition. Each model saw the same 128 pairs with four tokens after the requested key and another 128 with sixteen. Wording and examples differed across lengths, so this comparison cannot isolate delay.

A reader that finds the requested key gets both answers right. Always copying the last value earns 50% accuracy and gets zero pairs completely right. This distinction is why we counted paired successes. The unedited outcomes were as follows.

| Outcome within a pair | Count |
| --- | ---: |
| Both answers correct | 21 |
| Same strict preference for both questions | 1,976 |
| Both answers strictly wrong | 22 |
| At least one tie | 29 |
| Total | 2,048 |

Across questions, 2,035 of 4,096 answers were correct (49.68%). Ties counted as failures. The repeated prompts across models make pooled counts descriptive. Each model faced the decision separately.

## Local use and transfer

Let F(i,g) be the first value's logit minus the second's when question i uses gate vector g. Let a and b denote the eight gate strengths at the final prompt position for questions one and two, respectively. For each question we held its text, incoming state, traces, wiring and gates at earlier positions fixed. We exchanged a and b without amplification. We measured three differences.

- D = F(1,a) − F(2,b), the unedited difference.
- G₁ = F(1,a) − F(1,b), the gate effect at question one.
- G₂ = F(2,a) − F(2,b), the gate effect at question two.

The local-use criterion required two correct unedited answers and both G values to be at least 0.01 logit and at least one tenth of D. A change in F alone can occur even if the same answer stays ahead.

For transfer we took the difference between the gates for two questions in a separate document with disjoint keys and values. In each display order we subtracted the vector for the second displayed record from the vector for the first. We also tested each order with the same query strings and new stored keys so that neither request matched. We placed opposite signed edits around the midpoint of a and b. For each recipient question we reduced the contrasts as needed to equalize the distance between the two resulting updates across donor conditions. Each distance was bounded by the recipient's own exchange and by what all four donor contrasts could supply within the gate limits. Equal separation still allows individual update lengths to differ.

For both recipient questions and both donor orders, adding the matched contrast had to raise F above its value at the midpoint. Subtracting that contrast had to lower F below the same reference. Their signed separation had to exceed the absolute separation for the missing-key control by at least 0.01 logit. Transfer did not require correct unedited answers.

We required the same pair to pass both tests in both physical row orders. A second decoder independently implemented the forward pass on each checkpoint. The two readers shared the intervention schedule and some summary code. A preliminary untrained implementation failed a row-order check. Before trained evaluation we fixed the layout in both readers, appending zero hidden states after the prompt to reach 32 positions. Causal attention and the memory filter prevent these states from feeding into the real prompt. The decoders used BF16 projections and FP32 residuals. Agreement therefore cannot rule out limitations shared by the task or numerical precision. The run records show exact matches when replaying the original gates and restoring the unedited prompt. We counted each pair once per model.

**No pair met the full criterion for local use, for transfer or for their conjunction.** The run records show positive separation for all signed edit pairs. The transfer criterion could have succeeded even for a recipient that initially chose the wrong answer. Failure of the joint test alone would tell us nothing about transfer.

The original reversal measure counted correct answers that became strictly incorrect. The count was zero. A separate descriptive check counted strict reversals in either direction, also zero. The table uses this broader definition. We report changed margins and these reversals from the original row order of the first decoder after the agreement checks. A changed margin means that F changed by any nonzero amount at the recorded precision. This includes changes into or out of ties.

## A bound available before any gate exchange

For each checkpoint, the original decision required at least 96 correct answers to each question out of 128 pairs, at least 26 joint successes per suffix length, and a lower 2.5th percentile above 10% for the smaller joint rate across lengths in 10,000 paired whole-family resamples. We resampled complete pairs within each length and used common draws across models. The broad claim required all four search models to pass. With zero joint successes in every group the lower percentile was zero everywhere.

The following feasibility calculation was developed after the experiment. For N pairs with c₁ and c₂ unedited correct answers on the two questions, the count B correct on both satisfies

    max(0, c₁ + c₂ − N) ≤ B ≤ min(c₁, c₂).

Every joint success must be one of those B pairs. Consequently no change confined to the intervention can raise the joint count above B. Meeting the two unedited accuracy requirements alone would also force B to be at least 96 + 96 − 128 = 64.

Could ties have hidden enough correct pairs? In every group the number of tied questions equaled the number of pairs containing a tie. Each such pair had exactly one tie. Write S for the number with the same strict preference twice. Those pairs each contribute one correct answer. The B pairs contribute two each. The remaining c₁ + c₂ − S − 2B correct answers belong to tied pairs. Resolving every tie favorably could therefore raise the count correct on both to at most c₁ + c₂ − S − B.

| Rates, placement and seed | Four tokens, observed | Four tokens, favorable | Sixteen tokens, observed | Sixteen tokens, favorable |
| --- | ---: | ---: | ---: | ---: |
| Uniform search 71 | 2 | 7 | 0 | 0 |
| Uniform search 72 | 1 | 1 | 0 | 1 |
| Varied search 71 | 0 | 0 | 0 | 0 |
| Varied search 72 | 4 | 5 | 2 | 2 |
| Uniform random 71 | 3 | 5 | 1 | 2 |
| Uniform random 72 | 4 | 6 | 2 | 3 |
| Varied random 71 | 0 | 0 | 0 | 0 |
| Varied random 72 | 1 | 2 | 1 | 4 |

Even the most favorable bound is seven, well below 26. The joint test could not establish a gate mechanism in these models on these prompts. The absence of strict reversals describes this junction and task. It leaves open whether gates participate in tasks the models already solve.

For a future comparison, first test the unedited model on independent examples. Ask whether the preferred answer follows both a change of key and a reassignment of values while surviving reversal of display order. Fix the qualification rule in advance, report every model that fails it, then retain all examples on the separate intervention panel. A steering test that permits incorrect unedited answers can still be informative when a joint test is infeasible.

## Checking the arithmetic

Save [the count table](control57-counts.csv) and [the reader](control57_ceiling.py) in the same directory and run the following command with Python 3.12.

```sh
python3.12 -I -B control57_ceiling.py
```

The reader uses the standard library and verifies the table digest. It reports totals and the observed and favorable ceilings for each model and suffix length. The table has one row per model and length. First and second follow display order. Changes and strict reversals compare the original and exchanged gates. Recipient, transfer and joint are recorded counts. The reader checks arithmetic conditional on those counts. It cannot authenticate the model runs, reconstruct individual predictions, verify the reported restoration or delivery checks, or independently measure gate effects.

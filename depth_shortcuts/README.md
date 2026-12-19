# A fixed multiplier recovered over 91% of the loss penalty from removing learned depth shortcuts

Two early-trained language models with 1.04 billion parameters depended on learned connections to earlier layers. Removing four shortcut junctions raised next-token loss by 0.1772 and 0.1785 nats. Yet an intervention that discarded every shortcut message and kept only the fixed multiplier on the residual stream recovered 92.1% and 91.4% of that penalty. Preserving each live junction’s output length while discarding its change of direction brought loss within 0.0026 nats of the intact models. Neither learned model beat its dense control. These results separate a trained model’s dependence on a junction from the benefit of adding it. They leave open whether different inputs need different gains.

## What did the network learn to use?

A shortcut lets a later layer consult an earlier representation. We wanted to know whether a decoder trained with several possible shortcuts would learn which ones to use, and whether the resulting connections helped it predict text.

An initially compelling result was easy to misread. Removing the learned junctions raised loss by about four times as much as removing the fixed ones in their respective models. But removing a junction also changed the scale of the signal moving down the ordinary path. The distinction matters because the next block receives the combined signal.

![Extra loss in the two models after removing a junction, retaining its multiplier, preserving its magnitude or preserving its direction.](interventions.svg)

## One junction, two changes

The main comparison used two initializations, seeds 61 and 62. Each had three models trained from scratch in the same data order. The dense model used the ordinary residual stream. The fixed model also mixed in three earlier states with equal weights. The learned model started with those equal weights and optimized them.

At the entrance to blocks 5, 9, 13 and 17, let **x** be the incoming vector. After *i* completed blocks, the three sources were the token embedding, the output of block *i/2*, and the output of block *i−1*, all at the same position. Their weighted sum **z** entered the junction as

`y = 0.75 x + 0.25 z`.

Each group of 64 channels had its own three weights, computed by applying softmax to eight times its learned logits. That added 384 parameters to a 1,037,649,920-parameter decoder. The model kept these weights at inference. They were constant across inputs, while the vectors they combined varied with context. We chose both multipliers in advance.

[Attention Residuals](https://arxiv.org/abs/2603.15031) uses input-dependent weights over previous layers. Our simpler experiment keeps the source depths and post-training weights fixed. [DeepNet](https://arxiv.org/abs/2203.00555) also studies the scale of residual connections, in the setting of stabilizing deep transformers. Here we intervened after training to separate two explanations for the same loss increase.

## Did learning the weights improve prediction?

The 20-block, width-2,048 decoders used pre-normalization, rotary position embeddings, SwiGLU and an 8,192-entry byte-level BPE tokenizer. Each update processed eight windows each of [FineWeb-Edu English](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), [CodeParrot Python](https://huggingface.co/datasets/codeparrot/codeparrot-clean) and [FineWeb-2 Welsh](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2). Each model received 4,096 updates, or 50,331,648 target tokens. This was an early-training test.

Mean loss in nats per target token, lower is better.

| Seed | Dense | Fixed shortcuts | Learned shortcuts |
| --- | ---: | ---: | ---: |
| 61 | 3.04019 | 3.04848 | 3.04999 |
| 62 | 3.04104 | 3.04659 | 3.04215 |

We required a reduction of at least 0.01 nats against both controls in both seeds, with all lower 95% bounds above zero. The reverse decision used the symmetric rule. Neither criterion held.

| Control loss minus learned loss | Seed 61, 95% interval | Seed 62, 95% interval |
| --- | ---: | ---: |
| Dense | −0.00980 [−0.01422, −0.00552] | −0.00112 [−0.00557, 0.00325] |
| Fixed | −0.00150 [−0.00621, 0.00315] | 0.00444 [−0.00010, 0.00901] |

Single-seed diagnostics at approximately 34M, 98M and 260M parameters gave dense-minus-learned differences of −0.00718, 0.00470 and 0.00946 nats. The sign changed across sizes. These runs do not establish a scaling trend.

## What broke when the shortcuts were removed?

A preliminary observation on the monitoring split of a smaller model motivated a secondary analysis. We fixed its tests before either large learned model reached its endpoint. We froze both 1B models and changed all four junctions at once. Every norm below is the Euclidean norm across the hidden channels of one token. We recomputed the local vectors along each altered forward pass.

| Intervention | Vector passed forward | Extra loss, seed 61 | Extra loss, seed 62 |
| --- | --- | ---: | ---: |
| Remove the entire junction | x | 0.17719 | 0.17851 |
| Keep the fixed multiplier alone | 0.75 x | 0.01394 | 0.01532 |
| Keep magnitude only | x scaled to the length of y | 0.00257 | 0.00220 |
| Keep direction only | y scaled to the length of x | 0.18596 | 0.18764 |
| Restore the intact junction | y | 0 | 0 |

The fixed multiplier recovered **92.1%** [90.9%, 93.2%] and **91.4%** [90.1%, 92.7%] of the removal penalty. We computed this fraction as one minus the multiplier-only loss increase divided by the full removal loss increase. Both estimates exceeded the secondary threshold of 75%, with lower bounds above 50%. The denominator in each case is the loss penalty for removing a junction from an already trained model.

The message still mattered. Discarding it while retaining the multiplier cost 0.01394 [0.01241, 0.01547] and 0.01532 [0.01357, 0.01703] nats. Preserving the live magnitude reduced those costs in every domain. The remaining mean penalties were 0.00257 [0.00207, 0.00307] and 0.00220 [0.00172, 0.00266] nats. That intervention still computes the shortcut, so it establishes no computational saving.

## Why a large weight can be misleading

The embedding received 79.3% and 78.3% of the mean mixing weight. Yet its weighted contribution had only 0.079% and 0.081% of the incoming signal’s root mean square size on 72 monitoring positions, averaged across the four junctions. Zeroing that term without redistributing its weight changed endpoint loss by just 0.000031 and 0.000007 nats. Dropping the middle-depth term cost 0.00840 and 0.00937.

Rotating the three source assignments increased loss by 0.11994 and 0.11908 nats. Reversing channel-group order cost only 0.00015 and 0.00006. Even equalizing all weights cost 0.06130 and 0.06219. In contrast, removal in the separately trained fixed models cost 0.04405 and 0.04095. The changes differ in size as well as meaning. A small effect of reversing similar groups gives weak evidence about whether specialization is necessary.

One plausible interpretation is that assigning more weight to a low-amplitude source let the model reduce the stronger contributions. We cannot infer a deliberate control policy from those coefficients. The 0.75 multiplier was built in, and the model could simply have adapted to it. A follow-up could exchange gain sequences between inputs while comparing them with each input’s own recording and a fixed gain profile by depth and token position.

## Checks and limits

We kept 16 monitoring windows per domain separate from the final 48. We paired models on the same 144 evaluation windows, weighted domains equally and resampled whole windows within each domain 10,000 times. Intervals quantify variation across windows. They do not capture variation across training seeds, and adjacent windows may share a document. None of the 513-token evaluation rows occurred intact in training. Excluding the five windows with a 64-token match, or the sixteen with a 32-token match, preserved both decisions.

A separate decoder replayed 5,760 original window scores across 15 models. The largest absolute difference was below 0.00000060 nats, within the prespecified 0.00002 tolerance. Restoring the original computation reproduced the intact scores exactly. A second implementation checked 720 primary estimates and interval values and 486 secondary quantities. The checks share arithmetic libraries and are computational replications by the same project.

The study does not test reasoning, larger data budgets, learned endpoints or the value of training a model with attenuation alone. The strongest result concerns how these two trained decoders respond to an intervention.

## Reproduce the results

Run `python verify.py` in the study directory with Python 3.12 and NumPy 2.5.5. The [verification guide](REPRODUCE.md) covers the [per-window scores](scores.json), [full results](summary.json), [primary protocol](protocols/E6.md), [secondary protocol](protocols/E6-source-controls.md) and optional training procedure. The CPU check needs no training text or weights.

[Published on Pubroot](https://pubroot.com/ai/llm-benchmarks/a-fixed-multiplier-recovered-over-91-of-the-loss-penalty-from-removing-learned-depth-shortcuts/) · [Submission and AI review](https://github.com/buildngrowsv/pubroot-website/issues/630) · [Pinned evidence](https://github.com/buildngrowsv/fixed-reference-benchmark/tree/8b85e20a3cb82430e8269faa3b9b1a410194f7df/depth_shortcuts)

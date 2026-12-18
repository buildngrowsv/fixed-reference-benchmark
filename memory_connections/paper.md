# Reassigning trained memory connections hurt prediction more than removing them

**A controlled study of connection placement during early training**

## Summary

Across twelve trained decoders, changing the assignment of senders to memory inputs raised average prediction loss more than removing the memory branch. We observed this pattern after evaluation. This ordering survived both overlap exclusions. The effects were small. Relative to the intact model, reassignment raised mean loss by 0.00058 to 0.00104 nats per prediction. Even models that received randomly assigned connections showed this pattern.

We also asked whether a model can place new connections better by testing alternatives on training examples. We compared selection by loss against random placement at the same two growth steps. The benefit of selection was smaller with varied memory timescales than with a single common timescale in both seeds. Both primary intervals for this difference included zero. Neither direction met the registered standard, and varied search failed the practical improvement test. The perturbation results support sensitivity to the installed routes. Whether the models use their gates to select information for a particular question remains open.

## What was varied

Each of fourteen 1.04-billion-parameter decoders had 20 blocks and hidden width 2,048. Twelve had a memory branch after block ten. The other two were dense baselines. The attention and feed-forward layers remained dense in every model.

The branch split each token's hidden vector into eight groups of 256 channels. Each sender formed a trace by adding a fraction α of its current activation to (1 − α) times its previous trace, starting at zero for each context. A receiver added one eighth of its assigned trace, scaled by the ratio of receiver to trace root mean square and multiplied by its own learned, token-dependent sigmoid gate. Both root mean squares included 0.00001 inside the square root. With uniform memory, α was one half for every sender. With varied memory, two senders each had α of 1/16, 1/4, 3/4 or 15/16. The mean stayed at one half.

The question concerned placement at the moment of growth. Related work includes [RigL](https://proceedings.mlr.press/v119/evci20a.html) and [GradMax](https://arxiv.org/abs/2201.05125). Search and scheduled random growth shared the same number of connections, growth times and distribution of distances around a ring. The fixed policy let us compare two ways of reaching the same final graph. Each of the two memory settings used three policies.

- **Fixed** started with all eight connections.
- **Scheduled random** started with none and opened four receivers before each of updates 1,024 and 2,048. It installed the same randomly assigned final graph as fixed within a seed.
- **Search** used the same schedule. At each opening it chose the lowest-loss assignment among four offers involving identical sets of senders and receivers. None changed existing connections.

Each complete graph assigned exactly one sender to each receiver and used each sender once. Two connections spanned two groups, four spanned three and two spanned four. We enumerated valid permutations, then selected a pair of four-option menus whose sixteen combinations all satisfied these constraints. Index zero in each shuffled menu was the preassigned option. Search took the first minimum. All connections, gates and memory dynamics remained in place at evaluation.

Each model trained for 4,096 updates on the same within-seed sequence of 24 windows per update with 512 prediction targets per window. We used AdamW with coefficients 0.9 and 0.95 and weight decay 0.1. The learning rate reached 0.00024 at update 204 and then decayed by a cosine schedule to 0.000024. We clipped the gradient norm at one after averaging six microbatches. We used an 8,192-token BPE vocabulary and three domains, English, Python and Welsh. With zero-based indexing, training used rows 32,768 through 65,535 of each training stream. Evaluation used rows 64 through 127 of each validation stream. The first sixteen validation rows per domain were reserved for monitoring. The remaining 48 per domain supplied the 144 final evaluation windows.

Search scored the offers on the first twelve incoming training rows, four per domain. We recorded the loss difference from option zero on the other twelve after committing to the choice. Every branch model evaluated the offers, including those whose choices were fixed in advance. Each model trained on the original batch once. Each branch model thus used 98,304 extra forward targets for selection and diagnostics, or 0.195 percent of its 50,331,648 gradient targets. The full study used 704,643,072 gradient targets and 1,179,648 extra forward targets.

## Registered comparisons

Loss is the mean of three equally weighted domain means in nats per prediction. Lower is better. Gain is scheduled random loss minus search loss. The interaction is varied gain minus uniform gain. We fixed the comparison rules internally before the main runs. We used 10,000 paired resamples of whole windows within each domain, with common draws across conditions and random seed 808. Intervals describe variation across evaluation windows conditional on the fitted models. Two seeds provide little information about variation across training runs.

For a positive decision, both seeds needed an interaction and a varied gain of at least 0.005, with both lower 95 percent bounds above zero. For the reverse decision, each seed needed an interaction of at most −0.005 with its upper bound below zero and a uniform gain of at least 0.005 with its lower bound above zero. For practical improvement, varied search needed to beat both dense and varied fixed by at least 0.01 with positive lower bounds in both seeds.

| Intact loss | Seed 71 | Seed 72 |
| --- | ---: | ---: |
| dense | 2.993274 | 2.996211 |
| uniform-fixed | 2.989243 | 2.991014 |
| uniform-random | 2.992162 | 2.996425 |
| uniform-search | 2.991515 | 2.987298 |
| varied-fixed | 2.991669 | 2.990257 |
| varied-random | 2.988414 | 2.989313 |
| varied-search | 2.994369 | 2.985583 |

| Contrast with 95% interval | Seed 71 | Seed 72 |
| --- | ---: | ---: |
| Interaction | -0.006602 [-0.013450, 0.000327] | -0.005397 [-0.011294, 0.000406] |
| Varied gain | -0.005955 [-0.010776, -0.000915] | 0.003731 [-0.000803, 0.008227] |
| Uniform gain | 0.000647 [-0.004244, 0.005542] | 0.009128 [0.004384, 0.013745] |
| Varied fixed minus scheduled random | 0.003255 [-0.001401, 0.007877] | 0.000943 [-0.003528, 0.005606] |
| Uniform fixed minus scheduled random | -0.002919 [-0.007880, 0.002066] | -0.005411 [-0.009881, -0.000992] |
| Varied fixed minus varied search | -0.002700 [-0.007487, 0.002118] | 0.004674 [0.000527, 0.008929] |
| Dense minus varied search | -0.001095 [-0.005875, 0.003707] | 0.010629 [0.006030, 0.015181] |

The seed 72 search model with varied rates beat dense by 0.010629, but beat varied fixed by only 0.004674. In seed 71 it lost to both. The contrast against scheduled random also changed sign between seeds. Uniform search had a larger estimated benefit than varied search in each seed. Neither interaction interval ruled out zero. **The primary interaction is unresolved and practical improvement was not established.**

We repeated the comparisons after excluding endpoint rows with an audited 64-token training match, then with a 32-token match. These checks retained 142 and 137 of the original 144 windows respectively, keeping equal domain weights. They only address exact within-window overlap. Neither changed the decision.

| Panel | Seed | Varied gain | Uniform gain | Interaction with 95% interval |
| --- | ---: | ---: | ---: | ---: |
| exclude64 | 71 | -0.006334 | 0.000788 | -0.007122 [-0.014039, -0.000072] |
| exclude64 | 72 | 0.004267 | 0.009261 | -0.004993 [-0.010935, 0.000851] |
| exclude32 | 71 | -0.006284 | 0.001410 | -0.007695 [-0.014874, -0.000280] |
| exclude32 | 72 | 0.004029 | 0.010011 | -0.005981 [-0.012140, -0.000120] |

## What happened when we changed the wiring at inference

We evaluated each branch checkpoint again after switching the branch off, restoring the preassigned graph or advancing each menu choice by one modulo four. In the varied models we also equalized all update fractions or shifted their placement cyclically. The next table gives the loss change from intact evaluation. Positive values mean worse prediction.

| Seed and policy | Off | Preassigned | Reassigned | Uniform rates | Shifted rates |
| --- | ---: | ---: | ---: | ---: | ---: |
| 71 uniform-fixed | 0.000299 | 0.000000 | 0.000712 | — | — |
| 71 uniform-random | 0.000319 | 0.000000 | 0.000700 | — | — |
| 71 uniform-search | 0.000513 | 0.000777 | 0.000579 | — | — |
| 71 varied-fixed | 0.000117 | 0.000000 | 0.000731 | 0.000036 | 0.000120 |
| 71 varied-random | 0.000651 | 0.000000 | 0.001023 | 0.000121 | 0.000177 |
| 71 varied-search | 0.000474 | 0.000453 | 0.000954 | 0.000115 | 0.000160 |
| 72 uniform-fixed | 0.000465 | 0.000000 | 0.000859 | — | — |
| 72 uniform-random | 0.000337 | 0.000000 | 0.000838 | — | — |
| 72 uniform-search | 0.000469 | 0.000297 | 0.001000 | — | — |
| 72 varied-fixed | 0.000648 | 0.000000 | 0.000780 | 0.000133 | 0.000249 |
| 72 varied-random | 0.000434 | 0.000000 | 0.000625 | 0.000114 | 0.000175 |
| 72 varied-search | 0.000428 | 0.001036 | 0.001036 | 0.000190 | 0.000237 |

The ordering of reassignment and removal is a descriptive observation made after evaluation. All twelve reassignment estimates exceeded the corresponding removal estimates. The individual 95 percent intervals for reassignment versus intact excluded zero in all twelve models. The intervals do not test reassignment versus removal directly. These models share windows, data orders within seed and architectural choices. The counts do not constitute twelve independent replications or a multiple-testing correction.

A receiver trained alongside a particular sender could adapt to the distribution of incoming messages. A different sender could then interfere more than silence. The same ordering in the assigned graphs makes that explanation plausible without assuming the model discovered superior wiring. Reassignment changes the message and can also change the resulting residual length. This intervention does not isolate a control signal, establish feedback or demonstrate a general benefit from structural complexity.

The preassigned graph coincided with the intact graph in the eight fixed or scheduled random models. In varied search at seed 72 it coincided with reassignment. We retained all 62 labels for auditing and counted 53 distinct within-checkpoint conditions. Equal treatment required identical operations, sender assignments and window results.

## Choices and accounting

Search options are zero-based. The held diagnostic is chosen loss minus option-zero loss on the half of the incoming batch withheld from selection. Fixed and scheduled random always used option zero, so their two diagnostic differences were exactly zero. The dense controls made no choices. The diagnostic rows later participated in training.

| Seed and policy | Choice 1 | Choice 2 | Held difference 1 | Held difference 2 |
| --- | ---: | ---: | ---: | ---: |
| 71 uniform-search | 3 | 1 | 0.000407 | -0.000323 |
| 71 varied-search | 2 | 0 | -0.000357 | 0.000000 |
| 72 uniform-search | 0 | 2 | 0.000000 | 0.000092 |
| 72 varied-search | 3 | 3 | 0.000582 | -0.000065 |

Training took 55.74 charged hours across all fourteen models. Independent replay took another 625 seconds. Throughput below divides gradient targets by the complete training attempt, including saves and evaluation. Timing reflects the execution environment and does not isolate architectural cost.

| Seed and policy | Training seconds | Targets per second | Replay seconds |
| --- | ---: | ---: | ---: |
| 71 dense | 12775 | 3940 | 19 |
| 71 uniform-fixed | 13174 | 3821 | 43 |
| 71 uniform-random | 12991 | 3874 | 40 |
| 71 uniform-search | 13251 | 3798 | 42 |
| 71 varied-fixed | 13007 | 3870 | 81 |
| 71 varied-random | 13119 | 3837 | 55 |
| 71 varied-search | 29138 | 1727 | 53 |
| 72 dense | 14670 | 3431 | 21 |
| 72 uniform-fixed | 13550 | 3715 | 38 |
| 72 uniform-random | 12746 | 3949 | 38 |
| 72 uniform-search | 13101 | 3842 | 38 |
| 72 varied-fixed | 12936 | 3891 | 51 |
| 72 varied-random | 13299 | 3785 | 52 |
| 72 varied-search | 12913 | 3898 | 54 |

## Reproduction and limits

Independent decoding checked 8,928 named window comparisons at absolute tolerance 0.00002 and exactly restored 2,016 native windows. An independent statistical calculation checked all 1,368 numerical values across the primary and sensitivity panels. A standalone reader on a second machine reproduced the same decisions, choices and counts, with maximum absolute numerical difference below 1.4 × 10⁻¹⁵.

Place [the statistical reader](reproduce.py) and [the numerical evidence](evidence.json) together in a clean directory. Run the following command there using Python 3.12 with NumPy 2.5.5 available in isolated mode. The reader writes JSON to standard output. The primary decision is in `primary.decision`, followed by the two overlap checks.

```sh
python3.12 -I -B reproduce.py evidence.json --sha256 99c679d52c0926c805482c0601c59f9fa15f1bdd9fb34f2fd20fb3e10d93353a
```

The SHA-256 digest of `reproduce.py` is `51992d593f2e0da592906bc44aadbc83a3b210b9c3f1711a7e970972a664ba2a`. The reader uses per-window losses, graph choices, audit summaries, elapsed times and exclusion indices. It reconstructs the statistics conditional on those records. It cannot authenticate training, repeat the original checkpoint evaluations or independently search the text for overlap. These are early-training results for a single architecture, schedule and pair of seeds.

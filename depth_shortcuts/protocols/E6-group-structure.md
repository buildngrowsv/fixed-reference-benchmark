# How specific are the learned connections to individual channel groups?

This descriptive analysis was added December 14 after inspecting the 98M and 1B learned endpoints at seed 61. In both, exchanging source weights changed loss much more than reversing the order of channel groups. The existing [E6 comparison](E6.md), controls and decision thresholds are unchanged. The question here is how much the reversal actually changes the message.

Use the ten existing monitoring probes for each completed, independently checked learned model. The first two models motivated the analysis. Report the same summaries for the 34M and 260M models at seed 61 and for the second 1B model at seed 62, including disagreements. Only the second 1B model is a repeat at the same scale with a different seed. No changes to training, additional endpoint passes or selection of models by the outcome.

For each update let w[j,g] be the three coefficients at junction j and channel group g. All start at u = (1/3, 1/3, 1/3) in float32. Average w over groups to get a[j] and over all cells to get b. Decompose the total squared coefficient change Σ‖w[j,g] − u‖² into three orthogonal terms, summing each over the same cells.

- Shared movement is Σ‖b − u‖².
- Differences between junctions contribute Σ‖a[j] − b‖².
- Differences between groups at the same junction contribute Σ‖w[j,g] − a[j]‖².

Report fractions of the total, undefined at initialization. Also show the mean weight of each source over time. Independently check the partition with the identity that summed squared deviations from a mean equal the sum of all unordered squared pairwise distances divided by sample size.

For each junction, hold its saved incoming states fixed on 24 token positions from each of the three monitoring windows. Compare the local addition under the learned coefficients and four substitutions. Use equal coefficients, reverse the group order within a junction, rotate the three sources, and replace each group by its junction mean. Divide the RMS difference by the RMS of the residual input to that junction and take the quadratic mean of the ratios across junctions. The saved states have float16 precision. This describes perturbation size without recomputing any downstream activations.

A small within-junction share would suggest testing a cheaper parameterization with a shared gate. It cannot show that a group can be removed without retraining. A small response to a small perturbation offers little evidence about the importance of specialization. Only a matched training comparison can test an advantage.

Run `python -m e6.group_structure --include-routes RUN ...` and pipe a private copy into `python -m e6.check_group_structure`. Retain the summaries and probe hashes. Bound the analysis to ten saved probes per model, five models and two minutes per model on CPU. Abort on a hold, unsafe resources, incomplete records or inconsistent probes. Include it with the consolidated E6 evidence.

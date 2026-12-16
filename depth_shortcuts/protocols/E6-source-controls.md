# E6 secondary analysis · How much of the apparent routing effect is a change in scale?

Pinned December 14, 2026 after exploring a 98M intermediate checkpoint and before either 1B learned endpoint was available. The original E6 protocol, training, primary comparison and decision remain unchanged. This secondary analysis addresses a narrower mechanistic claim within E6. It cannot estimate the value of training a separate decoder with attenuation alone.

## Reason for adding the control

Turning off a junction changes 0.75x + 0.25z to x. That alters both the message and the size of the residual stream. In a post hoc check of seed 61 at step 2,389 on the 98M model, replacing the junction with 0.75x alone removed 90.4% of the mean loss increase from switching it off. Those 48 monitoring windows motivated the question and are excluded from the test. An embedding coefficient can be large while its actual signal is small.

## Frozen tests

Use only the final learned checkpoints of the 1B models for seeds 61 and 62. Independently replay the five original interventions on the original hardware. Require every saved window to match within 0.00002 nats per token and verify the checkpoint digest. Record cross-device drift separately. Score the same 48 held-out windows in each of the three domains and change every junction simultaneously. Leave the original weights and coefficients frozen throughout. For each token define y = 0.75x + 0.25z, using the input to that junction x and learned weighted sum z.

- **Attenuation alone** sends 0.75x. There is no extra message.
- **Magnitude only** sends x × ‖y‖ / ‖x‖. It preserves the local norm of y with the direction of x.
- **Direction only** sends y × ‖x‖ / ‖y‖. It preserves the local direction of y with the norm of x.
- **Source controls** zero each of the embedding, halfway-depth and preceding-depth terms separately, without reallocating their coefficients. Additionally exchange the embedding term only between adjacent pairs of windows in the same domain at the same token index. These are descriptive diagnostics.
- **Restoration** reinstates the native junction and must reproduce the native per-window scores. Use a separate output path. No gradient updates or further searches.

The magnitude and direction interventions use the current states in each altered forward pass. The magnitude-only condition still computes z, so it is a mechanism check and does not establish a cheaper model.

## Statistic and interpretation

For each intervention c compute Δc = loss(c) − loss(native), weighting domains equally. Compare paired windows with 10,000 draws stratified by domain, RNG seed 61044. Report 95% intervals within each seed. Repeat the original 64-token and 32-token overlap exclusions as sensitivity analyses. The ratio R = 1 − Δattenuation / Δoff measures how much of the switch-off loss increase is recovered by retaining the 0.75 multiplier. Interpret this ratio only if Δoff ≥ 0.01 nats and its interval is positive in both seeds. Suppress a ratio interval if any resampled denominator is nonpositive.

Evidence for predominantly scalar recovery requires R ≥ 0.75 with a lower interval limit above 0.5 in both seeds. If the upper limit is below 0.5 in both seeds, attenuation alone recovers less than half the disruption. Otherwise the result is unresolved. Report whether the incremental benefit of adding the learned message over 0.75x is positive in each seed. A positive ratio alone does not establish route utility, information content or a training advantage. Report all domains and all directional controls regardless of outcome.

Budget at most 13 inference passes over 144 windows per seed, including replay of the five original cases. This is 1,916,928 target-token evaluations for both seeds combined, excluding retries for interrupted or invalid work. Allow at most two hours per seed per attempt. Stop on a hold, resource problem, invalid or changed checkpoint, replay mismatch, nonfinite scores or failed restoration. Keep the original endpoint files immutable. Include this analysis in the consolidated E6 report.

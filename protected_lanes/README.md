# A protected side lane learned Icelandic while limiting forgetting in Qwen2.5-0.5B

[Published article on Pubroot](https://pubroot.com/ai/fine-tuning/a-protected-side-lane-learned-icelandic-while-limiting-forgetting-in-qwen2-5-0-5b/)

We trained eight variants of Qwen2.5-0.5B on an Icelandic adaptation task. After 79.99 million total training tokens, a protected 256-channel side lane reduced Icelandic validation loss by 1.816 nats per token while raising mean English and Python loss by 0.103. With three inserted trainable blocks, the corresponding changes were 0.777 and 0.268. A smaller lane retained 95% of the 256-channel lane’s Icelandic gain with 41% of its trainable parameters. Allowing the lane to write into the frozen backbone through three learned gates was associated with substantially more forgetting. These results cover one model, language and seed. The tested full fine-tuning and replay recipes degraded Icelandic loss, and the larger-model comparison remains incomplete.

## Method

We started from Qwen2.5-0.5B at revision `060db6499f32faf8b98477b0a26969ef7d8b9987`. Each protected-lane block reads the original residual stream and the previous lane state through a side MLP and adds its output to the lane. The original blocks process their original channels. A learned readout, initialized to zero, adds the final lane state to the original residual before the final normalization. The door variant adds three zero-initialized writes into the original stream. The wormhole variant gives each side module an additional read from eight blocks earlier. The comparison includes full fine-tuning, full fine-tuning with 10% English replay, attention and MLP LoRA, and three identity-initialized trainable blocks.

All arms ran for 4,882 updates on batches of 16 sequences of 1,024 tokens. They used the same ordered Icelandic windows, with replay replacing 10% of its sequences with English. The comparison matches total tokens. Learning rates came from a 500-step pilot, with replay reusing the full fine-tuning rate and lane variants reusing the primary lane rate. Training used AdamW with float32 master weights and bfloat16 model weights. Each language loss uses 64 fixed held-out windows. ARC-Easy and HellaSwag each use a fixed panel of 500 examples. The source archive includes the registered arms, training and scoring code, and exact dataset revisions. [Registered protocol](source.zip) · [Receipts and sampled learning curves](evidence.json)

## Results at 79,986,688 total tokens

Positive Icelandic gain is a reduction in loss. Positive English and Python changes are increases in loss. All loss differences are in nats per token.

| Arm | Trainable parameters | Icelandic gain | English change | Python change |
|---|---:|---:|---:|---:|
| Protected lane, 256 channels | 34.9M | 1.816 | +0.110 | +0.095 |
| Protected lane, 128 channels | 14.3M | 1.723 | +0.088 | +0.066 |
| Lane with earlier reads | 56.9M | 1.791 | +0.105 | +0.089 |
| Lane with writes into backbone | 35.5M | 0.496 | +4.492 | +7.904 |
| Block expansion | 44.7M | 0.777 | +0.325 | +0.212 |
| LoRA | 35.2M | 1.221 | +3.197 | +4.949 |
| Full fine-tuning | 494.0M | −7.888 | +2.178 | +1.670 |
| Full fine-tuning with replay | 494.0M | −7.596 | +9.833 | +9.070 |

![Matched-endpoint loss changes across eight training arms](lane-0p5b-endpoints.png)

At the endpoint, the primary lane reduced Icelandic loss from 4.422 to 2.605. Its ARC-Easy accuracy moved from 54.4% to 49.4%, and HellaSwag stayed at 51.0%. The 128-channel lane scored 52.4% and 50.8%, respectively. A frozen original computation still allows final predictions to change through the learned readout.

The registered outcome was `lane_partial`. The primary lane led the implemented block-expansion and LoRA arms on both Icelandic gain and mean forgetting. The full fine-tune made Icelandic loss worse, leaving the registered gain-recovery ratio undefined. The tested replay recipe also degraded Icelandic loss. Their failures limit what this experiment can conclude about stronger or differently tuned full-model baselines.

## Interpretation and scope

The most direct comparison is with block expansion. Both freeze the backbone, and both learned Icelandic, but the side lane had higher gain and lower loss increases on both retention domains in this run. The door variant suggests that preserving the original computation matters, though the added gates also change optimization and this experiment cannot isolate their causal contribution. The smaller lane offers a second gain–retention trade-off within the same architecture.

The 1.5B lane completed 49.99 million tokens with 1.291 nats per token of Icelandic gain and 0.062 of mean English and Python loss increase. Replay diverged and block expansion ended with a Metal execution error in the original run. The standalone 1.5B lane result cannot establish a comparative scale-up. The study also leaves open performance with more seeds, other language pairs, longer training and stronger baseline tuning.

Block expansion follows the identity-initialized adaptation approach in LLaMA Pro. LoRA supplies a parameter-matched adapter comparison, and prior continual-pretraining work motivates replay. The measured contribution here is the joint learning and retention comparison for a side lane with controlled access to a frozen Qwen backbone. [LLaMA Pro](https://aclanthology.org/2024.acl-long.352/) · [LoRA](https://arxiv.org/abs/2106.09685) · [Continual pretraining with replay](https://arxiv.org/abs/2403.08763)

## Verification

Run `python3 protected_lanes/verify.py` from the repository root. The verifier checks the pinned run receipts, shared step and token counts, reconstructs the endpoint table from validation logs, and checks the registered decision. Source code for the main runs and the initial learning-rate pilot is archived. [Main source and protocol](source.zip) · [Pilot source](pilot-source.zip) · [CPU verifier](verify.py)

[Pubroot submission and review](https://github.com/buildngrowsv/pubroot-website/issues/597)

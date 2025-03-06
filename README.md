# GRPO Reasoning Lab

A compact, from-scratch PyTorch implementation of **GRPO** (Group Relative Policy Optimization),
the reinforcement-learning recipe popularised by reasoning models such as DeepSeek-R1.

A tiny character-level GPT learns to answer arithmetic questions and is rewarded with a
**verifiable reward** (is the final answer correct?) plus a small format bonus.

## Planned

- arithmetic tokenizer and synthetic reasoning dataset
- tiny causal transformer policy
- rollout sampling with per-token log-probabilities
- verifiable and format rewards
- GRPO loss: group-normalized advantages, clipped ratio, KL penalty
- training loop, pass@1 evaluation and unit tests

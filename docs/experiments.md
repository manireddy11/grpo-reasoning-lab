# Experiment Notes

## Setup

- Policy: character-level MiniGPT (`d_model=64`, 4 heads, 2 layers, ~110k parameters).
- Task: synthetic arithmetic (`a+b`, `a-b`, `a*b`) with prompts asking for `#### <integer>`.
- Reward: `1.0` for a correct extracted answer + `0.1` bonus for using `####`.
- GRPO: group size 4 rollouts per prompt, group-normalized advantages (unbiased=False std),
  clipped ratio (`clip_eps=0.2`) and a k3-style KL penalty (`kl_coef=0.02`) against a frozen copy of the initial policy.
- Optimizer: AdamW, lr `5e-4`, global grad-norm clip `1.0`.

## Reading the metrics

- `reward_mean` should rise as the policy learns to emit `#### <answer>`.
- `accuracy` is exact-answer match over generated responses in the batch.
- `approx_kl` measures drift from the reference policy; if it explodes, increase `kl_coef` or lower `lr`.
- `clip_frac` shows how many token ratios hit the trust region boundary.

## Notes

- This is an algorithmic reference on a toy task, not a reproduction of large-scale R1 training.
- Left-padded prompts keep the generated token mask identical across the batch.
- The reference model is a frozen deep copy of the initial actor, so the KL term anchors the policy.
- Evaluation uses greedy decoding (`temperature=0`) for deterministic pass@1.

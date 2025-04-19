# GRPO Reasoning Lab

A from-scratch PyTorch implementation of **Group Relative Policy Optimization (GRPO)** for a tiny
arithmetic reasoning task. It demonstrates the core recipe behind recent reasoning models:

1. sample a **group** of completions per prompt,
2. score each completion with a **verifiable reward**,
3. normalize rewards within the group into **relative advantages**,
4. update the policy with a **clipped ratio objective** and a **KL penalty** to a frozen reference.

## Layout

```
grpo_lab/tokenizer.py   char-level tokenizer with pad/bos/eos
grpo_lab/data.py        synthetic arithmetic problems and prompt padding
grpo_lab/model.py       causal self-attention + MiniGPT policy
grpo_lab/sampling.py    rollout sampling and generated-token log-probabilities
grpo_lab/rewards.py     answer extraction, verifiable reward, group advantages
grpo_lab/grpo.py        GRPO loss and one-step group-rollout update
grpo_lab/eval.py        greedy pass@1 evaluation
grpo_lab/train.py       training loop, checkpointing and CLI
tests/                  tokenizer, model, rewards, loss and training smoke tests
docs/experiments.md     hyperparameters and metric notes
```

## Quickstart

```bash
pip install -r requirements.txt

# run the toy experiment (small defaults for CPU)
python -m grpo_lab.train --epochs 2 --steps 10 --output-dir checkpoints

# tests
pytest -q
```

## GRPO loss

For each generated token:

```
ratio       = exp(log pi_theta - log pi_old)
surrogate   = min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)
KL approx   = exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1
loss        = -(surrogate - beta * KL)
```

where `A` is the group-normalized reward and averages are taken over non-prompt tokens.

## Results and notes

See [docs/experiments.md](docs/experiments.md). Small CPU runs are primarily a correctness check;
the loss, rewards and gradients are unit-tested in `tests/`.

## License

MIT

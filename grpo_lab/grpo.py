import torch


def grpo_loss(new_logprobs, old_logprobs, ref_logprobs, advantages, mask, clip_eps=0.2, kl_coef=0.02):
    """GRPO objective: clipped policy ratio - KL penalty, averaged over generated tokens.

    new_logprobs / old_logprobs / ref_logprobs: (N, T) token log-probabilities
    advantages: (N,) or (N, T); mask: (N, T) with 1 for generated tokens
    """
    ratio = torch.exp(new_logprobs - old_logprobs)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    adv = advantages.unsqueeze(-1) if advantages.dim() == 1 else advantages
    surrogate = torch.minimum(ratio * adv, clipped_ratio * adv)
    log_ratio_ref = ref_logprobs - new_logprobs
    per_token_kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
    per_token_loss = -(surrogate - kl_coef * per_token_kl)
    denom = mask.sum().clamp(min=1.0)
    loss = (per_token_loss * mask).sum() / denom
    with torch.no_grad():
        approx_kl = (per_token_kl * mask).sum() / denom
        clip_frac = (((ratio - 1.0).abs() > clip_eps).float() * mask).sum() / denom
    return loss, {"approx_kl": float(approx_kl), "clip_frac": float(clip_frac)}

import torch.nn.functional as F

from .data import pad_prompts
from .rewards import group_advantages, verifiable_reward
from .sampling import sample_sequences, sequence_logprobs


def grpo_train_step(actor, ref_model, optimizer, problems, tokenizer, config):
    """Run one GRPO update on a batch of problems with group sampling."""
    device = next(actor.parameters()).device
    group_size = config.group_size
    prompt_ids = pad_prompts([p["prompt"] for p in problems], tokenizer, device)
    expanded_prompts = prompt_ids.repeat_interleave(group_size, dim=0)
    answers = [p["answer"] for p in problems for _ in range(group_size)]

    actor.eval()
    with torch.no_grad():
        sequences, prompt_len = sample_sequences(
            actor, expanded_prompts,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
        )
        old_logprobs, mask = sequence_logprobs(actor, sequences, prompt_len)
        ref_logprobs, _ = sequence_logprobs(ref_model, sequences, prompt_len)

    rewards, correct_flags = [], []
    for row in range(sequences.size(0)):
        completion = tokenizer.decode(sequences[row, prompt_len:].tolist())
        reward, info = verifiable_reward(completion, answers[row])
        rewards.append(reward)
        correct_flags.append(info["correct"])

    reward_matrix = torch.tensor(rewards, dtype=torch.float32, device=device).view(len(problems), group_size)
    advantages = group_advantages(reward_matrix).reshape(-1).to(device)

    actor.train()
    new_logprobs, mask = sequence_logprobs(actor, sequences, prompt_len)
    loss, stats = grpo_loss(
        new_logprobs, old_logprobs.detach(), ref_logprobs.detach(), advantages, mask,
        clip_eps=config.clip_eps, kl_coef=config.kl_coef,
    )
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), config.max_grad_norm)
    optimizer.step()

    stats.update({
        "loss": float(loss.detach()),
        "reward_mean": float(reward_matrix.mean().detach()),
        "accuracy": float(sum(correct_flags) / max(len(correct_flags), 1)),
    })
    return stats

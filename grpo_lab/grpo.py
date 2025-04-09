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

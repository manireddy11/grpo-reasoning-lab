import torch
import torch.nn.functional as F


@torch.no_grad()
def sample_sequences(model, prompt_ids, max_new_tokens, temperature=1.0, top_k=None, eos_id=None):
    """Autoregressively sample continuations; returns (sequences, prompt_len)."""
    model.eval()
    sequences = prompt_ids
    prompt_len = prompt_ids.size(1)
    for _ in range(max_new_tokens):
        logits = model(sequences)[:, -1, :]
        if temperature <= 0:
            next_tokens = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                values, _ = torch.topk(logits, k)
                logits = logits.masked_fill(logits < values[:, -1:], float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1)
        sequences = torch.cat([sequences, next_tokens], dim=1)
    return sequences, prompt_len


def sequence_logprobs(model, sequences, prompt_len):
    """Per-token log-probabilities for positions after the prompt.

    Returns (token_logprobs, mask) with shape (B, T-1); mask is 1 for generated tokens.
    """
    logits = model(sequences[:, :-1])
    log_probs = F.log_softmax(logits, dim=-1)
    targets = sequences[:, 1:]
    token_logprobs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    positions = torch.arange(1, sequences.size(1), device=sequences.device).unsqueeze(0)
    mask = (positions >= prompt_len).to(token_logprobs.dtype)
    return token_logprobs, mask

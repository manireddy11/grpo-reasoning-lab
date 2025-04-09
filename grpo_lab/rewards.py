import re

INT_RE = re.compile(r"-?\d+")


def extract_answer(completion):
    """Extract the final integer after the last #### marker (or the last integer)."""
    text = str(completion)
    marker = text.rfind("####")
    if marker != -1:
        text = text[marker + 4:]
    numbers = INT_RE.findall(text)
    return int(numbers[0]) if numbers else None


def verifiable_reward(completion, answer, format_bonus=0.1):
    """Reward correct answers (1.0) plus a small bonus for using the #### format."""
    extracted = extract_answer(completion)
    correct = 1.0 if extracted == int(answer) else 0.0
    has_format = format_bonus if "####" in str(completion) else 0.0
    reward = correct + has_format
    return reward, {"correct": correct, "format": has_format, "extracted": extracted}

def group_advantages(rewards, eps=1e-6):
    """Normalize rewards within each group: (rewards - mean) / (std + eps).

    rewards: Tensor of shape (batch, group_size). Returns same shape.
    """
    rewards = rewards.float()
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True, unbiased=False)
    return (rewards - mean) / (std + eps)

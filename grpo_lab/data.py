import random

import torch

from .tokenizer import CharTokenizer

INSTRUCTION = "Use #### before the final integer.\n"


def generate_problem(rng, kind=None):
    """Create one arithmetic problem with its prompt and string answer."""
    kind = kind or rng.choice(["add", "sub", "mul"])
    if kind == "add":
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        expression, answer = f"{a}+{b}", a + b
    elif kind == "sub":
        a, b = rng.randint(10, 99), rng.randint(1, 9)
        expression, answer = f"{a}-{b}", a - b
    else:
        a, b = rng.randint(1, 19), rng.randint(1, 9)
        expression, answer = f"{a}*{b}", a * b
    prompt = f"{INSTRUCTION}Q: {expression}\nA:"
    return {"prompt": prompt, "answer": str(answer), "expression": expression, "kind": kind}


def make_dataset(n, seed=0, split="train"):
    """Generate n problems deterministically; split offsets the seed stream."""
    rng = random.Random(f"{seed}:{split}")
    return [generate_problem(rng) for _ in range(n)]


def pad_prompts(prompts, tokenizer=None, device="cpu"):
    """Left-pad a list of prompt strings into a (B, T) LongTensor."""
    tokenizer = tokenizer or CharTokenizer()
    encoded = [tokenizer.encode(prompt).tolist() for prompt in prompts]
    max_len = max(len(seq) for seq in encoded)
    padded = [[tokenizer.pad_id] * (max_len - len(seq)) + seq for seq in encoded]
    return torch.as_tensor(padded, dtype=torch.long, device=device)


def prompt_stats(problems):
    """Summarize problem kinds and prompt/answer lengths."""
    kinds = {}
    for problem in problems:
        kinds[problem["kind"]] = kinds.get(problem["kind"], 0) + 1
    return {
        "count": len(problems),
        "kinds": kinds,
        "max_prompt_chars": max(len(p["prompt"]) for p in problems),
        "max_answer_chars": max(len(p["answer"]) for p in problems),
    }

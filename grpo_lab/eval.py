import torch

from .data import pad_prompts
from .rewards import verifiable_reward
from .sampling import sample_sequences


@torch.no_grad()
def evaluate_accuracy(model, tokenizer, problems, max_new_tokens=8, device="cpu", batch_size=16, temperature=0.0):
    """Greedy (or sampled) pass@1 evaluation using the verifiable reward."""
    model.eval()
    device = torch.device(device)
    model.to(device)
    correct = 0
    predictions = []
    for start in range(0, len(problems), batch_size):
        chunk = problems[start:start + batch_size]
        prompts = pad_prompts([p["prompt"] for p in chunk], tokenizer, device)
        sequences, prompt_len = sample_sequences(model, prompts, max_new_tokens=max_new_tokens, temperature=temperature)
        for row, problem in enumerate(chunk):
            completion = tokenizer.decode(sequences[row, prompt_len:].tolist())
            _, info = verifiable_reward(completion, problem["answer"])
            is_correct = info["correct"] == 1.0
            correct += int(is_correct)
            predictions.append({
                "expression": problem["expression"],
                "target": problem["answer"],
                "completion": completion,
                "extracted": info["extracted"],
                "correct": is_correct,
            })
    return {
        "accuracy": correct / max(len(problems), 1),
        "correct": correct,
        "total": len(problems),
        "predictions": predictions,
    }

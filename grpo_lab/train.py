import argparse
import copy
import json
import os
import random

import torch

from .config import GRPOConfig
from .data import make_dataset
from .eval import evaluate_accuracy
from .grpo import grpo_train_step
from .model import MiniGPT
from .tokenizer import CharTokenizer


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(preference):
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def build_models(config, tokenizer, device):
    """Create actor and frozen reference policies with identical initial weights."""
    max_seq_len = config.max_prompt_len + config.max_new_tokens + 2
    actor = MiniGPT(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=max_seq_len,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        dropout=config.dropout,
    ).to(device)
    reference = copy.deepcopy(actor).to(device)
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    return actor, reference


def train(config):
    """Run the GRPO training loop and return models, history and tokenizer."""
    set_seed(config.seed)
    device = resolve_device(config.device)
    tokenizer = CharTokenizer()
    train_problems = make_dataset(128, seed=config.seed, split="train")
    val_problems = make_dataset(32, seed=config.seed + 1, split="val")
    actor, reference = build_models(config, tokenizer, device)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=config.lr)
    rng = random.Random(config.seed)
    history = []
    for epoch in range(1, config.epochs + 1):
        totals = {"loss": 0.0, "reward_mean": 0.0, "accuracy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
        for _ in range(config.steps_per_epoch):
            problems = [rng.choice(train_problems) for _ in range(config.batch_size)]
            stats = grpo_train_step(actor, reference, optimizer, problems, tokenizer, config)
            for key in totals:
                totals[key] += stats.get(key, 0.0) / config.steps_per_epoch
        validation = evaluate_accuracy(actor, tokenizer, val_problems, max_new_tokens=config.max_new_tokens, device=device, temperature=0.0)
        record = {"epoch": epoch}
        record.update({key: round(value, 4) for key, value in totals.items()})
        record["val_accuracy"] = round(validation["accuracy"], 4)
        history.append(record)
        print(record)
    return {
        "actor": actor,
        "reference": reference,
        "tokenizer": tokenizer,
        "history": history,
        "config": config,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a toy reasoning policy with GRPO")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10, help="optimizer steps per epoch")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--output-dir", default="checkpoints")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = GRPOConfig(
        epochs=args.epochs,
        steps_per_epoch=args.steps,
        group_size=args.group_size,
        batch_size=args.batch_size,
        lr=args.lr,
        kl_coef=args.kl_coef,
        clip_eps=args.clip_eps,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
    )
    result = train(config)
    os.makedirs(args.output_dir, exist_ok=True)
    torch.save({
        "actor_state_dict": result["actor"].state_dict(),
        "config": result["config"].to_dict(),
    }, os.path.join(args.output_dir, "actor.pt"))
    with open(os.path.join(args.output_dir, "history.json"), "w", encoding="utf-8") as handle:
        json.dump(result["history"], handle, indent=2)
    print("saved checkpoint to", args.output_dir)
    return result


if __name__ == "__main__":
    main()

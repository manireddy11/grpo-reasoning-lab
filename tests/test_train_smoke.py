import torch

from grpo_lab.config import GRPOConfig
from grpo_lab.train import train


def test_training_smoke_one_step():
    torch.manual_seed(0)
    config = GRPOConfig(
        epochs=1, steps_per_epoch=1, group_size=2, batch_size=1,
        d_model=16, n_heads=2, n_layers=1, max_new_tokens=3, max_prompt_len=64,
    )
    result = train(config)
    assert len(result["history"]) == 1
    record = result["history"][0]
    assert {"epoch", "loss", "reward_mean", "accuracy", "approx_kl", "clip_frac", "val_accuracy"} <= set(record)
    assert all(isinstance(parameter, torch.Tensor) for parameter in result["actor"].state_dict().values())
    assert all(not parameter.requires_grad for parameter in result["reference"].parameters())

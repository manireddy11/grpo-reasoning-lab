from dataclasses import asdict, dataclass


@dataclass
class GRPOConfig:
    """Hyperparameters for the toy GRPO reasoning experiment."""

    seed: int = 42
    max_prompt_len: int = 48
    max_new_tokens: int = 8
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.0
    group_size: int = 4
    batch_size: int = 4
    steps_per_epoch: int = 20
    epochs: int = 3
    lr: float = 5e-4
    clip_eps: float = 0.2
    kl_coef: float = 0.02
    temperature: float = 1.0
    max_grad_norm: float = 1.0
    device: str = "auto"

    def to_dict(self):
        return asdict(self)

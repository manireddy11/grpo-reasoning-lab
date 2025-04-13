import torch

from grpo_lab.grpo import grpo_loss


def test_grpo_loss_shapes_and_gradients():
    new = torch.tensor([[0.1, -0.2], [0.3, 0.0]], requires_grad=True)
    old = torch.zeros(2, 2)
    ref = torch.zeros(2, 2)
    advantages = torch.tensor([1.0, -1.0])
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    loss, stats = grpo_loss(new, old, ref, advantages, mask, clip_eps=0.2, kl_coef=0.01)
    assert loss.dim() == 0
    loss.backward()
    assert new.grad is not None and torch.isfinite(new.grad).all()
    assert set(stats) == {"approx_kl", "clip_frac"}
    assert stats["approx_kl"] >= 0.0


def test_grpo_masked_tokens_do_not_affect_loss():
    base = torch.tensor([[0.2, -0.1, 0.0]])
    old = torch.zeros(1, 3)
    ref = torch.zeros(1, 3)
    adv = torch.tensor([1.0])
    mask = torch.tensor([[1.0, 0.0, 0.0]])
    loss_a, _ = grpo_loss(base, old, ref, adv, mask, kl_coef=0.0)
    changed = base.clone()
    changed[0, 1:] = 5.0
    loss_b, _ = grpo_loss(changed, old, ref, adv, mask, kl_coef=0.0)
    assert torch.allclose(loss_a, loss_b, atol=1e-6)
    clipped, _ = grpo_loss(base, old, old, adv, mask, clip_eps=0.2, kl_coef=0.0)
    # ratio exp(0.2)=1.2214 is clipped to 1.2, so the surrogate is -1.2
    assert abs(float(clipped) + 1.2) < 1e-6

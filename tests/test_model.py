import torch

from grpo_lab.model import MiniGPT


def test_minigpt_shape_and_parameter_count():
    torch.manual_seed(0)
    model = MiniGPT(vocab_size=20, max_seq_len=16, d_model=16, n_heads=2, n_layers=2)
    logits = model(torch.randint(0, 20, (3, 7)))
    assert logits.shape == (3, 7, 20)
    assert model.num_parameters() > 1000


def test_causal_mask_ignores_future_tokens():
    torch.manual_seed(1)
    model = MiniGPT(vocab_size=15, max_seq_len=12, d_model=16, n_heads=2, n_layers=1).eval()
    ids = torch.randint(0, 15, (1, 6))
    changed = ids.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % 15
    with torch.no_grad():
        original = model(ids)
        modified = model(changed)
    assert torch.allclose(original[:, :4], modified[:, :4], atol=1e-6)
    assert not torch.allclose(original[:, 4:], modified[:, 4:])


def test_sequence_length_limit():
    model = MiniGPT(vocab_size=10, max_seq_len=4, d_model=8, n_heads=2, n_layers=1)
    try:
        model(torch.zeros((1, 5), dtype=torch.long))
        raise AssertionError("expected ValueError")
    except ValueError:
        pass

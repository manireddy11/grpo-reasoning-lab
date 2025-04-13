import torch

from grpo_lab.rewards import extract_answer, group_advantages, verifiable_reward


def test_extract_answer_prefers_marker():
    assert extract_answer("thinking 12 and 3... #### 15") == 15
    assert extract_answer("no marker here 42") == 42
    assert extract_answer("no digits at all") is None
    assert extract_answer("#### -7") == -7


def test_verifiable_reward_correct_and_format():
    reward, info = verifiable_reward("2+2 is 4 #### 4", "4")
    assert info["correct"] == 1.0 and info["format"] == 0.1
    assert abs(reward - 1.1) < 1e-9
    wrong, info = verifiable_reward("maybe 5", "4")
    assert wrong == 0.0 and info["extracted"] == 5
    partial, info = verifiable_reward("#### 9", "4")
    assert abs(partial - 0.1) < 1e-9 and info["correct"] == 0.0


def test_group_advantages_normalization():
    rewards = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    advantages = group_advantages(rewards)
    assert torch.allclose(advantages[0].mean(), torch.tensor(0.0), atol=1e-5)
    assert advantages[0][0] > 0 > advantages[0][1]
    assert torch.allclose(advantages[1], torch.zeros(4), atol=1e-5)

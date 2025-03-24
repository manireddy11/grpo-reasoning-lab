from grpo_lab.data import generate_problem, make_dataset, pad_prompts, prompt_stats
from grpo_lab.tokenizer import CharTokenizer, EOS_TOKEN, PAD_TOKEN


def test_tokenizer_round_trip_and_specials():
    tokenizer = CharTokenizer()
    ids = tokenizer.encode("Q: 12+7\nA:", add_bos=True, add_eos=True)
    assert ids[0].item() == tokenizer.bos_id and ids[-1].item() == tokenizer.eos_id
    assert tokenizer.decode(ids, skip_special=False).startswith("<bos>") and tokenizer.decode(ids, skip_special=False).endswith("<eos>")
    assert tokenizer.decode(tokenizer.encode("12+7")) == "12+7"
    assert tokenizer.vocab_size > len("0123456789")
    assert tokenizer.stoi[PAD_TOKEN] == 0


def test_problem_generation_and_dataset():
    problems = make_dataset(40, seed=7)
    assert len(problems) == 40
    for problem in problems:
        assert "####" in problem["prompt"]
        assert problem["answer"].lstrip("-").isdigit()
    assert make_dataset(5, seed=7) == make_dataset(5, seed=7)
    kinds = {problem["kind"] for problem in problems}
    assert kinds <= {"add", "sub", "mul"}
    stats = prompt_stats(problems)
    assert stats["count"] == 40 and sum(stats["kinds"].values()) == 40


def test_pad_prompts_left_padding():
    tokenizer = CharTokenizer()
    batch = pad_prompts(["abc", "hello"], tokenizer)
    assert batch.shape == (2, 5)
    assert tokenizer.decode(batch[0]) == "abc"
    assert batch[0, -3:].tolist() == tokenizer.encode("abc").tolist()
    assert batch[0, :2].tolist() == [tokenizer.pad_id, tokenizer.pad_id]

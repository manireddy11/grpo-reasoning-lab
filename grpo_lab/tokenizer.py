import torch

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN]
BASE_CHARS = "0123456789+-*/=?#: \nabcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,"


class CharTokenizer:
    """Character-level tokenizer with pad/bos/eos special tokens."""

    def __init__(self):
        chars = []
        for ch in BASE_CHARS:
            if ch not in chars:
                chars.append(ch)
        self.itos = list(SPECIAL_TOKENS) + chars
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD_TOKEN]
        self.bos_id = self.stoi[BOS_TOKEN]
        self.eos_id = self.stoi[EOS_TOKEN]

    @property
    def vocab_size(self):
        return len(self.itos)

    def encode(self, text, add_bos=False, add_eos=False):
        ids = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(self.stoi.get(ch, self.pad_id) for ch in text)
        if add_eos:
            ids.append(self.eos_id)
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, token_ids, skip_special=True):
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        out = []
        for idx in token_ids:
            idx = int(idx)
            if skip_special and 0 <= idx < len(SPECIAL_TOKENS):
                continue
            if 0 <= idx < len(self.itos):
                out.append(self.itos[idx])
        return "".join(out)

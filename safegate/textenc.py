"""Text -> token ids, shared by training (PyTorch) and serving (onnxruntime). Imports no torch."""
from __future__ import annotations


def encode(tokenizer, text: str, max_len: int) -> list[int]:
    """Token ids with [CLS]/[SEP]; texts longer than max_len keep the first and the last tokens."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    room = max_len - 2
    if len(ids) > room:
        head = room // 2
        ids = ids[:head] + ids[len(ids) - (room - head):]
    return [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]

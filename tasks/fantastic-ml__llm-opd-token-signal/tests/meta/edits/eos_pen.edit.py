"""eos_pen baseline: -1 on each rollout's end token, 0 everywhere else.

The end token is the tokenizer's eos, and `<|im_end|>` where it exists.  The
signal uses no teacher and no reference information.  No external citation;
workspace method.
"""
#

_FILE = "opd2/src/open_r1/trainers/custom_token_signal.py"

_BODY = """\
    # eos_pen: -1 on the end-of-turn token only; no teacher or reference
    # information.
    end_ids = torch.tensor(
        sorted({i for i in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"))
                if isinstance(i, int) and i != tokenizer.unk_token_id}),
        device=completion_ids.device)
    is_end = torch.isin(completion_ids, end_ids) & completion_mask
    return -is_end.float()
"""

OPS = [
    {"op": "replace", "file": _FILE, "start_line": 159, "end_line": 163, "content": _BODY},
]

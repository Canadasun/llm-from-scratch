import random

import numpy as np

from special_tokens import ENDOFTEXT
from tokenizer_code import CodeBPETokenizer
from training import function_window_plan as plan


def test_utf8_function_span_includes_complete_endpoint_tokens():
    tokenizer = CodeBPETokenizer().add_special_tokens()
    prefix = '# é\n'
    function = 'async def f(): return "🙂"'
    text = prefix + function + '\n'
    ids = tokenizer.encode(text)
    assert plan.function_spans(text, ids, tokenizer) == [
        (len(prefix.encode()), len((prefix + function).encode()))
    ]


def test_pair_contains_complete_shifted_targets(monkeypatch):
    monkeypatch.setattr(plan, "BLOCK", 32)
    monkeypatch.setattr(plan, "PAIRS", 1)
    tokenizer = CodeBPETokenizer().add_special_tokens()
    text = "# " + "x" * 70 + "\ndef f():\n    return 1\n" + "# trailing context\n"
    tokens = np.array(tokenizer.encode(text) + [tokenizer.special_id(ENDOFTEXT)], dtype="<u2")
    row = {"text": text, "group": "stack:example"}
    result, = plan.draw_pairs([(row, ("shard", 0, len(tokens)))], {"shard": tokens},
                              tokenizer, random.Random(1731))
    assert result["treatment"]["start"] < result["function_start"]
    assert result["function_end_exclusive"] <= result["treatment"]["start"] + 33
    assert result["treatment"]["complete_target_functions"] == 1

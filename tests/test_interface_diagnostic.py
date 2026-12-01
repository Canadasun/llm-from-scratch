import json
from pathlib import Path

import pytest

from evals import interface_diagnostic as diagnostic
from evals.format_probe_run import digest, finish_tokens
from special_tokens import ENDOFTEXT
from tokenization import from_dict


def test_protocol_matches_frozen_file_and_keeps_reference_in_transfer_only():
    path = Path("docs/training/interface-diagnostic-protocol.json")
    assert diagnostic.protocol() == json.loads(path.read_text())
    rows = list(diagnostic.rows())
    assert len(rows) == len({key for key, _, _, _ in rows}) == 12
    for key, task, mode, text in rows:
        assert (task.body in text) == key.endswith(":transfer")
        assert (mode == "body") == key.endswith(":body")


def test_token_mismatch_blocks_before_sandbox(monkeypatch):
    path = Path("evals/results/format_probe/tokenizer.json")
    state = json.loads(path.read_text())
    tokenizer = from_dict(state)
    stop = tokenizer.special_id(ENDOFTEXT)
    response = {
        "schema": "python_interface_responses_v1",
        "protocol_sha256": digest(diagnostic.protocol()),
        "tokenizer": state,
        "responses": {},
    }
    for key, _, _, prompt in diagnostic.rows():
        response["responses"][key] = {
            "prompt_tokens": len(tokenizer.encode(prompt, allowed_special="all")),
            "token_ids": [stop],
            "response": "",
            **finish_tokens([stop], [stop], diagnostic.BUDGET),
        }
    next(iter(response["responses"].values()))["response"] = "changed"
    monkeypatch.setattr(diagnostic, "sandbox_preflight", lambda: pytest.fail("sandbox called before validation"))
    with pytest.raises(ValueError, match="response text does not match"):
        diagnostic.score(response)

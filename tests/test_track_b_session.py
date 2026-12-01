import json

import pytest

from training import track_b_session as session


def test_handoff_checks_digest_and_backend_before_loading_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "handoff.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="handoff checksum mismatch"):
        session.read_handoff(tmp_path, "incorrect")
    recipe, code = session.exact_recipe()
    path.write_text(json.dumps({"schema": session.SCHEMA, "recipe_sha256": recipe,
                               "code_sha256": code, "attention_backend": "math"}))
    monkeypatch.setattr(session, "read_endpoint", lambda *args: pytest.fail("checkpoint read before provenance validation"))
    with pytest.raises(ValueError, match="recipe or runtime"):
        session.read_handoff(tmp_path, session.file_sha256(path))


def test_handoff_rejects_inconsistent_target_totals(tmp_path):
    path = tmp_path / "handoff.json"
    recipe, code = session.exact_recipe()
    row = {"schema": session.SCHEMA, "recipe_sha256": recipe, "code_sha256": code,
           "attention_backend": session.BACKEND, "shard_sha256": session.SHARD_SHA,
           "corpus_sha256": session.CORPUS_SHA, "tokenizer_sha256": session.TOKENIZER_SHA,
           "tokens_per_update": session.TOKENS_PER_UPDATE, "update_cap": session.TOTAL_UPDATES,
           "start_step": 1, "end_step": 2, "total_target_tokens": 0}
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="target accounting"):
        session.read_handoff(tmp_path, session.file_sha256(path))

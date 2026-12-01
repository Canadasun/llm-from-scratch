import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.kaggle import driver


def test_first_segment_is_private_fresh_and_has_checkpoint_time(monkeypatch):
    path = Path("docs/training/track-b-segment-one-kaggle.json")
    spec = json.loads(path.read_text())
    step = spec["steps"][0]
    assert "--resume-dir" not in step["args"] and "state_slug" not in spec
    assert int(step["args"][step["args"].index("--deadline-seconds") + 1]) == 28800
    assert int(step["args"][step["args"].index("--stop-step") + 1]) == 4768
    assert 28800 < step["timeout"] < spec["kernel_timeout_seconds"]

    def capture(*args):
        stage = Path(args[args.index("-p") + 1])
        metadata = json.loads((stage / "kernel-metadata.json").read_text())
        assert metadata["is_private"] and not metadata["enable_internet"]
        assert metadata["dataset_sources"] == [
            "example-owner/llmfs-code-track-b-handoff-20261201", "example-owner/llmfs-corpus-v3"
        ]
        assert args[-2:] == ("--timeout", "29700")
        return "dry run"

    monkeypatch.setattr(driver, "username", lambda: "example-owner")
    monkeypatch.setattr(driver, "kaggle", capture)
    driver.cmd_push(SimpleNamespace(config=path, name="example", accelerator="NvidiaTeslaT4"))


def test_worker_timeout_must_exceed_subprocess_limit(monkeypatch, tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"kernel_timeout_seconds": 90, "steps": [{"timeout": 90}]}))
    monkeypatch.setattr(driver, "username", lambda: pytest.fail("invalid job contacted Kaggle"))
    with pytest.raises(ValueError, match="kernel timeout"):
        driver.cmd_push(SimpleNamespace(config=path, name="example", accelerator="NvidiaTeslaT4"))

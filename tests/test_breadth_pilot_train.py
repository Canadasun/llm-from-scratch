from pathlib import Path
from types import SimpleNamespace

import pytest

from training import breadth_pilot_train as pilot


def test_update_runner_binds_verified_batches_before_training():
    root = Path("docs/training")
    args = SimpleNamespace(
        plan=root / "breadth-pilot-plan.json",
        control=root / "interface-training-pairs.json",
        new=root / "breadth-training-families.json",
        tokenizer=Path("evals/results/format_probe/tokenizer.json"),
    )
    batches, _ = pilot.load(args)
    rehearsal = root / "breadth-pilot-rehearsal.json"
    evidence = pilot.verify_rehearsal(rehearsal, batches)
    assert evidence["narrow"]["targets"] == evidence["broad"]["targets"] == 6920
    inputs, targets = batches["broad"][0]
    changed = inputs.clone()
    changed[0, 0] = inputs[0, 0] + 1
    batches["broad"][0] = changed, targets
    with pytest.raises(ValueError, match="broad differs from the rehearsed masked batches"):
        pilot.verify_rehearsal(rehearsal, batches)

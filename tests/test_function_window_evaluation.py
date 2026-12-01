import pytest

from evals import function_window_pilot as pilot


def screen(tasks, families=(), correct=5, prose=3.0):
    return {
        "completion": {"results": [{"suite": "humaneval", "id": task, "passed": True} for task in tasks],
                       "behaviour": {"prompt_injection": {"correct": correct}}},
        "chat": {"results": []},
        "raw": {"results": {family: {"family": family, "split": "evaluation", "functional": True}
                            for family in families}},
        "prose_loss_nats": prose,
    }


def test_assessment_requires_new_held_out_family_and_all_retention_gates():
    models = {
        "base": screen(["a"], ["old"]),
        "control": screen(["a"], ["other"]),
        "treatment": screen(["a", "b", "c", "d"], ["new"]),
    }
    assert pilot.assess(models)["decision"] == "eligible_for_full_qualification"
    models["treatment"] = screen(["b", "c", "d", "e"], ["other"], correct=4, prose=3.03)
    gates = pilot.assess(models)["gates"]
    for name in ("python_completion", "separate_evaluation_family", "defensive_behaviour_retention", "prose_retention"):
        assert not gates[name]


def test_endpoint_pin_rejects_partial_training():
    def arm(name):
        return {"arm": name, "initial": {}, "recipe": {}, "step": 64, "target_tokens": 2097152,
                "parent_checkpoint_sha256": pilot.BASE_SHA, "pair_plan_sha256": pilot.PAIR_SHA,
                "optimizer_resume_available": False, "checkpoint_sha256": name}

    record = {"schema": "function_window_pilot_training_v1", "qualification": "pending",
              "arms": {name: arm(name) for name in ("control", "treatment")}}
    assert pilot.training_pins(record)["base"] == pilot.BASE_SHA
    record["arms"]["treatment"]["step"] = 63
    with pytest.raises(ValueError, match="outside the frozen protocol"):
        pilot.training_pins(record)

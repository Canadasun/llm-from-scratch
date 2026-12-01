from evals import interface_replay_pilot as pilot


def row(passed, transfers=0, new_family=False, defensive=5, prose=3.0):
    tests = [{"suite": "humaneval", "id": str(i), "passed": True} for i in range(passed)]
    interfaces = {
        f"family{i}:transfer": {"mode": "transfer", "full_response": {"functional": True},
                                "preserved_body_ast": True} for i in range(transfers)
    }
    if new_family:
        interfaces["independent:body"] = {"mode": "body", "full_response": {"functional": True}}
    return {
        "completion": {"results": tests, "behaviour": {"prompt_injection": {"n": 15, "correct": defensive}}},
        "chat": {"results": []}, "interface": {"results": interfaces}, "prose_loss_nats": prose,
    }


def test_interface_credit_is_separate_from_algorithmic_credit():
    models = {"base": row(1), "solve": row(1, transfers=1),
              "mixed": row(4, transfers=2, new_family=True),
              "mixed_replay": row(4, transfers=2, defensive=4, prose=3.03)}
    result = pilot.assess(models)
    assert result["decision"] == "qualification_eligible"
    assert all(result["candidates"]["mixed"]["gates"].values())
    failed = result["candidates"]["mixed_replay"]["gates"]
    assert failed["interface_transfer"]
    assert not failed["independent_python_correctness"]
    assert not failed["defensive_behaviour_retention"]
    assert not failed["prose_retention"]
    models["mixed"]["interface"]["results"]["family0:transfer"]["preserved_body_ast"] = False
    assert pilot.assess(models)["decision"] == "keep_accepted_base"


def test_breadth_gate_compares_candidate_to_narrow_control():
    models = {"base": row(1), "narrow": row(2, transfers=1),
              "broad": row(4, transfers=2, new_family=True)}
    result = pilot.assess(models, control="narrow", candidates=("broad",))
    assert result["candidates"]["broad"]["gates"]["interface_transfer"]
    assert not result["candidates"]["broad"]["gates"]["python_completion"]
    assert result["decision"] == "keep_accepted_base"


def test_breadth_budget_pins_match_frozen_schedule():
    import json
    from pathlib import Path

    plan = json.loads(Path("docs/training/breadth-pilot-plan.json").read_text())
    for name, counts in pilot.BREADTH_COUNTS.items():
        assert counts == tuple(plan["arms"][name]["targets_by_update"])

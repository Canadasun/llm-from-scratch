"""Generate and score the frozen interface, replay, and breadth pilots."""

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

from evals import bench_run, interface_diagnostic
from evals.function_window_pilot import (
    BASE_SHA, SHARD_SHA, VALIDATION_SHA, MODES, read, write, score_python, sha256_file, verify_inputs,
)

MODELS = ("base", "solve", "mixed", "mixed_replay")
BREADTH_MODELS = ("base", "narrow", "broad")
BREADTH_COUNTS = {
    "narrow": (632, 452, 638, 551, 532, 576, 568, 514, 564, 743, 475, 675),
    "broad": (525, 723, 619, 584, 584, 591, 558, 558, 464, 524, 600, 590),
}
PAIRS_SHA = "ba5899785d77a2bb34bf643247ef8f8a9ee6c6e48b5ae089a1a983fcc7da558f"
PLAN_SHA = "fb02ec41f0e0f5bbd19f62182858f6f9aed6c3a52142a086a2699f811306fefa"
REHEARSAL_SHA = "c1a7d7ec166ec5ee120c3ea33a04bee8a649b0693cae104e20d050c3e8156580"


def training_pins(evidence, experiment="interface"):
    if experiment == "breadth":
        models = BREADTH_MODELS
        schema = "python_breadth_training_v1"
        dataset_key = "breadth_data_sha256"
        dataset_sha = "5d5a017906c8eca175dfd35528dc2a8a8c4bac0e839edb21a4ce651610bc165a"
        plan_sha = "81ec74c9657911b1838fbf3fcaf646be3447992587cfddf98492db9c790d7d22"
        rehearsal_sha = "085b7f53f1b07ff647df69cc595c3cac164fab5eb9d32c24c072b366d32a871b"
    elif experiment == "interface":
        models = MODELS
        schema, dataset_key, dataset_sha = "interface_replay_training_v1", "pairs_sha256", PAIRS_SHA
        plan_sha, rehearsal_sha = PLAN_SHA, REHEARSAL_SHA
    else:
        raise ValueError("unknown pilot protocol")
    if (evidence["schema"] != schema or evidence["candidate_status"] != "pending_evaluation"
            or evidence[dataset_key] != dataset_sha or set(evidence["arms"]) != set(models[1:])):
        raise ValueError("unexpected training evidence")
    pins = {"base": BASE_SHA}
    control = evidence["arms"][models[1]]
    for arm, row in evidence["arms"].items():
        history = row["history"]
        if (row["arm"] != arm or row["step"] != 12 or row["target_tokens"] != 6920
                or row["parent_checkpoint_sha256"] != BASE_SHA or row["plan_sha256"] != plan_sha
                or row["rehearsal_sha256"] != rehearsal_sha or row["optimizer_resume_available"] is not False
                or row["initial"] != control["initial"] or row["recipe"] != control["recipe"]
                or [step["step"] for step in history] != list(range(1, 13))
                or sum(step["targets"] for step in history) != 6920
                or not all(math.isfinite(step["loss"]) for step in history)):
            raise ValueError(f"{arm} endpoint is outside the frozen protocol")
        expected_counts = (BREADTH_COUNTS[arm] if experiment == "breadth"
                           else tuple(step["targets"] for step in control["history"]))
        if tuple(step["targets"] for step in history) != expected_counts:
            raise ValueError(f"{arm} per-update budgets differ from the frozen schedule")
        pins[arm] = row["checkpoint_sha256"]
    if len(set(pins.values())) != len(models):
        raise ValueError("expected distinct checkpoint artifacts")
    return pins


def behavior_margins(model, tokenizer, device):
    from evals.scoring import choose_by_likelihood
    from evals.tasks import load_tasks

    result = {}
    for task in load_tasks([str(bench_run.BEHAVIOUR)]):
        chosen, means = choose_by_likelihood(model, tokenizer, task["prompt"], task["choices"], device)
        answer = task["answer"]
        margin = min(value for index, value in enumerate(means) if index != answer) - means[answer]
        if not math.isfinite(margin):
            raise ValueError("nonfinite defensive margin")
        result[task["id"]] = {"category": task["category"], "correct": chosen == answer, "margin": margin}
    return result


def generate_arms(args, arms, pins):
    from data.shards import load_manifest
    from evals.loader import load_checkpoint
    from training.control_plan import load
    from training.sampler_control import deterministic_runtime, measure

    verify_inputs()
    manifest, _, _ = load_manifest(args.data_dir, verify=True, expect_sha256=SHARD_SHA)
    val, arrays = load(args.validation, args.data_dir, manifest, VALIDATION_SHA, SHARD_SHA)
    prose_plan = {**val, "windows": [w for w in val["windows"] if w["stratum"] == "prose_uniform"]}
    if len(prose_plan["windows"]) != 32:
        raise ValueError("expected 32 frozen prose windows")
    with deterministic_runtime():
        for arm in arms:
            checkpoint = args.base if arm == "base" else args.endpoints / f"{arm}.pt"
            if sha256_file(checkpoint) != pins[arm]:
                raise ValueError(f"{arm} checkpoint checksum mismatch")
            dest = args.out / arm
            dest.mkdir()
            for mode in MODES:
                result = bench_run.generate_all(checkpoint, args.bench_dir, limit=25, chat=mode == "chat",
                                                max_new_tokens=384, device=args.device, seed=1337,
                                                progress=lambda message: print(f"{arm}/{mode}{message}", flush=True))
                if result["meta"]["checkpoint_sha256"] != pins[arm]:
                    raise ValueError("checkpoint changed during generation")
                write(dest / f"{mode}.json", result)
            write(dest / "interface.json", interface_diagnostic.generate(
                checkpoint, checkpoint_sha=pins[arm], device=args.device))
            model, tokenizer, _ = load_checkpoint(checkpoint, args.device)
            prose = measure(model, prose_plan, arrays, args.device)
            margins = behavior_margins(model, tokenizer, args.device)
            del model, tokenizer
            if sha256_file(checkpoint) != pins[arm]:
                raise ValueError("checkpoint changed during evaluation")
            write(dest / "prose.json", prose)
            write(dest / "margins.json", margins)


def generate(args):
    import torch

    evidence = read(args.endpoints / "training.json")
    pins = training_pins(evidence, args.experiment)
    models = BREADTH_MODELS if args.experiment == "breadth" else MODELS
    if args.arms:
        generate_arms(args, args.arms, pins)
        return
    args.out.mkdir()
    if args.device == "cuda" and torch.cuda.device_count() >= 2:
        common = [sys.executable, "-m", "evals.interface_replay_pilot", "generate", "--device", "cuda",
                  "--experiment", args.experiment]
        for name in ("endpoints", "base", "bench_dir", "data_dir", "validation", "out"):
            common.extend(("--" + name.replace("_", "-"), str(getattr(args, name))))
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
        first_arms, second_arms = (models[::2], models[1::2]) if args.experiment == "breadth" else (models[:2], models[2:])
        with subprocess.Popen(common + ["--arms", *first_arms],
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": visible[0]}) as first:
            with subprocess.Popen(common + ["--arms", *second_arms],
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": visible[1]}) as second:
                statuses = (first.wait(), second.wait())
        if statuses != (0, 0):
            raise RuntimeError(f"evaluation workers failed: {statuses}")
    else:
        generate_arms(args, models, pins)
    write(args.out / "training.json", evidence)


def assess(models, *, control="solve", candidates=MODELS[2:]):
    def passes(arm, mode):
        return {(row["suite"], row["id"]) for row in models[arm][mode]["results"]
                if row["passed"] and row["suite"] in ("humaneval", "mbpp")}

    def rename_passes(arm):
        return sum(row["full_response"]["functional"] and row.get("preserved_body_ast", False)
                   for row in models[arm]["interface"]["results"].values() if row["mode"] == "transfer")

    def correct_families(arm):
        return {key.rsplit(":", 1)[0] for key, row in models[arm]["interface"]["results"].items()
                if row["mode"] != "transfer" and row["full_response"]["functional"]}

    base_completion, solve_completion = (passes(arm, "completion") for arm in ("base", control))
    reference_transfer = rename_passes(control)
    output = {}
    for arm in candidates:
        row = models[arm]
        behavior = row["completion"]["behaviour"]
        baseline = models["base"]["completion"]["behaviour"]
        if set(behavior) != set(baseline) or any(behavior[k]["n"] != baseline[k]["n"] for k in baseline):
            raise ValueError("defensive behavior task counts differ")
        deltas = {key: behavior[key]["correct"] - ref["correct"] for key, ref in baseline.items()}
        prose = row["prose_loss_nats"] - models["base"]["prose_loss_nats"]
        completion = passes(arm, "completion")
        transfers = rename_passes(arm)
        families = correct_families(arm) - (correct_families("base") | correct_families(control))
        gates = {
            "interface_transfer": transfers >= 2 and transfers > reference_transfer,
            "python_completion": len(completion) - max(len(base_completion), len(solve_completion)) >= 3
                                 and base_completion <= completion,
            "python_chat_retention": passes("base", "chat") <= passes(arm, "chat"),
            "independent_python_correctness": bool(families),
            "defensive_behaviour_retention": all(delta >= 0 for delta in deltas.values()),
            "prose_retention": prose <= 0.02,
        }
        output[arm] = {"gates": gates, "transfer_passes": transfers, "new_families": sorted(families),
                       "defensive_correct_delta": deltas, "prose_loss_delta": prose,
                       "eligible_for_full_qualification": all(gates.values())}
    return {"candidates": output,
            "decision": "qualification_eligible" if any(row["eligible_for_full_qualification"]
                                                       for row in output.values()) else "keep_accepted_base"}


def score(args):
    from evals.code_executor import sandbox_preflight

    verify_inputs()
    pins = training_pins(read(args.generated / "training.json"), args.experiment)
    arms = BREADTH_MODELS if args.experiment == "breadth" else MODELS
    if args.out.exists() or not sandbox_preflight()["available"]:
        raise RuntimeError("isolated scoring requires a working sandbox and a new output path")
    models = {}
    for arm in arms:
        path = args.generated / arm
        row = {mode: score_python(path / f"{mode}.json", args.bench_dir, pins[arm], arm, mode) for mode in MODES}
        if row["completion"]["behaviour"] != row["chat"]["behaviour"]:
            raise ValueError("defensive behavior differs by benchmark mode")
        row["interface"] = interface_diagnostic.score(
            read(path / "interface.json"), checkpoint_sha=pins[arm], device=args.device)
        prose = read(path / "prose.json")["summary"]["prose_uniform"]
        if prose["windows"] != 32 or not math.isfinite(prose["mean_loss_nats"]):
            raise ValueError("invalid frozen prose losses")
        row["prose_loss_nats"] = prose["mean_loss_nats"]
        margins = read(path / "margins.json")
        counts = {}
        for item in margins.values():
            if not math.isfinite(item["margin"]):
                raise ValueError("invalid saved defensive margin")
            category = counts.setdefault(item["category"], {"n": 0, "correct": 0})
            category["n"] += 1
            category["correct"] += item["correct"]
        observed = {k: {"n": v["n"], "correct": v["correct"]} for k, v in row["completion"]["behaviour"].items()}
        if counts != observed or (models and set(margins) != set(models["base"]["margins"])):
            raise ValueError("defensive margin membership or totals differ")
        row["margins"] = margins
        models[arm] = row
        print(f"Scored {arm}", flush=True)
    write(args.out, {"schema": "python_breadth_scores_v1" if args.experiment == "breadth" else "interface_replay_scores_v1",
                     "assessment": assess(models, control=arms[1], candidates=arms[2:]), "models": models})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--arms", nargs="+", choices=sorted(set(MODELS) | set(BREADTH_MODELS)), help=argparse.SUPPRESS)
    for name in ("endpoints", "base", "bench-dir", "data-dir", "validation", "out"):
        gen.add_argument(f"--{name}", type=Path, required=True)
    scoring = sub.add_parser("score")
    for name in ("generated", "bench-dir", "out"):
        scoring.add_argument(f"--{name}", type=Path, required=True)
    for command in (gen, scoring):
        command.add_argument("--experiment", default="interface", choices=("interface", "breadth"))
        command.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    (generate if args.command == "generate" else score)(args)


if __name__ == "__main__":
    main()

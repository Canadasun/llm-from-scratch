"""Generate and score the frozen paired pilot without modifying checkpoints."""

import argparse
import json
import math
from pathlib import Path

from evals.evidence import file_sha256 as sha256_file
from evals import bench_run, format_probe_run, raw_header_boundary

BASE_SHA = format_probe_run.BASE_SHA
PAIR_SHA = "374d3d5ffb492272bcb6dae831aa7fc72fe208f7fe35c5ef197a7d943122d6b5"
SHARD_SHA = "57af602d753c003ae446721d9ad25144c56a432e3b5daf52925a9b6ed9fafcfd"
VALIDATION_SHA = "3ee5f39fc87341ac1385792be86187fcadc3e1474e799aadeff540f774e67016"
BENCH_SHA = "0a97d6da0c8cf3c25ad81343a3f6f736cdc22cc769383bddfa57f4c8d1b28615"
BEHAVIOUR_SHA = "0e2ff73769e8574b36b5d102fbaca1539e91164ec17baaadbff276abbddccb87"
MODELS = ("base", "control", "treatment")
MODES = ("completion", "chat")


def read(path):
    return json.loads(path.read_text())


def write(path, content):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(content, stream, indent=2, sort_keys=True)
        stream.write("\n")


def training_pins(record):
    if record["schema"] != "function_window_pilot_training_v1" or record["qualification"] != "pending":
        raise ValueError("unexpected training evidence")
    arms = record["arms"]
    if set(arms) != set(MODELS[1:]):
        raise ValueError("missing paired endpoints")
    if any(arms["control"][key] != arms["treatment"][key] for key in ("initial", "recipe")):
        raise ValueError("unmatched training initialization or recipe")
    pins = {"base": BASE_SHA}
    for arm, row in arms.items():
        if (row["arm"] != arm or row["step"] != 64 or row["target_tokens"] != 2097152
                or row["parent_checkpoint_sha256"] != BASE_SHA or row["pair_plan_sha256"] != PAIR_SHA
                or row["optimizer_resume_available"] is not False):
            raise ValueError("endpoint is outside the frozen protocol")
        pins[arm] = row["checkpoint_sha256"]
    if len(set(pins.values())) != len(MODELS):
        raise ValueError("expected distinct endpoint artifacts")
    return pins


def verify_inputs():
    from evals.bench import FROZEN

    if sha256_file(FROZEN) != BENCH_SHA or sha256_file(bench_run.BEHAVIOUR) != BEHAVIOUR_SHA:
        raise ValueError("published evaluation fixtures changed")


def generate(args):
    from data.shards import load_manifest
    from evals.loader import load_checkpoint
    from training.control_plan import load
    from training.sampler_control import deterministic_runtime, measure

    evidence = read(args.endpoints / "training.json")
    pins = training_pins(evidence)
    checkpoints = {"base": args.base, **{arm: args.endpoints / f"{arm}.pt" for arm in MODELS[1:]}}
    for arm, path in checkpoints.items():
        if sha256_file(path) != pins[arm]:
            raise ValueError(f"{arm} checkpoint checksum mismatch")
    verify_inputs()
    manifest, _, _ = load_manifest(args.data_dir, verify=True, expect_sha256=SHARD_SHA)
    plan, arrays = load(args.validation, args.data_dir, manifest, VALIDATION_SHA, SHARD_SHA)
    prose_plan = {**plan, "windows": [w for w in plan["windows"] if w["stratum"] == "prose_uniform"]}
    if len(prose_plan["windows"]) != 32:
        raise ValueError("expected 32 frozen prose windows")

    args.out.mkdir()
    with deterministic_runtime():
        for arm in MODELS:
            checkpoint = str(checkpoints[arm])
            dest = args.out / arm
            dest.mkdir()
            for mode in MODES:
                result = bench_run.generate_all(checkpoint, args.bench_dir, limit=25, chat=mode == "chat",
                                                max_new_tokens=384, device=args.device, seed=1337)
                if result["meta"]["checkpoint_sha256"] != pins[arm]:
                    raise ValueError("checkpoint changed during Python generation")
                write(dest / f"{mode}.json", result)
            format_probe_run.generate(checkpoint, pins[arm], dest / "raw.json", args.device,
                                      format_probe_run.RAW_WRAPPER, checkpoint_pin=pins[arm])
            model, _, _ = load_checkpoint(checkpoint, args.device)
            prose = measure(model, prose_plan, arrays, args.device)
            del model
            if sha256_file(checkpoint) != pins[arm]:
                raise ValueError("checkpoint changed during prose evaluation")
            write(dest / "prose.json", prose)
    write(args.out / "training.json", evidence)


def assess(models):
    base, control, treatment = (models[arm] for arm in MODELS)

    def passing(model, mode):
        return {(row["suite"], row["id"]) for row in model[mode]["results"]
                if row["passed"] and row["suite"] in ("humaneval", "mbpp")}

    def families(model):
        return {row["family"] for row in model["raw"]["results"].values()
                if row["split"] == "evaluation" and row["functional"]}

    tc, bc, cc = (passing(model, "completion") for model in (treatment, base, control))
    new_families = families(treatment) - (families(base) | families(control))
    security = {
        category: treatment["completion"]["behaviour"][category]["correct"] - row["correct"]
        for category, row in base["completion"]["behaviour"].items()
    }
    prose_delta = treatment["prose_loss_nats"] - base["prose_loss_nats"]
    gates = {
        "python_completion": len(tc) - max(len(bc), len(cc)) >= 3 and bc <= tc,
        "python_chat_retention": passing(base, "chat") <= passing(treatment, "chat"),
        "separate_evaluation_family": bool(new_families),
        "defensive_behaviour_retention": all(delta >= 0 for delta in security.values()),
        "prose_retention": prose_delta <= 0.02,
    }
    return {"gates": gates, "new_raw_evaluation_families": sorted(new_families),
            "defensive_behaviour_correct_delta": security, "prose_loss_delta_nats": prose_delta,
            "decision": "eligible_for_full_qualification" if all(gates.values()) else "keep_accepted_base"}


def score_python(path, bench_dir, checkpoint_sha, arm, mode):
    generated = read(path)
    meta = generated["meta"]
    if (meta["checkpoint_sha256"] != checkpoint_sha or meta["limit"] != 25
            or meta["suites"] != list(bench_run.SUITES)
            or meta["decoding"] != {
                "greedy": True, "max_new_tokens": 384, "chat": mode == "chat",
                "stops": list(bench_run.STOPS), "seed_per_task": 1337,
            }
            or meta["behaviour_sha256"] != BEHAVIOUR_SHA):
        raise ValueError(f"{arm}/{mode} generation provenance mismatch")
    verdict = bench_run.score_all(generated, bench_dir, workers=1)
    errors = [(item["suite"], item["id"], item["status"], item["detail"])
              for item in verdict["results"] if item["status"] in ("unavailable", "error")]
    if errors:
        raise RuntimeError(f"isolated Python scoring incomplete for {arm}/{mode}: {errors[:8]}")
    return verdict


def score(args):
    from evals.code_executor import sandbox_preflight

    verify_inputs()
    pins = training_pins(read(args.generated / "training.json"))
    if not sandbox_preflight()["available"]:
        raise RuntimeError("isolated scoring sandbox is unavailable")
    if args.out.exists():
        raise ValueError("choose a new score path")
    models = {}
    for arm in MODELS:
        source = args.generated / arm
        row = {}
        for mode in MODES:
            row[mode] = score_python(source / f"{mode}.json", args.bench_dir, pins[arm], arm, mode)
        if row["completion"]["behaviour"] != row["chat"]["behaviour"]:
            raise ValueError("behavior measurement differs across generation modes")
        raw, tokenizer = read(source / "raw.json"), read(source / "tokenizer.json")
        if raw["meta"]["wrapper"] != format_probe_run.RAW_WRAPPER:
            raise ValueError("unexpected raw-header protocol")
        row["raw"] = format_probe_run.score(raw, tokenizer, checkpoint_pin=pins[arm])
        row["boundary"] = raw_header_boundary.measure(raw, tokenizer, functional=True, checkpoint_pin=pins[arm])
        prose = read(source / "prose.json")["summary"]["prose_uniform"]["mean_loss_nats"]
        if not math.isfinite(prose):
            raise ValueError("invalid prose loss")
        row["prose_loss_nats"] = prose
        models[arm] = row
        print(f"Scored {arm}", flush=True)
    result = assess(models)
    write(args.out, {"schema": "function_window_pilot_scores_v1", "assessment": result, "models": models})
    print(json.dumps(result, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inference = sub.add_parser("generate")
    for name in ("endpoints", "base", "bench-dir", "data-dir", "validation", "out"):
        inference.add_argument(f"--{name}", type=Path, required=True)
    inference.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    scoring = sub.add_parser("score")
    for name in ("generated", "bench-dir", "out"):
        scoring.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    (generate if args.command == "generate" else score)(args)


if __name__ == "__main__":
    main()

"""Train the two frozen breadth arms on a verified CUDA runtime."""

import argparse
import json
import tempfile
from pathlib import Path

from evals.evidence import file_sha256
from evals.format_probe_run import BASE_SHA
from training.breadth_pilot_rehearsal import DATA_SHA, PLAN_SHA, batch_report, load, read
from training.interface_pilot_train import ATTEMPTS, EXPECTED_TARGETS, preflight, train_arm
from training.sampler_control import deterministic_runtime

REHEARSAL_SHA = "085b7f53f1b07ff647df69cc595c3cac164fab5eb9d32c24c072b366d32a871b"
ARMS = ("narrow", "broad")


def verify_rehearsal(path, batches):
    report = read(path, REHEARSAL_SHA)
    if (report["schema"] != "python_breadth_rehearsal_v1" or report["plan_sha256"] != PLAN_SHA
            or report["checkpoint_sha256"] != BASE_SHA or report["optimizer_updates"] != 0
            or set(report["arms"]) != set(ARMS) or set(batches) != set(ARMS)):
        raise ValueError("rehearsal identity differs from the frozen pilot")
    evidence = report["arms"]
    for arm in ARMS:
        current = batch_report(batches[arm])
        expected = evidence[arm]
        if (any(expected[key] != value for key, value in current.items())
                or current["planned_updates"] != ATTEMPTS or current["targets"] != EXPECTED_TARGETS):
            raise ValueError(f"{arm} differs from the rehearsed masked batches")
    return evidence


def run(args, runtime):
    batches, tokenizer = load(args)
    evidence = verify_rehearsal(args.rehearsal, batches)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".breadth-pilot-", dir=args.out.parent) as folder:
        staging = Path(folder) / "endpoints"
        staging.mkdir()
        arms = {}
        for arm in ARMS:
            expected = {**evidence[arm], "targets_by_attempt": evidence[arm]["targets_by_update"]}
            arms[arm] = train_arm(arm, args, batches[arm], tokenizer, expected, staging,
                                  plan_sha=PLAN_SHA, rehearsal_sha=REHEARSAL_SHA)
        for field in ("initial", "recipe"):
            if arms["narrow"][field] != arms["broad"][field]:
                raise ValueError(f"breadth arms differ in {field}")
        if file_sha256(args.base) != BASE_SHA:
            raise ValueError("accepted checkpoint changed during training")
        report = {"schema": "python_breadth_training_v1", "candidate_status": "pending_evaluation",
                  "runtime": runtime, "breadth_data_sha256": DATA_SHA, "arms": arms}
        (staging / "training.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        staging.rename(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "train"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    paths = ("plan", "control", "new", "tokenizer", "base", "rehearsal", "out")
    for name in paths:
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        if any(getattr(args, name) is None for name in paths):
            parser.error("training requires all frozen artifact paths")
        if args.out.exists():
            parser.error("choose a new endpoint directory")
    with deterministic_runtime():
        runtime = preflight(args.device)
        print(json.dumps({"preflight": runtime}), flush=True)
        if args.command == "train":
            run(args, runtime)


if __name__ == "__main__":
    main()

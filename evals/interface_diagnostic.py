"""Verify the controls of the separate Python interface and correctness diagnostic."""

import argparse
import hashlib
import json
from pathlib import Path

from data import interface_diagnostic_tasks
from evals.code_executor import sandbox_preflight
from evals.format_probe import score_response


def verify():
    sandbox = sandbox_preflight()
    if not sandbox["available"]:
        raise RuntimeError("isolated Linux sandbox required")
    results = {}
    for task, wrong_body in interface_diagnostic_tasks.TASKS:
        controls = {
            "reference": task.header + task.body,
            "wrong_interface": "def wrong_name(" + task.arguments + "):\n" + task.body,
            "wrong_algorithm": task.header + wrong_body,
        }
        result = {label: score_response(task, "module", code) for label, code in controls.items()}
        if (not result["reference"]["functional"] or result["wrong_interface"]["format"]
                or not result["wrong_algorithm"]["format"] or result["wrong_algorithm"]["functional"]):
            raise RuntimeError(f"diagnostic controls did not separate outcomes for {task.family}")
        results[task.family] = result
    source = Path(interface_diagnostic_tasks.__file__)
    return {"schema": "python_interface_controls_v1", "sandbox": sandbox,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new report path")
    result = verify()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()

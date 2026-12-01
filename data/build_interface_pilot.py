"""Build and verify training-only matched Python prompt pairs."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

from data.curriculum_tasks import TASKS
from data.format_probe_tasks import TASKS as FORMAT_TASKS
from data.interface_diagnostic_tasks import TASKS as INTERFACE_TASKS
from evals.code_executor import evaluate_cases, sandbox_preflight


def hexdigest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def function(source):
    node, = ast.parse(source).body
    if not isinstance(node, ast.FunctionDef):
        raise ValueError("expected one function")
    return node


def body_key(node):
    return ast.dump(ast.Module(body=node.body, type_ignores=[]))


def verify_cases(source, name, cases):
    # The isolated evaluator compares values. Wrap exceptions as tagged values
    # and check the arguments after the authored function returns or raises.
    wrapper = f"""
def verify_reference(*args):
    from copy import deepcopy
    before = deepcopy(args)
    try:
        outcome = {{"value": {name}(*args)}}
    except Exception as exc:
        outcome = {{"raised": type(exc).__name__}}
    return [outcome, args == before]
"""
    expected = [{"args": case["args"], "expected": [
        {"raised": case["raises"]} if "raises" in case else {"value": case["expected"]}, True,
    ]} for case in cases]
    return evaluate_cases(source + "\n" + wrapper, "verify_reference", expected)


def build():
    sandbox = sandbox_preflight()
    if not sandbox["available"]:
        raise RuntimeError("isolated Linux reference verification required")
    heldout = [task for task in FORMAT_TASKS if task.split == "evaluation"]
    heldout.extend(task for task, _ in INTERFACE_TASKS)
    heldout_families = {task.family for task in heldout}
    heldout_bodies = {body_key(function(task.header + task.body)) for task in heldout}
    heldout_names = {task.name for task in heldout}
    rows, evidence = [], {}
    for task in sorted(TASKS, key=lambda item: item.family):
        if task.split != "train" or task.domain != "python":
            continue
        original = function(task.source)
        if (task.family in heldout_families or original.name in heldout_names
                or body_key(original) in heldout_bodies):
            raise ValueError(f"held-out overlap for {task.family}")
        name = f"{original.name}_result"
        old_header, body = task.source.split("\n", 1)
        new_header = old_header.replace(f"def {original.name}(", f"def {name}(", 1)
        response = f"{new_header}\n{body}"
        revised_spec = task.spec.replace(f"{original.name}(", f"{name}(")
        if task.spec == revised_spec:
            raise ValueError(f"specification has no replaceable signature for {task.family}")
        mutant = response.replace(*task.mutation, 1)
        if mutant == response:
            raise ValueError(f"missing negative control for {task.family}")
        if any(isinstance(node, ast.Name) and node.id == original.name for node in ast.walk(original)):
            raise ValueError("simple renaming cannot preserve a recursive body")
        positive = verify_cases(response, name, task.cases)
        negative = verify_cases(mutant, name, task.cases)
        if not positive.passed or negative.status != "failed":
            raise RuntimeError(f"reference or negative control failed to distinguish {task.family}: "
                               f"{positive.status}/{negative.status}")
        rows.append({
            "family": task.family, "split": "train", "source": task.source_file, "licences": ["MIT"],
            "solve": f"{revised_spec}\nReturn only the complete Python function.",
            "transfer": f"Rename this function to {name}. Preserve its body. Return only the complete Python function.\n\n{task.source}",
            "response": response,
        })
        evidence[task.family] = {"reference_cases": positive.cases_total,
                                 "mutant_cases_passed": negative.cases_passed,
                                 "response_sha256": hexdigest(response)}
    if len(rows) != 12 or len(evidence) != len(rows):
        raise ValueError("unexpected matched training membership")
    return {"schema": "interface_training_pairs_v1", "sandbox": sandbox,
            "heldout_families_excluded": sorted(heldout_families), "rows": rows, "evidence": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()

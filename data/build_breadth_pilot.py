"""Verify the new Python training families with the Linux function sandbox."""

import argparse
import hashlib
import json
from pathlib import Path

from data.breadth_pilot_tasks import TASKS
from data.build_interface_pilot import body_key, function, verify_cases
from data.curriculum_tasks import TASKS as CURRICULUM
from data.format_probe_tasks import TASKS as FORMAT
from data.interface_diagnostic_tasks import TASKS as INTERFACE
from data.verified_tasks import TASKS as SEED
from evals.code_executor import sandbox_preflight


def normalized_body(source):
    import ast

    node = function(source)
    for child in ast.walk(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            child.name = "function"
        elif isinstance(child, ast.Name):
            child.id = "variable"
        elif isinstance(child, ast.arg):
            child.arg = "argument"
    return body_key(node)


def build():
    sandbox = sandbox_preflight()
    if not sandbox["available"]:
        raise RuntimeError("isolated Linux verification required")
    heldout = [task for task in FORMAT if task.split == "evaluation"] + [task for task, _ in INTERFACE]
    known = [*CURRICULUM, *SEED]
    names = {task.family for task in known} | {task.family for task in heldout}
    structures = {normalized_body(task.source) for task in known}
    structures |= {normalized_body(task.header + task.body) for task in heldout}
    entries = {function(task.source).name for task in known} | {task.name for task in heldout}
    rows, evidence = [], {}
    for task in sorted(TASKS, key=lambda row: row.family):
        entry = function(task.source).name
        shape = normalized_body(task.source)
        if task.family in names or shape in structures or entry in entries or task.split != "train":
            raise ValueError(f"training family or normalized body overlap: {task.family}")
        names.add(task.family)
        structures.add(shape)
        entries.add(entry)
        old, new = task.mutation
        if task.source.count(old) != 1:
            raise ValueError(f"ambiguous control mutation: {task.family}")
        if len({json.dumps(case["args"], sort_keys=True) for case in task.cases}) < 4:
            raise ValueError(f"insufficient behavioral cases: {task.family}")
        reference = verify_cases(task.source, entry, task.cases)
        mutation = verify_cases(task.source.replace(old, new, 1), entry, task.cases)
        if not reference.passed or mutation.status != "failed":
            raise RuntimeError(f"{task.family}: reference {reference.status}, mutation {mutation.status}")
        rows.append({"family": task.family, "split": "train", "licences": ["MIT"],
                     "source": "data/breadth_pilot_tasks.py", "response": task.source,
                     "prompt": f"Implement {entry}. {task.spec}\nReturn only the complete Python function "
                               f"with this exact signature.\n{task.source.splitlines()[0]}\n"})
        evidence[task.family] = {"reference_cases": reference.cases_total,
                                 "mutant_cases_passed": mutation.cases_passed,
                                 "reference_sha256": hashlib.sha256(task.source.encode()).hexdigest()}
    return {"schema": "python_breadth_training_v1", "sandbox": sandbox, "rows": rows, "evidence": evidence,
            "excluded_evaluation_families": sorted(task.family for task in heldout)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = build()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()

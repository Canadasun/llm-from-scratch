"""Measure the first explicit Python function boundary in a frozen raw-header run."""

import argparse
import io
import json
from pathlib import Path
import tokenize

from evals.code_executor import sandbox_preflight
from evals.format_probe import check_shape, score_response
from evals.format_probe_run import BASE_SHA, RAW_WRAPPER, digest, probe_rows, validate


def first_body(header, response):
    source = io.StringIO(header + response)
    depth = 0
    try:
        tokens = iter(tokenize.generate_tokens(source.readline))
        for token in tokens:
            if token.type == tokenize.INDENT:
                depth += 1
            elif token.type == tokenize.DEDENT:
                depth -= 1
                if depth == 0:
                    following = next(tokens)
                    if (following.type not in (tokenize.ENDMARKER, tokenize.ERRORTOKEN)
                            and following.start[0] == token.start[0]):
                        lines = io.StringIO(response).readlines()
                        return "".join(lines[:token.start[0] - 2])
                    break
    except (SyntaxError, tokenize.TokenError, StopIteration):
        return None
    return None


def measure(saved, tokenizer, *, functional=False, checkpoint_pin=BASE_SHA):
    validate(saved, tokenizer, checkpoint_pin=checkpoint_pin)
    if saved["meta"]["wrapper"] != RAW_WRAPPER:
        raise ValueError("boundary check requires the frozen raw-header protocol")
    sandbox = sandbox_preflight() if functional else None
    if functional and not sandbox["available"]:
        raise RuntimeError(f"Linux sandbox unavailable; no host fallback ({sandbox.get('detail', 'unknown error')})")
    results = {}
    for task, mode, _ in probe_rows(RAW_WRAPPER):
        key = f"{task.family}:{mode}"
        body = first_body(task.header, saved["responses"][key]["response"])
        row = {"split": task.split, "body_lines": None, "functional": None,
               "status": "no_explicit_boundary"}
        if body is not None:
            shape = check_shape(task, "body", body)
            row.update(shape, body_lines=len(io.StringIO(body).readlines()),
                       status="pending" if shape["format"] else "format_rejected")
            if functional and shape["format"]:
                row.update(score_response(task, "body", body))
        results[key] = row
    summary = {}
    for split in ("train", "evaluation"):
        rows = [row for row in results.values() if row["split"] == split]
        summary[split] = {
            "tasks": len(rows),
            "boundaries": sum(row["body_lines"] is not None for row in rows),
            "syntax": sum(row.get("syntax", False) for row in rows),
            "shape": sum(row.get("format", False) for row in rows),
            "functional_passes": sum(row["functional"] is True for row in rows) if functional else None,
        }
    return {"schema": "raw_header_boundary_v1", "responses_sha256": digest(saved),
            "sandbox": sandbox, "summary": summary, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--functional", action="store_true")
    args = parser.parse_args()
    tokenizer = args.responses.with_name("tokenizer.json")
    if args.out.resolve() in (args.responses.resolve(), tokenizer.resolve()):
        parser.error("choose a separate output path")
    report = measure(json.loads(args.responses.read_text()), json.loads(tokenizer.read_text()),
                     functional=args.functional)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

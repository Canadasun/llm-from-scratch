"""Run the frozen Python interface and correctness diagnostic."""

import argparse
import ast
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from data import interface_diagnostic_tasks
from evals.code_executor import sandbox_preflight
from evals.format_probe import score_response
from evals.format_probe_run import BASE_SHA, TOKENIZER_SHA, digest, finish_tokens, tokenizer_digest
from evals.raw_header_boundary import first_body
from special_tokens import ASSISTANT, ENDOFTEXT, USER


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


BUDGET = 384
SEED = 1337
FIXTURE_SHA = "a2140b5ecc9075a2d17c889b81e03e1559059d8d69660044516c48cececba5f6"


def rows():
    for task, _ in interface_diagnostic_tasks.TASKS:
        renamed = replace(task, name=f"{task.name}_renamed")
        full = (f"{USER}{task.spec}\nReturn only a complete Python function with this exact signature.\n"
                f"{task.header}{ASSISTANT}")
        body = f"# {task.spec}\n{task.header}"
        transfer = (f"{USER}Rename the following function. Preserve its body and return only the complete "
                    f"Python function with this exact signature.\n{renamed.header}\n"
                    f"{task.header}{task.body}{ASSISTANT}")
        yield f"{task.family}:full", task, "module", full
        yield f"{task.family}:body", task, "body", body
        yield f"{task.family}:transfer", renamed, "module", transfer


def protocol(*, checkpoint_sha=BASE_SHA, device="cpu"):
    source = Path(interface_diagnostic_tasks.__file__)
    actual = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual != FIXTURE_SHA:
        raise ValueError("evaluation fixtures differ from the isolated control run")
    return {"fixture_sha256": actual, "checkpoint_sha256": checkpoint_sha, "tokenizer_sha256": TOKENIZER_SHA,
            "rows": {key: text for key, _, _, text in rows()}, "max_new_tokens": BUDGET,
            "seed_per_response": SEED, "temperature": 1.0, "top_k": 1, "context": 1024,
            "backend": f"{device}_float32_deterministic_math_sdpa", "truncation": "forbidden"}


def generate(base, *, checkpoint_sha=BASE_SHA, device="cpu"):
    import torch

    from evals.evidence import file_sha256
    from evals.loader import load_checkpoint
    from training.sampler_control import deterministic_runtime

    recipe = protocol(checkpoint_sha=checkpoint_sha, device=device)
    if file_sha256(base) != checkpoint_sha:
        raise ValueError("accepted checkpoint checksum mismatch")
    with deterministic_runtime(), torch.inference_mode():
        model, tokenizer, _ = load_checkpoint(base, device)
        tokenizer_state = tokenizer.to_dict()
        if tokenizer_digest(tokenizer_state) != TOKENIZER_SHA or model.cfg.block_size != 1024:
            raise ValueError("unexpected accepted tokenizer or context")
        stops = sorted(tokenizer.special_id(token) for token in (ASSISTANT, ENDOFTEXT, USER))
        responses = {}
        for key, _, _, text in rows():
            ids = tokenizer.encode(text, allowed_special="all")
            if len(ids) + BUDGET > model.cfg.block_size:
                raise ValueError("prompt and continuation do not fit the context")
            torch.manual_seed(SEED)
            output = model.generate(torch.tensor([ids], device=device), BUDGET, temperature=1.0, top_k=1, stop_ids=stops)
            generated = output[0, len(ids):].tolist()
            stop = finish_tokens(generated, stops, BUDGET)
            responses[key] = {**stop, "token_ids": generated, "prompt_tokens": len(ids),
                              "response": tokenizer.decode(generated[:stop["response_tokens"]])}
            print(f"{key} {stop['stop_reason']}", flush=True)
    if file_sha256(base) != checkpoint_sha:
        raise ValueError("accepted checkpoint changed during generation")
    return {"schema": "python_interface_responses_v1", "protocol_sha256": digest(recipe),
            "torch": str(torch.__version__), "tokenizer": tokenizer_state, "responses": responses}


def score(saved, *, checkpoint_sha=BASE_SHA, device="cpu"):
    from tokenization import from_dict

    if saved["schema"] != "python_interface_responses_v1" or saved["protocol_sha256"] != digest(protocol(checkpoint_sha=checkpoint_sha, device=device)):
        raise ValueError("unexpected diagnostic protocol")
    if tokenizer_digest(saved["tokenizer"]) != TOKENIZER_SHA:
        raise ValueError("accepted tokenizer checksum mismatch")
    tokenizer = from_dict(saved["tokenizer"])
    stops = sorted(tokenizer.special_id(token) for token in (ASSISTANT, ENDOFTEXT, USER))
    if set(saved["responses"]) != {key for key, _, _, _ in rows()}:
        raise ValueError("unexpected response membership")
    for key, _, _, text in rows():
        item = saved["responses"][key]
        count = len(tokenizer.encode(text, allowed_special="all"))
        if item["prompt_tokens"] != count or count + BUDGET > 1024:
            raise ValueError("prompt token metadata mismatch")
        ids = item["token_ids"]
        if any(type(token) is not int or not 0 <= token < tokenizer.vocab_size for token in ids):
            raise ValueError("invalid token ID")
        if any(item[field] != value for field, value in finish_tokens(ids, stops, BUDGET).items()):
            raise ValueError("stop metadata mismatch")
        if tokenizer.decode(ids[:item["response_tokens"]]) != item["response"]:
            raise ValueError("response text does not match token IDs")

    sandbox = sandbox_preflight()
    if not sandbox["available"]:
        raise RuntimeError("isolated Linux sandbox required")
    results = {}
    for key, task, mode, _ in rows():
        item = saved["responses"][key]
        response = item["response"]
        result = score_response(task, mode, response)
        row = {"mode": key.split(":")[-1], "full_response": result, "stop_reason": item["stop_reason"]}
        if row["mode"] == "transfer":
            row["preserved_body_ast"] = False
            if result["format"]:
                actual = ast.parse(response).body[0].body
                reference = ast.parse(task.header + task.body).body[0].body
                row["preserved_body_ast"] = (ast.dump(ast.Module(body=actual, type_ignores=[]))
                                             == ast.dump(ast.Module(body=reference, type_ignores=[])))
        if mode == "body":
            body = first_body(task.header, response)
            row["boundary"] = score_response(task, mode, body) if body is not None else None
        results[key] = row
    return {"schema": "python_interface_scores_v1", "sandbox": sandbox,
            "protocol_sha256": saved["protocol_sha256"], "responses_sha256": digest(saved), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("verify", "protocol", "generate", "score"), default="verify")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--responses", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new report path")
    if args.command == "generate" and args.base is None:
        parser.error("generate requires --base")
    if args.command == "score" and args.responses is None:
        parser.error("score requires --responses")
    if args.command == "generate":
        result = generate(args.base)
    elif args.command == "score":
        result = score(json.loads(args.responses.read_text()))
    elif args.command == "protocol":
        result = protocol()
    else:
        result = verify()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()

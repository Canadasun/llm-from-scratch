"""Extract just the frozen training replay tokens for the private GPU worker."""

import argparse
import json
from pathlib import Path

from evals.evidence import file_sha256
from evals.format_probe_run import TOKENIZER_SHA, tokenizer_digest
from tokenization import from_dict
from training.interface_pilot_rehearsal import PLAN_SHA, pack_prose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "tokenizer", "corpus", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output path")
    tokenizer_state = json.loads(args.tokenizer.read_text())
    if file_sha256(args.plan) != PLAN_SHA or tokenizer_digest(tokenizer_state) != TOKENIZER_SHA:
        raise ValueError("plan or tokenizer checksum mismatch")
    plan = json.loads(args.plan.read_text())
    packed = pack_prose(plan["slots"], from_dict(tokenizer_state), args.corpus)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(packed, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()

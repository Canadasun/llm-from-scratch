# Frozen raw-header continuation diagnostic

The accepted-model role-wrapped probe produced zero valid function shapes across
24 responses. This follow-up asks whether the same base can continue the same
tasks from a raw Python prefix. It adds one inference-only arm of 12 responses.

## Frozen protocol

- Use the six training-side and six evaluation families, signatures, and cases
  from the original format probe. All six evaluation families stay excluded
  from training.
- Prefix each task specification line with a Python comment marker, then append
  its exact function header including the trailing newline. Keep the specification
  text intact. The model supplies the indentation and body. The prompt contains
  zero role tokens and zero reference body tokens.
- Use the accepted checkpoint and tokenizer digests enforced by the runner.
  Use float32, deterministic math attention, seed 1337 per response, temperature
  1, top-k 1, the historical special-token stops, and a 384-token continuation
  budget. The pinned tokenizer encodes the raw prefixes in 31–38 tokens.
- The probe digest, binding the original suite and every raw prompt, is
  `ea07b34361c3cd82c3fdc781f79a16892c8193d6b704dbe5c81ccce2b64742bb`.
- Preserve the full generated suffix. Verify prompt hashes, prompt token counts,
  generated IDs, and stop metadata. Prepend the same function header for scoring
  and use the existing syntax, shape, and isolated functional checks. Report
  outcomes separately by split and include terminal-token versus budget counts.

Compare each task with its historical role-wrapped body result. A raw-header
functional success on an evaluation family provides evidence of continuation on
that family. Shape gains with no functional passes establish format gains only.
A zero-shape result leaves correctness unresolved. The raw prompt changes both
the wrapper and the placement of the specification and header, so the comparison
cannot attribute differences to role tokens alone. Record any hardware and
runtime differences from the historical run. This diagnostic carries no model
acceptance, training, or deployment decision.

## Training-only exposure check

The local training JSONL files were inspected using the accepted tokenizer.
Lengths below count response text tokens before any role or terminal tokens.

| Training file | Rows / families | Response tokens min / median / max | Starts with `def` | Starts indented or fenced | Over 384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verified seed | 54 / 18 | 25 / 47 / 88 | 54 | 0 | 0 |
| Curriculum v2 | 240 / 48 | 25 / 55 / 181 | 240 | 0 | 0 |

Verified seed contains 54 implementation rows. Curriculum v2 contains 144
implementation, 48 repair, and 48 preserve-correct rows. The training file
SHA256 hashes are respectively
`bdbb7706192624869127854f112e5a4aa3b208c1d1ef3b8d4ecf55561ed5dfb1`
and `0d560c7977ce6899636790831964273a0d86684a89096d15f3e45eab2e543a03`.
These counts describe the two authored instruction sets. Base pretraining
format exposure and generated response behavior are separate measurements.

## Run and score

Use the checksum-verified Phase 4 artifact identified as `llmfs-p4-base`.
The older local M3 release checkpoint has a different digest.

```sh
python -m evals.format_probe_run generate \
  --wrapper python_comment_then_header --device cuda \
  --checkpoint /path/to/accepted/ckpt.pt --out /path/to/new-run/responses.json
python -m evals.format_probe_run score \
  --responses /path/to/new-run/responses.json --out /path/to/new-run/scores.json
```

Use a fresh output directory and the existing Linux sandbox for scoring.

## November 25 result

The accepted checkpoint digest matched before and after inference. The run
used local x86_64 CPU and PyTorch 2.2.2. The historical instruction comparison
used Kaggle GPU, so the two runs differ in runtime as well as prompt protocol.
All 12 responses passed token and provenance validation.

| Split | Responses | Parseable raw continuations | Accepted function shape | Budget stops |
| --- | ---: | ---: | ---: | ---: |
| Training-side | 6 | 1 | 0 | 6 |
| Evaluation | 6 | 1 | 0 | 6 |

Ten assembled responses failed syntax and the two parseable responses failed the
single-function requirement. The historical role-wrapped body arm had zero valid
syntax and zero accepted shapes on both splits. The small raw syntax gain yielded
zero usable responses. All 12 responses reached 384 generated tokens without
a terminal token.

The local host had no bubblewrap. The comparison used static AST checks and
executed zero generated responses. Each task was rejected before functional
execution. Its functional status is recorded as format rejected. The result
does not measure correctness of an isolated function body or show what a
different stopping rule would do.

Raw responses, the tokenizer, and per-task comparisons are stored locally in
`llmfs-data/runs/raw-header-2026-11-25`. The canonical response digest is
`f481db0418533eaa7287e045db7db55776fc65f54c7c6e415b079fcf601cd043`.
No training followed. Use the existing [base exposure audit](base-diagnosis-2026-11-14.md)
to design the next diagnostic around reachable function bodies and response
boundaries before proposing a training run.

## November 30 offline boundary check

The rule selects the first Python lexical dedent out of the supplied function
when followed by a significant token on the same physical line. It excludes
synthetic end-of-input dedents and preserves the preceding generated text
verbatim. This rule found nine boundaries. All nine preceding bodies passed
the existing syntax and function-shape checks (five training-side, four
evaluation). The full-response scores remain the original results. Functional
correctness is pending isolated Linux scoring. No generated body ran locally.
The token-bound per-task report is stored alongside the responses as
`boundary-check.json`.

The reproducible boundary runner validates the complete original response artifact
and reads its sibling `tokenizer.json`. It writes separate results. On Linux,
with bubblewrap and libseccomp available, run the functional comparison with
the same inputs:

```sh
python -m evals.raw_header_boundary --functional \
  --responses /path/to/raw-header-2026-11-25/responses.json \
  --out /path/to/raw-header-2026-11-25/boundary-functional.json
```

Omit `--functional` to repeat the static check. The reproducible static
report is `boundary-v1.json`. An unavailable sandbox blocks functional scoring.

## Isolated functional result

The Linux Docker VM ran the scorer as an unprivileged user with networking
disabled. Bubblewrap and libseccomp passed the evaluator's canary before any
candidate was scored. The root-container attempt failed preflight. The accepted
run used the existing sandbox controls and the original response digest.

| Split | Scored bodies | Functional passes | Individual cases passed |
| --- | ---: | ---: | ---: |
| Training-side | 5 | 0 | 3 / 17 |
| Evaluation | 4 | 0 | 2 / 17 |

The functional report is `boundary-functional.json` beside the frozen
responses. Static eligibility and per-family membership match the earlier
boundary report. Explicit stopping would improve format on these examples.
The isolated results supply no evidence of a fully correct solution under
that rule. Keep the stop rule diagnostic and prioritize measuring complete
function-body exposure before proposing new training.

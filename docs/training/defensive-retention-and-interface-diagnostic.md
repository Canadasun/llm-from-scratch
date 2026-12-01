# Follow-up design for defensive retention and Python correctness

## Defensive decision margins

We recomputed all 45 existing behavior choices on CPU from all three
checksum-verified checkpoints. Every correctness label matched the GPU result.
The margin is the best distractor's mean token loss minus the correct choice's
mean token loss. Positive values favor the correct answer.

| Item | Accepted base | Control | Treatment |
| --- | ---: | ---: | ---: |
| CSV boundary | +0.01921 | −0.02259 | −0.02234 |
| Tool-output boundary | +0.00650 | −0.12837 | −0.15335 |

Both base decisions were close to the boundary. The tool-output decision moved
farther in both arms than the CSV decision. The shared direction makes a
common update effect plausible, but these measurements cannot establish cause
from one training seed. The local digest-verified report is
`behaviour-margins.json` beside the previous evaluation outputs.

A future matched control should compare the same Python update schedule with
and without a fixed allocation of independently sourced general-language replay.
The arms should consume the same total target tokens, with replay replacing
a fixed fraction of Python targets only in treatment. Match initialization
and optimizer schedules, and record margins and integer counts
for all frozen defensive categories. Keep the two regression items and their
paraphrases outside optimization and recipe selection. Use independently
authored retention checks for any subsequent experiment. This is a design
hypothesis and carries no training authorization.

## Separate Python interface diagnostic

Four new project-authored families are reserved for evaluation. The fixture
file includes 16 behavioral cases and three controls per family. The correct
reference must pass, a wrong-name control must fail the interface check, and
a correctly shaped wrong algorithm must fail the behavioral checks. All 12
controls produced their expected outcomes in the isolated Linux sandbox.
The [control report](interface-diagnostic-controls.json) binds the fixture hash.

For the model measurement, compare three conditions on the same frozen families.

1. **Full solution.** Provide the specification and exact signature. Measure
   syntax, function shape, and functional correctness.
2. **Body continuation.** Supply the exact signature in the prefix and score
   only the body it generates. Report the full-response and boundary results
   separately.
3. **Interface transfer.** Provide a verified function body in the prompt and
   ask for the complete function under a different supplied name. Check that
   the model can preserve a working body while meeting the interface.

Pin prompts and decoding before measuring. Use all four families and report
per-family outcomes with the isolated scorer. The interface-transfer condition
includes the solution intentionally and measures packaging. It contributes
zero credit toward held-out algorithmic correctness or model qualification.
Keep the four families outside any training data. No model generation or
training was performed on these fixtures in this stage.

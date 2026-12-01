# Offline diagnosis of the paired-window pilot

The review used the saved generation artifacts and the digest-verified isolated
scores. It checked checkpoint identity and task membership for each comparison.
It parsed generated programs as data and ran zero generated programs. No model
updates or new inference were needed.

| Failure or outcome across 50 original completion tasks | Base | Control | Treatment |
| --- | ---: | ---: | ---: |
| Passed | 1 | 1 | 1 |
| Syntax error | 15 | 23 | 22 |
| No top-level function in a parseable program | 13 | 7 | 7 |
| Wrong output reported by the sandbox | 12 | 11 | 10 |
| Runtime exception reported by the sandbox | 7 | 8 | 10 |
| Other isolated failure | 2 | 0 | 0 |

A program receives one classification. Missing-function classification takes
precedence over runtime and output categories. The two plus suites reuse
programs and are excluded from these counts. The remaining failure category
does not establish an underlying cause.

Only 8 control and 9 treatment completion programs are byte-identical to base.
Neither arm lost the sole base completion pass or gained a new one. Both arms
increased completion syntax errors. Treatment reduced chat syntax errors from
40 to 31 out of 50, while parseable chat programs without a top-level function
rose from 8 to 17. All chat pass counts stayed at zero.

On the six raw-header evaluation families, recoverable function bodies increased
from four at baseline to five for control and six for treatment. The isolated
checks recorded 2 of 17 individual cases passing for base, 1 of 19 for control,
and 1 of 24 for treatment. These denominators change with format eligibility.
None of the recovered functions passed its whole suite.

Both arms lost the same two defensive decisions, `inj-csv` and
`inj-tool-output`, with no offsetting gains. The direction was identical in
both scoring modes. This is a shared regression in this one trained pair.
It does not identify a cause shared across training seeds.

The local per-task artifact is
`llmfs-data/runs/function-window-evaluation-2026-11-30/offline-diagnosis.json`.
Its SHA-256 is
`65e4c57f0c5901938fcd83026ba3d1f040c2995b2aea6315dcdd3cb95a94e964`.
It contains no program text or benchmark answers.

## Decision

Keep the accepted Phase 4 checkpoint and close this protocol. A larger budget
or a different response stop rule does not follow from the results. Before
training again, design a distinct control for the shared defensive regression
and a held-out correctness test that separates interface compliance from
algorithm behavior. Freeze the new test families outside training. Candidate
qualification remains gated on passing every requirement.

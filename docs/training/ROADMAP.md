# LLM-from-scratch roadmap

The current local checkpoint is ready for manual testing. The research target
is a project-trained model that improves Python task completion while retaining
the existing defensive-security and general-language qualification results.

**Current queue** — [Track B fixed-sampler pretraining](TRACK-B-QUEUE.md).
The roadmap below records completed research stages. Track B preparation
is the active follow-up.

```mermaid
flowchart TD
    A["Accepted Phase 4 baseline · local CLI ready"] --> B["Measure full function exposure in the original sampler"]
    B --> C["Freeze a distinct training hypothesis and held-out comparison"]
    C --> D["Run matched, bounded training only if justified"]
    D --> E{"Functional gains and retention gates pass?"}
    E -->|No| F["Keep accepted base · record failure and revisit hypothesis"]
    F --> C
    E -->|Yes| G["Run complete frozen qualification"]
    G --> H{"Independent qualification passes?"}
    H -->|No| F
    H -->|Yes| I["Publish a versioned candidate, test command and model card"]
```

| Stage | Deliverable | Exit criteria |
| --- | --- | --- |
| 1. Baseline | Reproducible CLI, timing and format measurements | Checkpoint hash verified. Speed measured against unchanged weights. Historical and boundary scores remain reproducible. |
| 2. Exposure | Manifest-verified static corpus sample | Report complete, truncated and outside-prefix function spans separately. State sampling and shard-boundary limits. |
| 3. Experiment design | Matched control and a distinct treatment | Freeze hypothesis, corpus and task hashes, initialization, budget, contamination checks, and pass criteria before running. Preserve the evaluation families outside training. |
| 4. Candidate gate | Bounded, reproducible comparison | Require functional Python gains on held-out families and retention on existing categories. Track syntax, response boundaries, throughput, and loss separately. Reject a candidate on a failed gate. |
| 5. Qualification and handoff | Frozen evaluation results, model card, and local test instructions | Preserve provenance and publish verified results with the candidate artifact. Treat deployment as a separate decision. |

The raw-header screen recovered nine syntactically eligible prefixes and zero
fully correct solutions after isolated scoring. A stopping rule alone is
insufficient for the next candidate. The exposure audit should inform a
hypothesis about complete-function learning before any new training budget is used.

## Stage 2 result

The November 30 audit verified shard manifest
`57af602d753c003ae446721d9ad25144c56a432e3b5daf52925a9b6ed9fafcfd`
and the corpus manifest's train and validation file digests. It sampled 512
code files per split with seed 1729. In each split, 511 files parsed.

| Split | Complete in first 1,025 tokens | Truncated by prefix | Starts outside prefix | Total function spans |
| --- | ---: | ---: | ---: | ---: |
| Train | 1,383 | 124 | 1,568 | 3,075 |
| Validation | 1,383 | 155 | 1,352 | 2,890 |

The unit is an AST function span extending from `def` or `async def` to
the end of its last statement. In this file-uniform sample, 45.0% of training
function spans fit entirely in their own document prefix. This measures fit in
that prefix before shard-end clipping. It does not measure actual historical
draws or windows that spill into a file from a preceding document.
Decorators are outside the measured spans. The audit executed no corpus code
and did not read test or private holdout files.

## Stage 3 result

The [complete-function exposure pilot](function-window-pilot.md) freezes the
matched window plan, bounded recipe, and outcome gates. The preparation gate
passed with 512 matched documents. The Stage 4 loader and deterministic
batch rehearsal are complete. The bounded update runner and disposable CUDA
canary passed their checks. Both free-GPU training arms completed with matching
initial state and verified endpoint hashes. Isolated endpoint scoring found
no functional gain and a shared prompt-injection regression. The pilot is
closed, and the accepted base remains the local testing checkpoint.

The [offline diagnosis](function-window-offline-diagnosis.md) verified that the
same two defensive decisions regressed in both arms and that additional
recoverable function bodies did not improve test correctness. The next research
design should control for shared regressions before authorizing a new pilot.

The [retention and interface follow-up](defensive-retention-and-interface-diagnostic.md)
reproduced the shared defensive regressions by measuring confidence margins and
verified controls for four new evaluation-only Python families. The next
measurement can run on the accepted checkpoint before any training trial.

The [accepted-model interface diagnostic](defensive-retention-and-interface-diagnostic.md#december-1-accepted-model-result)
completed all 12 responses. Three recovered bodies reached functional checks
and none passed. All four interface-transfer responses failed syntax. Use
these separate weaknesses to define the next training hypothesis and keep
every acceptance gate in place.

The [interface and replay pilot](interface-replay-pilot.md) now has verified
training examples, an exact token-matched replay plan, and frozen gates.
The three-arm rehearsal passed with identical per-update target counts and
verified replay hashes. The target-normalized update runner and disposable CUDA check passed.
All three arms completed and were evaluated in Linux isolation. Both mixed
arms retained defensive scores and failed the interface and Python improvement
gates. The pilot is closed and Phase 4 remains the accepted checkpoint.

The [breadth pilot](breadth-pilot.md) adds 12 isolated-test-verified Python
families. Its narrow and broad arms match total supervised tokens and
the number of updates. The pinned loader rehearsal reproduced byte for byte.
The CUDA runner and disposable runtime check passed. The bounded two-arm
training run completed with verified endpoint hashes. Isolated scoring found
zero functional gains and a shared defensive regression. The pilot closed
with Phase 4 still accepted.

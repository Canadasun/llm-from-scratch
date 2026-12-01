# Queued development priorities

Owner direction, November 14, 2026: make this from-scratch model as capable as
possible at cybersecurity and Python programming. This is a long-term research
objective. A claim of being the smartest model requires independent comparative
evidence and is not established by this project.

See the [completion roadmap](ROADMAP.md) for the current stage and its evidence.

## Active queue

[Track B](TRACK-B-QUEUE.md) is the active research work. The frozen recipe and
exact-resume rehearsal passed. Resolve the measured free-GPU capacity gap
before launching the full fixed-sampler run.
The previous warm-start pilots and format diagnostics are complete. Use
their evidence to inform controls and keep their frozen tests outside
training.

The [breadth pilot](breadth-pilot.md#isolated-scoring-and-decision) is the
latest completed experiment. It doubled problem-family coverage at the
same small token budget, delivered zero new functional passes, and
regressed one shared defensive decision. Phase 4 remains accepted.

Track A follows successful model and release qualification plus explicit
go-live approval. Track C awaits a separate compute decision.

The from-scratch constraint remains: no imported pretrained weights or external
model API standing in for this model. Paid compute requires separate owner approval.
The deterministic scanner/verifier remains responsible for findings and verified
patches; training a candidate does not authorize a hosting rollout.

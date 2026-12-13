# Recorded SC summaries, shared MATH train 200

These are completed 200-question L40S runs at B=1024 and B=2048, N=2.
Only summaries and original manifests are included here; complete raw results remain in the owner's workspace.
B=4096 has not yet been verified locally and is not reported as complete.

The original manifests hash the full collection workspace. This release carries the SC runtime and evaluator,
with two launcher path/default changes for a fresh clone. Those changes produce new run IDs; do not use them to resume historical cloud runs.

Latency is batch submission to each parent request's final engine-step output (all N samples), at batch size 2.
Do not equate batch time divided by problems with single-request latency, or pool these data with older HF/4060/MATH-500 runs.

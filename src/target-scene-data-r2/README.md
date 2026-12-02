# Expanded public target-scene supervision

The first scene head used eight training seeds across the original mixed-profile reset set. This dataset increases coverage to 52 training, six validation and six test seeds across every published basic scene group.

All seeds are excluded from prior registered experiments, retained reset records, and target-scene training splits. The entire seed belongs to one split across all scene types. Only public front/left-wrist RGB is a model input; environment metadata is retained solely for offline labels and diagnostics. Collection runs one initial action and adds no policy-evaluation sample.

The existing reset collector is reused. The new entrypoint validates the preregistered split, preserves all collection errors, and checks the data-disk admission floor before each group. Existing native evaluations and their model checkpoints remain frozen.

This is additional supervised data, not a native success result. Model selection must use validation only; native validation of a newly selected model requires a separate experiment.

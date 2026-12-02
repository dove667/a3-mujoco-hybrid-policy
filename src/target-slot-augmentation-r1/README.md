# Local RGB color augmentation

Randomize chromatic patch pixels using continuous RGB tint and intensity while preserving neutral rims, highlights and dark edges. Train the same39,881-parameter slot model with the original seed-separated basic images and pose jitter, comparing learning rates0.0003 and0.001. The checkpoint is selected only from basic validation masks before measuring development stress records.

The selected0.001 checkpoint at1300 steps improves saved custom observation stress exact masks from5/18 to14/18 and high-confidence errors from6 to0. Independent basic originals regress204/204 to202/204 and jittered anchors201/204 to191/204. This model remains unadopted; active native trials retain the original slot weights.

- target_slot_augmentation.py: chromatic-pixel transformation.
- train_augmented_target_slots.py: two-rate training entrypoint.
- ../../experiments/2026-11-29-target-slot-color-augmentation-r1/summary.json: validation selection and test metrics.
- ../../checks/target-slot-color-augmentation-stress-r1.json: development observation stress comparison.

The stress suite informed the augmentation hypothesis. These updated results are development evidence and need fresh observations before a new generalization claim.

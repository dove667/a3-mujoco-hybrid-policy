# Initial target-slot occupancy

Small binary CNN (39,881 parameters) reads ten public-CAD RGB patches around a publicly inferred single small target pose. The actor replaces initial nonempty slot probabilities before the inherited remaining-slot planner; unsupported, large, multi-target and predicted-empty routes retain the parent behavior.

Training references existing reset images. Ground-truth initial poses and slot labels are offline training/diagnostic inputs only. Seed-separated datasets, pose jitter and brightness augmentation compare learning rates 0.0003 and 0.001; validation exact box masks select one checkpoint before test inspection. Public actor-domain checks separately use recorded RGB and predicted target poses.

- Model and sampler: target_slot_model.py
- Training: train_target_slots.py
- Experimental actor: target_slot_policy.py
- Training result: ../../experiments/2026-11-29-target-slot-occupancy-r1/summary.json
- Saved public input comparison: ../../checks/target-slot-public-inputs-r1.json
- Native development: ../../experiments/2026-11-29-target-slot-native14-r1/plan.json

The module is an experimental candidate. Offline occupancy accuracy does not establish closed-loop success. The inherited native harness uses a fresh process per episode.

# Nonempty target rim experiment

Extend the inherited consistent nominal-camera rim tracker to a confidently nonempty single cap10 target. The local-slot classifier supplies initial occupancy; the new tracker updates only the target pose before PLACE freeze. Source selection, grasp/contact feedback, model weights and rigid-outline acceptance remain unchanged.

The prototype follows a closed failure with a public frozen target reference 4.39mm from the initial physical pose, while the initial public contour estimate was 0.21mm away. This observation motivates a paired test; an exact physical replay has not yet established the collision mechanism.

- occupied_target_rim.py: supported nonempty template and unchanged rigid tracking behavior.
- occupied_target_rim_policy.py: local-slot control vs local-slot plus nonempty rim candidate.
- ../../experiments/2026-11-29-occupied-target-rim12-r1/plan.json: six retained development worlds, paired native control/candidate.

This candidate is unadopted. All physical labels remain offline diagnostics. The actor uses public RGB, nominal camera/CAD, inferred occupancy/pose and proprioception.

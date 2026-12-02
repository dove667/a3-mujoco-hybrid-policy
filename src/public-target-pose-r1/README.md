# Public target-pose experiment

This candidate adds a supervised RGB target-scene reader and pale-outline geometry to the existing learned-perception/rule-control system. The ACT checkpoint remains a compatibility load; ACT does not generate the motor actions.

Both comparison roles sanitize the outer task and seed to the same instruction, Fill in the box, and policy seed zero. Both compute the same new public target predictions. The candidate alone installs one confidently inferred target pose when it lies outside the previous local search bounds (yaw ±0.085 rad or XY ±0.045 m around nominal CAD).

The pose must have count confidence ≥0.95, a supported gray boundary with rectangle area ratio ≥0.8, and a model-to-geometry center change ≤0.02 m. Normal targets and multiple-target predictions pass through. Multi-target scheduling and partially occupied slot filling remain unresolved by this experiment.

The runtime reader takes RGB and nominal camera/CAD geometry derived from public robot state. It does not read evaluator TaskID, seed, quota, scene metadata, segmentation or object poses. Metadata is used separately in offline supervision and evaluation.

The initial scene geometry is retained during this prototype. A box moved by contact may invalidate it, so native motion, collision, release and post-release outcomes must be reviewed before adoption. The offline 100-scene result is development evidence, not a native success-rate gain.

# Nonempty packet spacing experiment

Place each new packet away from inferred existing target contents while preserving nominal row assignments. A free interval touching an occupied lower or upper neighbour shifts outward by at most4mm. Multiple new packets in a wholly empty column separate in both directions. A hole bounded by existing contents on both sides retains its nominal position. Nominal CAD limits every shifted packet to at least2mm from the box wall.

The initial occupancy mask and all target reservations must jointly cover exactly ten slots without overlap. The helper uses public inferred occupancy, nominal CAD and its own reservations. All vision weights, source/grasp/contact feedback, rim tracking and release rules remain unchanged.

- nonempty_packet_spacing.py: offsets and inherited placement-hook lifecycle.
- nonempty_spacing_policy.py: occupied-rim control vs occupied-rim plus spacing.
- ../../experiments/2026-11-29-nonempty-spacing12-r1/plan.json: six known development worlds, paired native trials.

Six new geometry/scope tests plus eight inherited spacing tests passed. Actual factory/reset/act startup passed for nonempty, empty-small and large observations; observed nonempty offsets are4,-4,4mm. The candidate remains unadopted pending closed paired results.

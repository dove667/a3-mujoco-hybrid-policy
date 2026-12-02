# Conditional slot color canonicalization

Keep the original slot classifier frozen. For chromatic pixels outside its nominal golden appearance, map local hue/saturation/value toward the training reference. Neutral rims/floor and already nominal patches pass through unchanged. The original observation is never mutated.

Three input/geometry tests passed. Development observation stress improves5/18 to14/18 exact masks,all14 supported cases confidently correct,no confident errors. Four unsupported coarse target poses remain unresolved. Old public actor inputs remain100/100 exact with19/20 confident nonempty masks. Check routing-equivalence evidence before considering adoption.

- target_slot_color_canonical.py: pixel-only transformation.
- ../../checks/target-slot-canonical-stress-r1.json: saved observation stress.
- ../../checks/target-slot-canonical-public-inputs-r1.json: public-input comparison.

This component is not active in any native actor. The stress suite informed its design;fresh observations and closed-loop validation remain necessary.

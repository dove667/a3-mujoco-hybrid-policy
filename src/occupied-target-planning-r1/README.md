# Occupied target planning

The existing scene head predicts per-slot occupancy, but the normal small-box controller still plans two five-cookie packets. A loaded recovery in a retained prefilled failure collided with the original cookies. This experiment tests changing the initial transfer plan from public occupancy while preserving source-window planning.

The selector accepts one publicly inferred capacity10 target, instance/goal confidence at least.95, exactly one column with all five slot probabilities at least.8 and another with all five at most.2. Slots alternate column0/column1 in the supervised CAD layout. Invalid20-slot tail outputs for the small target are ignored as slots, but must remain finite probabilities. Other occupancy patterns bypass this scoped experiment. No TaskID, seed, evaluator quota or simulator state enters this decision.

The planned controller counts become either[0,5] or[5,0] before any transfer action. The normal source windows, selected-column placement, contact/count checks and recovery remain in use. The skipped ledger is empty and marked skipped through the controller's existing zero-batch mechanism. Real factory verification and native paired evaluation are required before adoption. Variable prefill patterns require further work.

## Fixed consensus gate

The first retained-reset probe found three false half-filled activations among108 test images. The actor therefore also requires agreement with the existing four-class front-RGB context model at its frozen.95 threshold. The fixed pair yields five correct/no wrong activations on each108-image validation/test partition, with seven eligible images per partition; two joint errors remain among936 training images. Both known errors are included in the native development plan, alongside all five previously studied prefilled worlds, five variable-prefill worlds, an additional positive right-column fixture and four normal/rotation/two-target controls.

Control and candidate both compute the same public predictions and retain the existing two-target router. Only candidate changes the unstarted small controller's batch counts. The additional model's construction restores the Torch random stream. This is a scoped native experiment; it is not a claim to solve variable-count occupancy or to make the classifiers certain.

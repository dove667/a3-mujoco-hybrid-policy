# Expanded occupancy-context supervision

The frozen slot head confuses some variable-prefill images with a complete five-cookie column. The existing context classifier removes most such errors but has two known joint mistakes. This experiment fine-tunes the existing four-class context model using all936 training resets from the expanded dataset, along with every retained legacy context-training domain.

The model still receives front RGB at160×128 and the same64×64 target crop. Its local expert remains frozen. Train sampling balances classes and domain/class buckets, giving expanded-reset examples four times the weight of each legacy domain within a class. The label is empty, column0 full, column1 full or other, computed offline from actual configured slot occupancy. Task name and benchmark quota are absent from inputs.

Both learning rates1e−4/3e−4 use the same seed, batch64 and1000 updates. Selection considers expanded/legacy validation false routes before correct half-column coverage and macro accuracy. Step0 is eligible, so fine-tuning may keep the initializer. Only one best checkpoint per rate is retained, with a hard link to the selected checkpoint.

The prior108-image test partition has already informed gate development. It remains excluded from fitting and model selection, and any final comparison is labeled development checking. A new independent reset/native population is required before adopting this model. All active actors and the sealed34-case occupancy-plan experiment retain their original weights.

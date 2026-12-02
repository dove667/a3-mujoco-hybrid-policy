# Mixed-color fine-tuning

Initialize the original stable local-slot head and fine-tune with50percent original patches and50percent generic chromatic augmentation. Compare learning rates0.0001 and0.0003 for2000 steps each. A separate augmentation RNG preserves the original mini-batch/brightness stream. Select only by basic validation exact masks, confident errors and BCE before inspecting test/stress outputs.

The selected0.0003 checkpoint at2000 steps keeps204/204 independent original basic masks. Jittered masks remain weaker at193/204 versus201/204 for the original head. Saved public inputs are100/100 exact, but nonempty confidence coverage drops19/20 to18/20. Custom development stress is14/18 exact,9 confidently correct and0 confidently wrong. The model remains unadopted; running native evaluation retains the original head.

- fine_tune_target_slots.py: training entrypoint.
- ../../experiments/2026-11-29-target-slot-color-finetune-r2/summary.json: validation/test results.
- ../../checks/target-slot-color-finetune-stress-r2.json: stress comparison.
- ../../checks/target-slot-color-finetune-public-inputs-r2.json: old public actor-input diagnostic.

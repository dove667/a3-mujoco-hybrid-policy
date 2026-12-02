# Expanded-data target-scene refinement

Continue the full R1 target-scene network, including its learned output head, on the larger 18-type basic reset dataset. Architecture, public image inputs, task-balanced sampling, batch size32, AdamW and photometric augmentation are unchanged. Two plausible fine-tuning rates (0.0001/0.0003) each run2000 steps. Validation alone selects a checkpoint; the new seed-isolated test set is measured after selection, with the unchanged R1 model as a reference.

Each rate retains one best checkpoint, loss/validation curves and selection metadata. No policy checkpoint is replaced automatically. Improved center or occupancy error requires a separately frozen native evaluation and video review before adoption.

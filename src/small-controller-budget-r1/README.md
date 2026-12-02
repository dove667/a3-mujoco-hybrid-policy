# Owned small-controller horizon experiment

The source-window policy resets its controller to500 minus active-view steps. Native evaluations give6000 steps, but recovery/view/retry decisions still consult that legacy internal clock. A real factory fixture measured499 internal steps after a one-step source view. In retained failures, later empty-alignment retries occur after the remaining internal budget falls below the retry helper's300-step gate.

This experiment gives the publicly inferred small branch an owned6000-action horizon. The controller deadline is its own action count plus the remaining outer policy action count. Source-camera actions consume the same horizon. The actor reads neither evaluator task nor evaluator time limit. The large branch remains unchanged for a separate test.

Two new roles test budget synchronization alone and synchronization with the existing small empty-window retry. The original two roles are retained as controls. Models, proposals, contact/count guards and the four-millimeter slip threshold are unchanged. Known development worlds must be followed by new-seed validation before adoption.

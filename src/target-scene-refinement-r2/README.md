# Observed boundary-axis experiment

R1 used the coarse RGB angle to choose between two perpendicular rectangle axes. On ten fresh rotation worlds, four failed because that choice was wrong by about 90 degrees. R2 takes the visible long edge when the fitted rectangle is clearly elongated (aspect ratio at least 1.3), and retains the learned angle for near-square boundaries.

The scene model, position inference, 20 mm correction guard, contact checks and source controller are unchanged. Both roles use the same actor class and save the initial three RGB images as lossless PNG with decoded-pixel hashes. Only the geometry-axis function differs.

This comparison reuses the ten previously independent worlds as development feedback and adds ordinary small/large controls. Its results cannot be reported as a new independent test. Fresh worlds are required after this change is frozen.

The initial PNG capture is necessary because the previous lossy JPEG diagnostic changed a borderline 20 mm gate on one scene. Neither JPEG reconstruction nor an offline gate prediction substitutes for the actor's recorded live decision.

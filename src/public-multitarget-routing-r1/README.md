# Public target-instance routing experiment

The updated scene head recognizes two empty target instances, while the existing controller still sends both five-cookie batches to one box. This experiment changes only which publicly predicted box is used as the destination of each batch.

Both roles use the expanded scene head and R2 long-axis geometry. Candidate requires two instances with count confidence0.95, supported boundary area0.8, center refinement within20mm, predicted goal5 with confidence0.95, and all ten physical slot occupancy probabilities below0.05. Centers must be separated by at least the nominal short box width. These are public predictions and nominal CAD, with no evaluator task, seed, quota or private object state.

When the existing public-capacity branch has two five-cookie batches, the first batch uses target0 and the second target1. A destination switch clears the controller's prior target-box reference. Source planning, grasping, local column choice and placement/count verification remain unchanged, so native trials can establish whether destination routing alone is sufficient.

This is an initial experiment for two empty five-cookie targets. Unsupported geometry, other goals or occupied boxes retain the existing policy. Multiple boxes with other capacities and initially occupied targets remain research work; this module is not a complete filling planner.

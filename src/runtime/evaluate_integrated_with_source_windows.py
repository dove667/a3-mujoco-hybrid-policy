"""Route public inventory instructions to the existing distributed-grasp policy."""

from evaluate_integrated_source_and_release import IntegratedSourceAndRelease
from evaluate_research_hybrid_source_windows import ResearchHybridSourceWindows


class IntegratedWithSourceWindows(ResearchHybridSourceWindows, IntegratedSourceAndRelease):
    """Resolve inventory-based instructions before dispatching standard tasks."""

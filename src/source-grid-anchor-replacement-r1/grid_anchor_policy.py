"""Isolate RGB grid X prediction replacement on publicly replanned large sources."""
import centered_large_anchor_policy as parent
import large_upright_policy as proposal
from source_grid_x_anchor import SourceGridXAnchor


def find_legacy_anchor(root):
    pending = [root]
    visited = set()
    while pending:
        node = pending.pop()
        if node is None or id(node) in visited:
            continue
        visited.add(id(node))
        fields = getattr(node, "__dict__", {})
        anchor = fields.get("anchor")
        if anchor is not None and type(anchor).__name__ == "LearnedSourceAnchor":
            return anchor
        for name in ("inner", "policy", "active", "transfer"):
            value = fields.get(name)
            if value is not None:
                pending.append(value)
    return None


class GridAnchorDiagnostic(parent.ReplanGatedCenteredDiagnostic):
    replace_x = False

    def ensure_anchor(self):
        super().ensure_anchor()
        if (not self.replace_x or not self.started
            or self.events[0]["capacity"] != 20
            or getattr(self, "grid_x_anchor", None) is not None):
            return
        if not any(e.get("event") == "initial_rgb_large_source_replan"
                   and e.get("installed") is True for e in self.events):
            return
        probability = next((e["probability"] for e in self.events
                            if e.get("event") == "initial_rgb_source_occupancy"), None)
        anchor = find_legacy_anchor(self.inner)
        if anchor is None or probability is None or self.large_initial_endpoints is None:
            return
        self.grid_x_anchor = SourceGridXAnchor(
            anchor, self.large_initial_endpoints, probability, self.events.append)

    def close(self):
        helper = getattr(self, "grid_x_anchor", None)
        if helper is not None:
            helper.restore()
            self.grid_x_anchor = None
        super().close()


def make_control():
    GridAnchorDiagnostic.replace_x = False
    return proposal.make_policy(GridAnchorDiagnostic)


def make_candidate():
    GridAnchorDiagnostic.replace_x = True
    return proposal.make_policy(GridAnchorDiagnostic)

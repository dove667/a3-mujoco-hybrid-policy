"""Retry an empty visual source failure while preserving verified-payload history."""
from first_source_retry import FirstSourceRetryWindows


class SmallEmptySourceRetry(FirstSourceRetryWindows):
    def maybe_switch(self):
        batch = self.control.batch_index
        reports = [report for report in self.control.batch_reports
                   if report.get("batch_index") == batch]
        if any(report.get("count_verified") is True
               or report.get("grasp_verified") is True for report in reports):
            return
        super().maybe_switch()

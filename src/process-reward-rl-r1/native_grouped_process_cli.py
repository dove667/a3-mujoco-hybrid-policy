"""Use the same native CLI and cameras with the richer passive process-label observer."""
import native_process_cli
from quality_recorder import QualityProcessRecorder


if __name__ == '__main__':
    native_process_cli.ProcessRecorder = QualityProcessRecorder
    raise SystemExit(native_process_cli.main())

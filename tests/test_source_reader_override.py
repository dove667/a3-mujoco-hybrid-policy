"""Scope source reader replacement by checkpoint while preserving other readers."""

from source_reader_override import SourceReaderOverride


class Reader:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint

    def read(self, observation):
        return "original"


def test_only_presence_checkpoint_gets_local_reader(tmp_path):
    source = tmp_path / "presence.pt"
    upright = tmp_path / "upright.pt"
    calls = []

    class Local:
        def read(self, observation):
            calls.append(observation)
            return "local"

    original = Reader.__init__
    scope = SourceReaderOverride(Reader, source, lambda: Local())
    scope.install()
    try:
        presence_reader = Reader(source)
        upright_reader = Reader(upright)
        assert presence_reader.read({"rgb": 1}) == "local"
        assert upright_reader.read({"rgb": 1}) == "original"
        assert scope.instances == scope.reads == 1
    finally:
        scope.restore()
    assert Reader.__init__ is original
    assert Reader(source).read({}) == "original"


def test_parent_reset_close_cannot_disable_pending_install(tmp_path):
    class Parent:
        def reset(self):
            self.close()
            self.reader = Reader(tmp_path / "presence.pt")

        def close(self):
            scope = getattr(self, "scope", None)
            if scope is not None:
                scope.restore()

    class Local:
        def read(self, observation):
            return "local"

    class Policy(Parent):
        def reset(self):
            old = getattr(self, "scope", None)
            if old is not None:
                old.restore()
            self.scope = None
            pending = SourceReaderOverride(Reader, tmp_path / "presence.pt", Local)
            pending.install()
            super().reset()
            self.scope = pending

    policy = Policy()
    try:
        policy.reset()
        assert policy.reader.read({}) == "local"
        policy.reset()
        assert policy.reader.read({}) == "local"
    finally:
        policy.close()

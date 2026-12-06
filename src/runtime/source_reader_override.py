"""Replace only instances loaded from the declared source-presence checkpoint."""

from pathlib import Path


class SourceReaderOverride:
    def __init__(self, base_class, source_checkpoint, make_reader):
        self.base_class = base_class
        self.source_checkpoint = Path(source_checkpoint).resolve()
        self.make_reader = make_reader
        self.original = base_class.__init__
        self.instances = 0
        self.reads = 0
        self.installed = False

    def install(self):
        if self.installed:
            return
        if self.base_class.__init__ is not self.original:
            raise ValueError("Unexpected concurrent source reader constructor override")

        def initialize(instance, checkpoint, *args, **kwargs):
            self.original(instance, checkpoint, *args, **kwargs)
            if Path(checkpoint).resolve() != self.source_checkpoint:
                return
            local = self.make_reader()
            self.instances += 1

            def read(observation):
                self.reads += 1
                return local.read(observation)

            instance.read = read
            instance.local_source_reader = local

        self.wrapper = initialize
        self.base_class.__init__ = initialize
        self.installed = True

    def restore(self):
        if self.installed:
            if self.base_class.__init__ is not self.wrapper:
                raise ValueError("Source reader constructor changed outside its scope")
            self.base_class.__init__ = self.original
            self.installed = False

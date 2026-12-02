"""Use the pinned native CLI with a passive reward observer, preserving camera setup."""
from functools import wraps
from pathlib import Path
import sys

from a3_dual_arm_sim.workflows import benchmark as native
from a3_dual_arm_sim.workflows.benchmark_cookie_batch_cli import main as native_main
from process_recorder import ProcessRecorder, attach_recorder


def option(name):
    index = sys.argv.index(name)
    return sys.argv[index + 1]


def main():
    if option('--episodes') != '1' or option('--workers') != '1':
        raise ValueError('One seed/process required for process collection')
    output = Path(option('--output')).resolve()
    roots = [native.CookieBatchBenchmark, native.Cookie2x10Benchmark,
             native.CookieScenarioBenchmark]
    originals = {cls: cls.create_env for cls in roots}
    created = False

    def wrapper(original):
        @wraps(original)
        def create_env(self, *args, **kwargs):
            nonlocal created
            if created:
                raise ValueError('Unexpected second environment in one native case')
            env = original(self, *args, **kwargs)
            created = True
            return attach_recorder(env, ProcessRecorder(output.parent / 'process'))
        return create_env

    for cls, original in originals.items():
        cls.create_env = wrapper(original)
    try:
        return native_main()
    finally:
        for cls, original in originals.items():
            cls.create_env = original


if __name__ == '__main__':
    raise SystemExit(main())

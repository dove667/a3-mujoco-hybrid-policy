"""Adapt the native course evaluator to the frozen zero-MSAA renderer."""
import sys

OFFSCREEN_SAMPLES = 0


def native_cli(arguments):
    from a3_dual_arm_sim.workflows import benchmark_cookie_batch_cli as cli

    original_factory = cli.make_cookie_benchmark

    def make_benchmark(*args, **kwargs):
        benchmark = original_factory(*args, **kwargs)
        original_create = benchmark.create_env

        def create_env(*env_args, **env_kwargs):
            env = original_create(*env_args, **env_kwargs)
            if env.model.vis.quality.offsamples != 4:
                env.close()
                raise RuntimeError("Unexpected renderer sample count in the frozen simulator")
            env.model.vis.quality.offsamples = OFFSCREEN_SAMPLES
            print(f"OFFSCREEN_SAMPLES {env.model.vis.quality.offsamples}", flush=True)
            return env

        benchmark.create_env = create_env
        return benchmark

    original_argv = sys.argv
    cli.make_cookie_benchmark = make_benchmark
    sys.argv = ["benchmark_cookie_batch_cli", *arguments]
    try:
        return cli.main()
    finally:
        cli.make_cookie_benchmark = original_factory
        sys.argv = original_argv


if __name__ == "__main__":
    raise SystemExit(native_cli(sys.argv[1:]))

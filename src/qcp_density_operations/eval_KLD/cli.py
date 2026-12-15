"""Command-line definition for the KLD job."""

from .KLD_controller import KLD_controller


DESCRIPTION = "Compute the Kullback-Leibler divergence for a stockholder partition."
CONTROLLER = KLD_controller


def add_arguments(parser, input_path):
    for flag, key, value_type in (
        ("--threads", "hardware_setup.num_threads", int),
        ("--memory-limit", "hardware_setup.memory_limit", str),
        ("--workers", "kernel_settings.workers", int),
        ("--tile-size", "kernel_settings.tile_size", int),
        ("--density-block-size", "kernel_settings.density_block_size", int),
    ):
        parser.add_argument(flag, dest=key, type=value_type, help=f"Override {key}")
    for flag, name in (("--wfn", "wave_function"), ("--part", "stockholder_weights"), ("--density-file", "density_file")):
        field = CONTROLLER.model_fields[name]
        parser.add_argument(flag, dest=name, type=input_path, metavar=field.default, help=field.description)


def execute(config):
    from .eval_KLD import eval_KLD

    result = eval_KLD(config)
    result.drop_to_file(config.output_file)
    print(f"KLD = {result.kld_global}")

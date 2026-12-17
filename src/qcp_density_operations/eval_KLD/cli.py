"""Command-line definition for the KLD job."""

from .KLD_controller import KLD_controller


DESCRIPTION = "Compute the Kullback-Leibler divergence for a stockholder partition."
CONTROLLER = KLD_controller


def add_arguments(parser, input_path):
    parser.add_argument("--density-block-size", dest="density_evaluation.batch_size", type=int)
    parser.add_argument("--workers", dest="job_execution.workers", type=int)
    parser.add_argument("--tile-size", dest="job_execution.tile_size", type=int)
    parser.add_argument("--save-density", dest="density_evaluation.save_density", type=input_path)
    parser.add_argument("--part", dest="job_targets.stockholder_weights", type=input_path, metavar="<stockholder_weight_file>")
    parser.add_argument("--density-file", dest="density_evaluation.density_file", type=input_path)


def execute(config):
    from .eval_KLD import eval_KLD

    result = eval_KLD(config)
    result.drop_to_file(config.output_file)
    print(f"KLD = {result.kld_global}")

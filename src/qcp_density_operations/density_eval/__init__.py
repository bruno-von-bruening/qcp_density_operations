from pydantic import validate_call

from .defaults import choose_density_settings, choose_large_grid_settings, choose_worker_batch_size
from .evaluator import DensityEvaluator

val_call = validate_call(config=dict(arbitrary_types_allowed=True))

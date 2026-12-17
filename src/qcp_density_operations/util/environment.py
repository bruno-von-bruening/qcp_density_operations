from typing import Annotated, Literal, get_args

import numpy as np
from pydantic import BeforeValidator


DensityBackend = Literal["auto", "native", "gbasis"]
DENSITY_BACKENDS = get_args(DensityBackend)


def check_float_list(input):
    if isinstance(input, float):
        the_return=[ input ]
    elif isinstance(input, (list)):
        assert all([isinstance(x, float) for x in input]), f"Not a list of floats: {input}"
        the_return=input
    elif isinstance(input, np.ndarray):
        assert len(input.shape)==1, f"Not a one dimensional array: {input}"
        assert isinstance(input[0],float), f"Not a list of floats: {input.dtype}"
        the_return=input.tolist()
    assert isinstance(the_return, list),f"{check_float_list} is badly coded."
    return the_return

my_list_float=Annotated[list[float], BeforeValidator(check_float_list)]

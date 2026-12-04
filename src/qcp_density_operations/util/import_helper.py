from pydantic import BaseModel, ConfigDict
from typing import Tuple, Union, List

from warnings import warn

class myBM(BaseModel):
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra='forbid',
    )

import numpy as np
from qcp_global_utils.pydantic.pydantic import pdtc_file

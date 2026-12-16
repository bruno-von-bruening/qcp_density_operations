from pydantic import BaseModel, ConfigDict


class myBM(BaseModel):
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra='forbid',
    )

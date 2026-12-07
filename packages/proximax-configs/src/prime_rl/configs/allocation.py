"""Execution-only settings interpreted by the elastic run owner."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class AllocationPolicyConfig(BaseModel):
    """Choose a trainer/inference placement when the usable node count changes."""

    model_config = ConfigDict(extra="forbid")
    name: Annotated[str, StringConstraints(max_length=64, pattern=r"^[a-z][a-z0-9_]*$")]
    """Local policy identifier resolved against the elastic owner’s installed policies."""
    schedule: (
        dict[
            Annotated[str, StringConstraints(max_length=10, pattern=r"^[1-9][0-9]*$")],
            Annotated[int, Field(strict=True, gt=0, le=2**31 - 1)],
        ]
        | None
    ) = Field(default=None, max_length=256)
    """Optional lookup table from available node count to desired trainer GPU count."""

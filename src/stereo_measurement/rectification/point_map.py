from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, FloatArray


@dataclass(frozen=True)
class PointMap:
    """
    World points recovered from disparities, and whether each is valid.

    Parameters
    ----------
    points : FloatArray
        World points with shape (..., 3). Invalid points are NaN.
    is_valid : BoolArray
        Whether each disparity was positive and finite at a pixel inside the camera
        model's domain, with shape (...).
    """

    points: FloatArray
    is_valid: BoolArray

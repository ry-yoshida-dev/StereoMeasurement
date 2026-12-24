from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import FloatArray
from camera_parameter import Rays

from ...stereo_rig import AnyStereoRig
from ..triangulator import Triangulator


@dataclass(frozen=True)
class MidpointTriangulator(Triangulator):
    """
    The midpoint of the shortest segment between the two rays.

    Closed form and fast, but it minimizes distances in world space rather than
    image errors, so it favors the camera farther from the point.

    Parameters
    ----------
    parallel_tolerance : float, default 1e-12
        Rays whose squared sine of the angle between them is at most this are
        treated as parallel and yield no point.

    Raises
    ------
    ValueError
        If ``parallel_tolerance`` is negative or not finite.
    """

    parallel_tolerance: float = 1e-12

    def __post_init__(self) -> None:
        """Validate the tolerance."""
        if not (
            np.isfinite(self.parallel_tolerance) and self.parallel_tolerance >= 0.0
        ):
            raise ValueError(
                f"Invalid parallel tolerance: must be non-negative and finite, got {self.parallel_tolerance}."
            )

    @override
    def estimate(
        self,
        rig: AnyStereoRig,
        left_pixels: FloatArray,
        right_pixels: FloatArray,
        left_rays: Rays,
        right_rays: Rays,
    ) -> FloatArray:
        """Return the midpoints of the closest points of the rays."""
        left_directions = left_rays.directions
        right_directions = right_rays.directions
        offsets = left_rays.origins - right_rays.origins
        with np.errstate(divide="ignore", invalid="ignore"):
            cosines = np.sum(left_directions * right_directions, axis=-1)
            left_projections = np.sum(left_directions * offsets, axis=-1)
            right_projections = np.sum(right_directions * offsets, axis=-1)
            squared_sines = 1.0 - cosines**2
            left_distances = (
                cosines * right_projections - left_projections
            ) / squared_sines
            right_distances = (
                right_projections - cosines * left_projections
            ) / squared_sines
            midpoints = 0.5 * (
                left_rays.origins
                + left_distances[:, np.newaxis] * left_directions
                + right_rays.origins
                + right_distances[:, np.newaxis] * right_directions
            )
        is_valid = (
            left_rays.is_valid
            & right_rays.is_valid
            & (squared_sines > self.parallel_tolerance)
        )
        return np.where(is_valid[:, np.newaxis], midpoints, np.nan)

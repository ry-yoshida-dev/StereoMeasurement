from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import FloatArray
from camera_parameter import CameraModel, SingleCameraParameter
from rotation import SingleRotation


@dataclass(frozen=True)
class ProjectionJacobian:
    """
    Derivatives of a camera's pixel coordinates with respect to world points.

    They are central differences of ``SingleCameraParameter.project``, so they hold
    for every camera model, distortion included.

    Parameters
    ----------
    relative_step : float, default 1e-6
        Step of the differences relative to the distance of each point from the
        world origin, and absolute for points within unit distance of it.

    Raises
    ------
    ValueError
        If ``relative_step`` is not positive and finite.
    """

    relative_step: float = 1e-6

    def __post_init__(self) -> None:
        """Validate the step."""
        if not (np.isfinite(self.relative_step) and self.relative_step > 0.0):
            raise ValueError(
                f"Invalid relative step: must be positive and finite, got {self.relative_step}."
            )

    def jacobians[M: CameraModel, S: SingleRotation](
        self,
        camera: SingleCameraParameter[M, S],
        points: npt.ArrayLike,
    ) -> FloatArray:
        """
        Return d(pixel) / d(world point) at each point.

        Parameters
        ----------
        camera : SingleCameraParameter
            Camera that projects the points.
        points : array_like
            World points with shape (M, 3).

        Returns
        -------
        FloatArray
            Jacobians with shape (M, 2, 3). Rows of points that do not project
            validly hold unspecified values.

        Raises
        ------
        ValueError
            If ``points`` does not have shape (M, 3).
        """
        array = np.asarray(points, dtype=np.float64)
        if array.ndim != 2 or array.shape[-1] != 3:
            raise ValueError(
                f"Invalid points: must have shape (M, 3), got shape {array.shape}."
            )
        count = len(array)
        steps = self.relative_step * np.maximum(np.linalg.norm(array, axis=-1), 1.0)
        offsets = np.eye(3)[:, np.newaxis, :] * steps[np.newaxis, :, np.newaxis]
        shifted = np.concatenate(
            [array[np.newaxis] + offsets, array[np.newaxis] - offsets]
        )
        pixels = camera.project(shifted.reshape(-1, 3)).pixels.reshape(2, 3, count, 2)
        differences = cast(FloatArray, pixels[0] - pixels[1]) / (
            2.0 * steps[np.newaxis, :, np.newaxis]
        )
        jacobians: FloatArray = np.transpose(differences, (1, 2, 0))
        return jacobians

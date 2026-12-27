from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from array_type import FloatArray
from camera_parameter import CameraModel, DerivativeMethod, SingleCameraParameter
from rotation import SingleRotation


@dataclass(frozen=True)
class ProjectionJacobianCalculator:
    """
    Computes the derivatives of a camera's pixel coordinates with respect to world points.

    They are ``SingleCameraParameter.jacobians``, which hold for every camera
    model, distortion included.

    Parameters
    ----------
    method : DerivativeMethod, default DerivativeMethod.ANALYTIC
        How the derivatives are computed: exactly, or by central differences.
    relative_step : float, default 1e-6
        Step of central differences relative to the distance of each point from
        the camera center, and absolute for points within unit distance of it.

    Raises
    ------
    ValueError
        If ``relative_step`` is not positive and finite.
    """

    method: DerivativeMethod = DerivativeMethod.ANALYTIC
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
        return camera.jacobians(
            array, method=self.method, relative_step=self.relative_step
        ).points

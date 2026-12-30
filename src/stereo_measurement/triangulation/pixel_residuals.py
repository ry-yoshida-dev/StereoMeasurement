from __future__ import annotations

import numpy as np
from array_type import FloatArray
from camera_parameter import (
    CameraModel,
    EquirectangularCameraModel,
    SingleCameraParameter,
)
from rotation import SingleRotation


class PixelResiduals:
    """Offsets of projected from observed pixels, the short way around a panorama."""

    @staticmethod
    def between[M: CameraModel, S: SingleRotation](
        camera: SingleCameraParameter[M, S],
        projected: FloatArray,
        observed: FloatArray,
    ) -> FloatArray:
        """
        Return the projected minus the observed pixels.

        A panorama continues at its opposite side, so there pixels on either side
        of the seam are close, not a turn apart.

        Parameters
        ----------
        camera : SingleCameraParameter
            Camera of both pixels.
        projected : FloatArray
            Projected pixels with shape (M, 2).
        observed : FloatArray
            Observed pixels with shape (M, 2).

        Returns
        -------
        FloatArray
            Residuals with shape (M, 2).
        """
        residuals = projected - observed
        model = camera.intrinsic.camera_model
        if isinstance(model, EquirectangularCameraModel):
            turn = 2.0 * np.pi * float(model.fx)
            residuals[:, 0] -= turn * np.round(residuals[:, 0] / turn)
        return residuals

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, FloatArray
from camera_parameter import CameraModel, SingleCameraParameter
from rotation import SingleRotation

_UNSEEN_PIXEL = -1e6


@dataclass(frozen=True)
class SamplingMap:
    """
    Where each pixel of a target image samples a source image, such as for ``cv2.remap``.

    Parameters
    ----------
    pixels : FloatArray
        Source pixel coordinates with shape (height, width, 2), in the source's
        pixel origin. ``cv2.remap`` expects ``PixelOrigin.CENTER``. Directions that
        the source camera model cannot see hold a pixel far outside the image, so
        that they render as its border.
    is_valid : BoolArray
        Whether each target pixel samples a point inside the source image, with
        shape (height, width).
    """

    pixels: FloatArray
    is_valid: BoolArray

    @classmethod
    def between[
        TM: CameraModel,
        TS: SingleRotation,
        SM: CameraModel,
        SS: SingleRotation,
    ](
        cls,
        target: SingleCameraParameter[TM, TS],
        source: SingleCameraParameter[SM, SS],
    ) -> SamplingMap:
        """
        Map every pixel center of ``target`` to the source pixel seen in the same direction.

        Only the orientations of the cameras relate the images, as if they shared a
        center; rectification keeps each center, so its maps are exact.

        Parameters
        ----------
        target : SingleCameraParameter
            Camera of the image to render.
        source : SingleCameraParameter
            Camera of the image to sample.
        """
        intrinsic = target.intrinsic
        width = int(intrinsic.width)
        height = int(intrinsic.height)
        center = intrinsic.pixel_origin.corner_offset + 0.5
        columns, rows = np.meshgrid(
            np.arange(width, dtype=np.float64) + center,
            np.arange(height, dtype=np.float64) + center,
        )
        rays = intrinsic.unproject(np.stack([columns.ravel(), rows.ravel()], axis=-1))
        directions = (
            rays.directions
            @ target.extrinsic.rotation_matrix
            @ source.extrinsic.rotation_matrix.T
        )
        projected = source.intrinsic.project(directions)
        is_seen = rays.is_valid & projected.is_valid
        pixels = np.where(is_seen[:, np.newaxis], projected.pixels, _UNSEEN_PIXEL)
        return cls(
            pixels=pixels.reshape(height, width, 2),
            is_valid=(is_seen & source.intrinsic.contains(pixels)).reshape(
                height, width
            ),
        )

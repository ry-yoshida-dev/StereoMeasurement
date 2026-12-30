from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np
import numpy.typing as npt
from array_type import FloatArray
from camera_parameter import PinholeCameraModel, SingleCameraParameter
from rotation import SingleRotation

from .point_map import PointMap

_RELATIVE_TOLERANCE = 1e-6

_LeftRotationT = TypeVar("_LeftRotationT", bound=SingleRotation, covariant=True)
_RightRotationT = TypeVar("_RightRotationT", bound=SingleRotation, covariant=True)


@dataclass(frozen=True, eq=False)
class RectifiedStereoRig(Generic[_LeftRotationT, _RightRotationT]):
    """
    Two pinhole cameras of one orientation and intrinsics, offset along their x axis.

    A point seen at left pixel (x, y) appears at right pixel (x - d, y), and its
    depth is ``f * B / d`` for the disparity d, the focal length f, and the
    baseline length B.

    Parameters
    ----------
    left_camera : SingleCameraParameter[PinholeCameraModel, SingleRotation]
        Rectified left camera.
    right_camera : SingleCameraParameter[PinholeCameraModel, SingleRotation]
        Rectified right camera.

    Raises
    ------
    ValueError
        If the cameras differ in intrinsics, orientation, or handedness, or the
        right camera center is not on the positive x axis of the left camera.
    """

    left_camera: SingleCameraParameter[PinholeCameraModel, _LeftRotationT]
    right_camera: SingleCameraParameter[PinholeCameraModel, _RightRotationT]

    def __post_init__(self) -> None:
        """Check that the cameras form a rectified pair."""
        left = self.left_camera
        right = self.right_camera
        if not (
            np.allclose(
                left.intrinsic.camera_model.parameters,
                right.intrinsic.camera_model.parameters,
            )
            and np.array_equal(left.intrinsic.image_size, right.intrinsic.image_size)
            and left.intrinsic.pixel_origin is right.intrinsic.pixel_origin
        ):
            raise ValueError(
                "Invalid rectified stereo rig: the cameras must share intrinsics."
            )
        if left.coordinate_handedness is not right.coordinate_handedness or not (
            np.allclose(
                left.extrinsic.rotation_matrix,
                right.extrinsic.rotation_matrix,
                atol=_RELATIVE_TOLERANCE,
            )
        ):
            raise ValueError(
                "Invalid rectified stereo rig: the cameras must share orientation and handedness."
            )
        offset = left.extrinsic.transform_points(
            right.extrinsic.camera_center[np.newaxis]
        ).reshape(3)
        forward = offset[:1]
        if not (
            np.all(forward > 0.0)
            and np.all(np.abs(offset[1:]) <= _RELATIVE_TOLERANCE * forward)
        ):
            raise ValueError(
                "Invalid rectified stereo rig: the right camera center must lie on the positive x axis of the left camera, "
                + f"got {offset} in the left camera frame."
            )

    @property
    def baseline_length(self) -> float:
        """Return the distance B between the camera centers."""
        return float(
            np.linalg.norm(
                self.right_camera.extrinsic.camera_center
                - self.left_camera.extrinsic.camera_center
            )
        )

    @property
    def focal_length(self) -> float:
        """Return the horizontal focal length f in pixels."""
        return float(self.left_camera.intrinsic.camera_model.fx)

    def depths(self, disparities: npt.ArrayLike) -> FloatArray:
        """
        Return the depth ``f * B / d`` along the viewing direction.

        Parameters
        ----------
        disparities : array_like
            Disparities d in pixels, of any shape.

        Returns
        -------
        FloatArray
            Depths of the same shape, in world units, NaN where d is not positive.
        """
        array = np.asarray(disparities, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                array > 0.0, self.focal_length * self.baseline_length / array, np.nan
            )

    def depth_standard_deviations(
        self,
        disparities: npt.ArrayLike,
        disparity_standard_deviations: npt.ArrayLike,
    ) -> FloatArray:
        """
        Return the first-order standard deviation ``f * B * σ / d²`` of each depth.

        Equivalently ``Z² * σ / (f * B)``: the error grows with the square of the
        depth.

        Parameters
        ----------
        disparities : array_like
            Disparities d in pixels.
        disparity_standard_deviations : array_like
            Standard deviations σ of the disparities in pixels, broadcastable with
            ``disparities``.

        Returns
        -------
        FloatArray
            Standard deviations in world units, NaN where d is not positive.

        Raises
        ------
        ValueError
            If a standard deviation is negative or not finite.
        """
        deviations = np.asarray(disparity_standard_deviations, dtype=np.float64)
        if not (np.all(np.isfinite(deviations)) and np.all(deviations >= 0.0)):
            raise ValueError(
                "Invalid disparity standard deviations: must be finite and non-negative."
            )
        array = np.asarray(disparities, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                array > 0.0,
                self.focal_length * self.baseline_length * deviations / array**2,
                np.nan,
            )

    def points(
        self, left_pixels: npt.ArrayLike, disparities: npt.ArrayLike
    ) -> PointMap:
        """
        Return the world points at left pixels with the given disparities.

        Parameters
        ----------
        left_pixels : array_like
            Rectified left pixel coordinates with shape (..., 2).
        disparities : array_like
            Disparities in pixels with shape (...).

        Raises
        ------
        ValueError
            If the shapes do not match.
        """
        pixels = np.asarray(left_pixels, dtype=np.float64)
        array = np.asarray(disparities, dtype=np.float64)
        if pixels.shape != (*array.shape, 2):
            raise ValueError(
                f"Invalid disparities: left pixels must have shape {(*array.shape, 2)}, got shape {pixels.shape}."
            )
        rays = self.left_camera.intrinsic.unproject(pixels.reshape(-1, 2))
        depths = self.depths(array).reshape(-1)
        is_valid = rays.is_valid & np.isfinite(array).reshape(-1) & np.isfinite(depths)
        with np.errstate(divide="ignore", invalid="ignore"):
            camera_points = (
                rays.directions * (depths / rays.directions[:, 2])[:, np.newaxis]
            )
        points = self.left_camera.extrinsic.transform_points_to_world(camera_points)
        points[~is_valid] = np.nan
        return PointMap(
            points=points.reshape(pixels.shape[:-1] + (3,)),
            is_valid=is_valid.reshape(array.shape),
        )

    def point_map(self, disparity_map: npt.ArrayLike) -> PointMap:
        """
        Return the world point at every pixel of a disparity map of the left image.

        Parameters
        ----------
        disparity_map : array_like
            Disparities in pixels with shape (height, width) of the rectified images.
            Non-positive or non-finite values mark pixels without a match.

        Returns
        -------
        PointMap
            Points with shape (height, width, 3).

        Raises
        ------
        ValueError
            If the map does not have the rectified image size.
        """
        array = np.asarray(disparity_map, dtype=np.float64)
        intrinsic = self.left_camera.intrinsic
        expected = (int(intrinsic.height), int(intrinsic.width))
        if array.shape != expected:
            raise ValueError(
                f"Invalid disparity map: must have shape {expected}, got shape {array.shape}."
            )
        center = intrinsic.pixel_origin.corner_offset + 0.5
        columns, rows = np.meshgrid(
            np.arange(expected[1], dtype=np.float64) + center,
            np.arange(expected[0], dtype=np.float64) + center,
        )
        return self.points(np.stack([columns, rows], axis=-1), array)

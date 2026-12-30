from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np
import numpy.typing as npt
from array_type import FloatArray
from camera_parameter import (
    CameraModel,
    CoordinateHandedness,
    PinholeCameraModel,
    ProjectedPoints,
    Rays,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)
from handedness_rotation import HandednessMismatchError
from rotation import SingleRotation

from .rectification import RectifiedStereoRig, SamplingMap, StereoRectification

_DEGENERACY_TOLERANCE = 1e-9
# Distance of the camera centers, relative to their distance from the world origin,
# that rounding alone produces: 16 units in the last place.
_COINCIDENCE_TOLERANCE = 16.0 * float(np.finfo(np.float64).eps)

_LeftModelT = TypeVar("_LeftModelT", bound=CameraModel, covariant=True)
_LeftRotationT = TypeVar("_LeftRotationT", bound=SingleRotation, covariant=True)
_RightModelT = TypeVar("_RightModelT", bound=CameraModel, covariant=True)
_RightRotationT = TypeVar("_RightRotationT", bound=SingleRotation, covariant=True)


@dataclass(frozen=True, eq=False)
class StereoRig(Generic[_LeftModelT, _LeftRotationT, _RightModelT, _RightRotationT]):
    """
    Two calibrated cameras that observe the same scene.

    Each camera may use any camera model. World points and the baseline are in the
    units of the extrinsics' translations, which fix the scale of every measurement.

    Parameters
    ----------
    left_camera : SingleCameraParameter
        Reference camera.
    right_camera : SingleCameraParameter
        Second camera, in the same world frame.

    Raises
    ------
    HandednessMismatchError
        If the cameras have different handedness.
    ValueError
        If both cameras are at the same position, up to rounding.

    Examples
    --------
    >>> import numpy as np
    >>> from camera_parameter import PixelOrigin, SingleExtrinsic, SingleIntrinsic
    >>> from rotation import RotationMatrix
    >>> intrinsic = SingleIntrinsic.from_field_of_view(
    ...     np.deg2rad(60.0), image_size=(640, 480), pixel_origin=PixelOrigin.CENTER
    ... )
    >>> def camera_at(x: float) -> SingleCameraParameter:
    ...     extrinsic = SingleExtrinsic.from_matrix(
    ...         np.hstack([np.eye(3), [[-x], [0.0], [0.0]]]),
    ...         RotationMatrix,
    ...         CoordinateHandedness.RIGHT,
    ...     )
    ...     return SingleCameraParameter(intrinsic=intrinsic, extrinsic=extrinsic)
    >>> rig = StereoRig(left_camera=camera_at(0.0), right_camera=camera_at(0.3))
    >>> rig.baseline_length
    0.3
    """

    left_camera: SingleCameraParameter[_LeftModelT, _LeftRotationT]
    right_camera: SingleCameraParameter[_RightModelT, _RightRotationT]

    def __post_init__(self) -> None:
        """Check that the cameras share handedness and are apart."""
        if self.left_camera.coordinate_handedness is not (
            self.right_camera.coordinate_handedness
        ):
            raise HandednessMismatchError(
                expected=self.left_camera.coordinate_handedness,
                actual=self.right_camera.coordinate_handedness,
            )
        farthest = max(
            float(np.linalg.norm(camera.extrinsic.camera_center))
            for camera in (self.left_camera, self.right_camera)
        )
        if self.baseline_length <= _COINCIDENCE_TOLERANCE * farthest:
            raise ValueError(
                "Invalid stereo rig: both cameras are at the same position."
            )

    @property
    def coordinate_handedness(self) -> CoordinateHandedness:
        """Return the handedness of the world and camera frames."""
        return self.left_camera.coordinate_handedness

    @property
    def baseline(self) -> FloatArray:
        """Return the vector from the left to the right camera center in the world, shape (3,)."""
        return (
            self.right_camera.extrinsic.camera_center
            - self.left_camera.extrinsic.camera_center
        )

    @property
    def baseline_length(self) -> float:
        """Return the distance between the camera centers."""
        return float(np.linalg.norm(self.baseline))

    @property
    def relative_extrinsic(self) -> SingleExtrinsic[_RightRotationT]:
        """Return the transform from the left camera frame to the right camera frame."""
        return self.right_camera.extrinsic.relative_to(self.left_camera.extrinsic)

    @property
    def essential_matrix(self) -> FloatArray:
        """
        Return E with ``right_ray.T @ E @ left_ray = 0`` for rays of the same point.

        The rays are directions in each camera frame, so E holds for every camera
        model. It is ``[t]x @ R`` of the relative pose, with shape (3, 3).
        """
        relative = self.relative_extrinsic
        return self._cross_matrix(relative.translation) @ relative.rotation_matrix

    def project(self, points: npt.ArrayLike) -> tuple[ProjectedPoints, ProjectedPoints]:
        """
        Project world points into the left and right images.

        Parameters
        ----------
        points : array_like
            World points with shape (M, 3).

        Returns
        -------
        tuple[ProjectedPoints, ProjectedPoints]
            Left and right projections.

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
        return self.left_camera.project(array), self.right_camera.project(array)

    def unproject(
        self, left_pixels: npt.ArrayLike, right_pixels: npt.ArrayLike
    ) -> tuple[Rays, Rays]:
        """
        Return the world rays through corresponding left and right pixels.

        Parameters
        ----------
        left_pixels : array_like
            Left pixel coordinates with shape (M, 2).
        right_pixels : array_like
            Right pixel coordinates with shape (M, 2).

        Returns
        -------
        tuple[Rays, Rays]
            Left and right rays.

        Raises
        ------
        ValueError
            If the pixels do not both have shape (M, 2) or are not finite.
        """
        left, right = self.correspondence_arrays(left_pixels, right_pixels)
        return self.left_camera.unproject(left), self.right_camera.unproject(right)

    def epipolar_errors(
        self, left_pixels: npt.ArrayLike, right_pixels: npt.ArrayLike
    ) -> FloatArray:
        """
        Return the angle between each right ray and the epipolar plane of its left ray.

        The angle is zero for a consistent correspondence and does not depend on
        the camera models, so one threshold in radians screens matches of any
        camera.

        Parameters
        ----------
        left_pixels : array_like
            Left pixel coordinates with shape (M, 2).
        right_pixels : array_like
            Right pixel coordinates with shape (M, 2).

        Returns
        -------
        FloatArray
            Angles in radians with shape (M,). They are NaN where a pixel lies
            outside its camera model's domain or the left ray points at the right
            camera center.

        Raises
        ------
        ValueError
            If the pixels do not both have shape (M, 2) or are not finite.
        """
        left, right = self.correspondence_arrays(left_pixels, right_pixels)
        left_rays = self.left_camera.intrinsic.unproject(left)
        right_rays = self.right_camera.intrinsic.unproject(right)
        relative = self.relative_extrinsic
        normals = np.cross(
            relative.translation,
            left_rays.directions @ relative.rotation_matrix.T,
        )
        normal_lengths = np.linalg.norm(normals, axis=-1)
        is_valid = (
            left_rays.is_valid
            & right_rays.is_valid
            & (normal_lengths > _DEGENERACY_TOLERANCE * self.baseline_length)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            sines = np.abs(np.sum(normals * right_rays.directions, axis=-1)) / (
                normal_lengths
            )
        return np.where(is_valid, np.arcsin(np.clip(sines, 0.0, 1.0)), np.nan)

    def rectify(
        self, intrinsic: SingleIntrinsic[PinholeCameraModel] | None = None
    ) -> StereoRectification:
        """
        Rotate both cameras so that corresponding points share an image row.

        Both rectified cameras keep their centers and take one orientation: x along
        the baseline from left to right, z the mean of the original viewing
        directions made perpendicular to it, and y completing the frame (image
        down). When the right camera lies to the left of the left camera, the
        rectified images are upside down.

        Parameters
        ----------
        intrinsic : SingleIntrinsic[PinholeCameraModel], optional
            Pinhole intrinsics shared by both rectified images. If omitted, they
            keep the left image size and pixel origin, center the principal point,
            and take the mean focal length of both cameras without skew.

        Returns
        -------
        StereoRectification
            The rectified rig and the maps that resample each original image.

        Raises
        ------
        ValueError
            If the baseline is parallel to the mean viewing direction.
        """
        rectified_intrinsic = (
            self._default_rectified_intrinsic() if intrinsic is None else intrinsic
        )
        axis_x = self.baseline / self.baseline_length
        viewing_sum = (
            self.left_camera.extrinsic.camera_to_world_rotation_matrix[:, 2]
            + self.right_camera.extrinsic.camera_to_world_rotation_matrix[:, 2]
        )
        axis_y = np.cross(viewing_sum, axis_x)
        axis_y_length = float(np.linalg.norm(axis_y))
        if axis_y_length <= _DEGENERACY_TOLERANCE * float(np.linalg.norm(viewing_sum)):
            raise ValueError(
                "Invalid stereo rig for rectification: the baseline is parallel to the mean viewing direction."
            )
        axis_y = axis_y / axis_y_length
        rotation_matrix = np.stack([axis_x, axis_y, np.cross(axis_x, axis_y)])
        left = self._rectified_camera(
            self.left_camera, rotation_matrix, rectified_intrinsic
        )
        right = self._rectified_camera(
            self.right_camera, rotation_matrix, rectified_intrinsic
        )
        rectified_rig = RectifiedStereoRig(left_camera=left, right_camera=right)
        return StereoRectification(
            rig=rectified_rig,
            left_map=SamplingMap.between(left, self.left_camera),
            right_map=SamplingMap.between(right, self.right_camera),
        )

    @staticmethod
    def correspondence_arrays(
        left_pixels: npt.ArrayLike, right_pixels: npt.ArrayLike
    ) -> tuple[FloatArray, FloatArray]:
        """
        Validate corresponding pixels and return them as float64 arrays.

        Parameters
        ----------
        left_pixels : array_like
            Left pixel coordinates with shape (M, 2).
        right_pixels : array_like
            Right pixel coordinates with shape (M, 2).

        Raises
        ------
        ValueError
            If the pixels do not both have shape (M, 2) or are not finite.
        """
        left = np.asarray(left_pixels, dtype=np.float64)
        right = np.asarray(right_pixels, dtype=np.float64)
        if left.ndim != 2 or left.shape[-1] != 2 or left.shape != right.shape:
            raise ValueError(
                f"Invalid correspondences: pixels must both have shape (M, 2), got shapes {left.shape} and {right.shape}."
            )
        if not (np.all(np.isfinite(left)) and np.all(np.isfinite(right))):
            raise ValueError("Invalid correspondences: pixels must be finite.")
        return left, right

    def _default_rectified_intrinsic(self) -> SingleIntrinsic[PinholeCameraModel]:
        """Return pinhole intrinsics with the mean focal length and a centered principal point."""
        source = self.left_camera.intrinsic
        left_model = source.camera_model
        right_model = self.right_camera.intrinsic.camera_model
        focal_length = float(
            np.mean([left_model.fx, left_model.fy, right_model.fx, right_model.fy])
        )
        corner = source.pixel_origin.corner_offset
        return SingleIntrinsic(
            camera_model=PinholeCameraModel.create(
                fx=focal_length,
                fy=focal_length,
                cx=source.width / 2.0 + corner,
                cy=source.height / 2.0 + corner,
            ),
            image_size=source.image_size,
            pixel_origin=source.pixel_origin,
        )

    @staticmethod
    def _rectified_camera[M: CameraModel, S: SingleRotation](
        camera: SingleCameraParameter[M, S],
        rotation_matrix: FloatArray,
        intrinsic: SingleIntrinsic[PinholeCameraModel],
    ) -> SingleCameraParameter[PinholeCameraModel, S]:
        """Return the camera at the same center with the given world-to-camera rotation."""
        translation = -rotation_matrix @ camera.extrinsic.camera_center
        extrinsic = SingleExtrinsic.from_matrix(
            np.hstack([rotation_matrix, translation[:, np.newaxis]]),
            type(camera.extrinsic.rotation.rotation),
            camera.coordinate_handedness,
        )
        return SingleCameraParameter(intrinsic=intrinsic, extrinsic=extrinsic)

    @staticmethod
    def _cross_matrix(vector: FloatArray) -> FloatArray:
        """Return the skew-symmetric matrix of the cross product with ``vector``."""
        return np.cross(vector, np.eye(3)).T


type AnyStereoRig = StereoRig[CameraModel, SingleRotation, CameraModel, SingleRotation]
"""A stereo rig of any camera models and rotation representations."""

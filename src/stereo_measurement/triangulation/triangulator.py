from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt
from array_type import FloatArray
from camera_parameter import Rays

from ..stereo_rig import AnyStereoRig
from .triangulated_points import TriangulatedPoints


class Triangulator(ABC):
    """
    Estimation of world points from corresponding pixels of a stereo rig.

    Subclasses estimate the points; this class validates the correspondences and
    evaluates every estimate the same way.
    """

    def triangulate(
        self,
        rig: AnyStereoRig,
        left_pixels: npt.ArrayLike,
        right_pixels: npt.ArrayLike,
    ) -> TriangulatedPoints:
        """
        Triangulate corresponding pixels.

        Parameters
        ----------
        rig : StereoRig
            Cameras that took the images.
        left_pixels : array_like
            Left pixel coordinates with shape (M, 2).
        right_pixels : array_like
            Right pixel coordinates with shape (M, 2).

        Raises
        ------
        ValueError
            If the pixels do not both have shape (M, 2) or are not finite.
        """
        left, right = rig.correspondence_arrays(left_pixels, right_pixels)
        left_rays, right_rays = rig.unproject(left, right)
        is_observable = left_rays.is_valid & right_rays.is_valid
        points = self.estimate(rig, left, right, left_rays, right_rays)
        return self._evaluate(
            rig, left, right, np.where(is_observable[:, np.newaxis], points, np.nan)
        )

    @abstractmethod
    def estimate(
        self,
        rig: AnyStereoRig,
        left_pixels: FloatArray,
        right_pixels: FloatArray,
        left_rays: Rays,
        right_rays: Rays,
    ) -> FloatArray:
        """
        Estimate world points from validated correspondences.

        Parameters
        ----------
        rig : StereoRig
            Cameras that took the images.
        left_pixels : FloatArray
            Left pixel coordinates with shape (M, 2).
        right_pixels : FloatArray
            Right pixel coordinates with shape (M, 2).
        left_rays : Rays
            World rays through the left pixels.
        right_rays : Rays
            World rays through the right pixels.

        Returns
        -------
        FloatArray
            World points with shape (M, 3). Points are NaN where no point is found,
            and unspecified where a ray is invalid.
        """

    @staticmethod
    def _evaluate(
        rig: AnyStereoRig,
        left_pixels: FloatArray,
        right_pixels: FloatArray,
        points: FloatArray,
    ) -> TriangulatedPoints:
        """Measure cheirality, reprojection errors, and parallax of estimated points."""
        is_finite = np.all(np.isfinite(points), axis=-1)
        safe_points = np.where(is_finite[:, np.newaxis], points, 0.0)
        left_projection, right_projection = rig.project(safe_points)
        is_valid = (
            is_finite
            & left_projection.is_valid
            & right_projection.is_valid
            & (rig.left_camera.depths(safe_points) > 0.0)
            & (rig.right_camera.depths(safe_points) > 0.0)
        )
        left_offsets = safe_points - rig.left_camera.extrinsic.camera_center
        right_offsets = safe_points - rig.right_camera.extrinsic.camera_center
        with np.errstate(divide="ignore", invalid="ignore"):
            cosines = np.sum(left_offsets * right_offsets, axis=-1) / (
                np.linalg.norm(left_offsets, axis=-1)
                * np.linalg.norm(right_offsets, axis=-1)
            )
        return TriangulatedPoints(
            points=np.where(is_valid[:, np.newaxis], points, np.nan),
            is_valid=is_valid,
            left_reprojection_errors=np.where(
                is_valid,
                np.linalg.norm(left_projection.pixels - left_pixels, axis=-1),
                np.nan,
            ),
            right_reprojection_errors=np.where(
                is_valid,
                np.linalg.norm(right_projection.pixels - right_pixels, axis=-1),
                np.nan,
            ),
            parallax_angles=np.where(
                is_valid, np.arccos(np.clip(cosines, -1.0, 1.0)), np.nan
            ),
        )

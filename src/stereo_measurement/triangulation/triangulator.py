from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt
from array_type import FloatArray
from camera_parameter import Rays

from ..stereo_rig import AnyStereoRig
from .pixel_residuals import PixelResiduals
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
            rig,
            left,
            right,
            left_rays,
            right_rays,
            np.where(is_observable[:, np.newaxis], points, np.nan),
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
        left_rays: Rays,
        right_rays: Rays,
        points: FloatArray,
    ) -> TriangulatedPoints:
        """Measure cheirality, reprojection errors, and parallax of estimated points."""
        is_finite = np.all(np.isfinite(points), axis=-1)
        safe_points = np.where(is_finite[:, np.newaxis], points, 0.0)
        left_projection, right_projection = rig.project(safe_points)
        left_offsets = safe_points - rig.left_camera.extrinsic.camera_center
        right_offsets = safe_points - rig.right_camera.extrinsic.camera_center
        # Along the rays rather than by depth, which is negative for points that a
        # fisheye or panoramic camera sees beyond 90 degrees from its axis.
        is_valid = (
            is_finite
            & left_projection.is_valid
            & right_projection.is_valid
            & (np.sum(left_offsets * left_rays.directions, axis=-1) > 0.0)
            & (np.sum(right_offsets * right_rays.directions, axis=-1) > 0.0)
        )
        parallax_angles = np.arctan2(
            np.linalg.norm(np.cross(left_offsets, right_offsets), axis=-1),
            np.sum(left_offsets * right_offsets, axis=-1),
        )
        return TriangulatedPoints(
            points=np.where(is_valid[:, np.newaxis], points, np.nan),
            is_valid=is_valid,
            left_reprojection_errors=np.where(
                is_valid,
                np.linalg.norm(
                    PixelResiduals.between(
                        rig.left_camera, left_projection.pixels, left_pixels
                    ),
                    axis=-1,
                ),
                np.nan,
            ),
            right_reprojection_errors=np.where(
                is_valid,
                np.linalg.norm(
                    PixelResiduals.between(
                        rig.right_camera, right_projection.pixels, right_pixels
                    ),
                    axis=-1,
                ),
                np.nan,
            ),
            parallax_angles=np.where(is_valid, parallax_angles, np.nan),
        )

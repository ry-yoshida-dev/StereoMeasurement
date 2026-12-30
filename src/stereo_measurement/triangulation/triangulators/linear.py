from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import FloatArray
from camera_parameter import Rays

from ...stereo_rig import AnyStereoRig
from ..triangulator import Triangulator

# Sine of the angle between parallel rays that rounding alone produces.
_PARALLEL_TOLERANCE = 16.0 * float(np.finfo(np.float64).eps)
_PLACEHOLDER_DIRECTION = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class LinearTriangulator(Triangulator):
    """
    The homogeneous linear (DLT) solution of ``ray x (X - camera center) = 0``.

    The constraints use ray directions instead of projection matrices, so they
    hold for every camera model. Points are solved in a frame centered between the
    cameras and scaled by the baseline, which keeps the system well conditioned.
    Rays that are parallel up to rounding, toward a point at infinity or on the
    baseline, yield no point.
    """

    @override
    def estimate(
        self,
        rig: AnyStereoRig,
        left_pixels: FloatArray,
        right_pixels: FloatArray,
        left_rays: Rays,
        right_rays: Rays,
    ) -> FloatArray:
        """Return the least-squares solutions of the stacked cross-product constraints."""
        center = 0.5 * (
            rig.left_camera.extrinsic.camera_center
            + rig.right_camera.extrinsic.camera_center
        )
        scale = rig.baseline_length
        sines = np.linalg.norm(
            np.cross(left_rays.directions, right_rays.directions), axis=-1
        )
        is_valid = (
            left_rays.is_valid & right_rays.is_valid & (sines > _PARALLEL_TOLERANCE)
        )
        blocks = [
            self._constraints(
                np.where(
                    is_valid[:, np.newaxis], rays.directions, _PLACEHOLDER_DIRECTION
                ),
                (rays.origins - center) / scale,
            )
            for rays in (left_rays, right_rays)
        ]
        _, _, right_singular_vectors = np.linalg.svd(np.concatenate(blocks, axis=-2))
        homogeneous = right_singular_vectors[:, -1, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            points = center + scale * homogeneous[:, :3] / homogeneous[:, 3:]
        return np.where(is_valid[:, np.newaxis], points, np.nan)

    @staticmethod
    def _constraints(directions: FloatArray, origins: FloatArray) -> FloatArray:
        """Return the (M, 3, 4) rows ``[[d]x, -[d]x @ o]`` of each ray."""
        x, y, z = directions[:, 0], directions[:, 1], directions[:, 2]
        zeros = np.zeros_like(x)
        cross = np.stack(
            [
                np.stack([zeros, -z, y], axis=-1),
                np.stack([z, zeros, -x], axis=-1),
                np.stack([-y, x, zeros], axis=-1),
            ],
            axis=-2,
        )
        offsets = -(cross @ origins[:, :, np.newaxis])
        return np.concatenate([cross, offsets], axis=-1)

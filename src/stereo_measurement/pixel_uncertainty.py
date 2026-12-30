from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from array_type import FloatArray

from .projection_jacobian_calculator import ProjectionJacobianCalculator
from .stereo_rig import AnyStereoRig

_CONDITION_LIMIT = 1e12
_DEFAULT_JACOBIAN_CALCULATOR = ProjectionJacobianCalculator()


@dataclass(frozen=True, eq=False)
class PixelUncertainty:
    """
    Covariances of the observed pixel coordinates in the left and right images.

    The errors of the two images and of different points are independent. The
    covariances weight reprojection errors and propagate into point covariances.

    Parameters
    ----------
    left_covariances : FloatArray
        Covariances of left pixel coordinates in squared pixels, with shape (2, 2)
        for all points or (M, 2, 2) per point.
    right_covariances : FloatArray
        Covariances of right pixel coordinates, shaped like ``left_covariances``.

    Raises
    ------
    ValueError
        If a covariance is not a finite, symmetric, positive definite 2x2 matrix.

    Examples
    --------
    >>> uncertainty = PixelUncertainty.isotropic(0.5)
    >>> uncertainty.left_covariances
    array([[0.25, 0.  ],
           [0.  , 0.25]])
    """

    left_covariances: FloatArray
    right_covariances: FloatArray

    def __post_init__(self) -> None:
        """Validate the covariances and store read-only float64 copies of them."""
        for name in ("left_covariances", "right_covariances"):
            covariances = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if covariances.ndim not in (2, 3) or covariances.shape[-2:] != (2, 2):
                raise ValueError(
                    f"Invalid {name}: must have shape (2, 2) or (M, 2, 2), got shape {covariances.shape}."
                )
            if not np.all(np.isfinite(covariances)):
                raise ValueError(f"Invalid {name}: must be finite.")
            if not np.allclose(covariances, np.swapaxes(covariances, -1, -2)):
                raise ValueError(f"Invalid {name}: must be symmetric.")
            if np.any(np.linalg.eigvalsh(covariances) <= 0.0):
                raise ValueError(f"Invalid {name}: must be positive definite.")
            covariances.setflags(write=False)
            object.__setattr__(self, name, covariances)

    @classmethod
    def isotropic(
        cls,
        left_standard_deviation: float,
        right_standard_deviation: float | None = None,
    ) -> PixelUncertainty:
        """
        Create independent errors of equal deviation along both pixel axes.

        Parameters
        ----------
        left_standard_deviation : float
            Standard deviation of left pixel coordinates in pixels.
        right_standard_deviation : float, optional
            Standard deviation of right pixel coordinates; the left one if omitted.

        Raises
        ------
        ValueError
            If a standard deviation is not positive and finite.
        """
        right = (
            left_standard_deviation
            if right_standard_deviation is None
            else right_standard_deviation
        )
        if left_standard_deviation < 0.0 or right < 0.0:
            raise ValueError(
                f"Invalid standard deviations: must be positive, got {left_standard_deviation} and {right}."
            )
        return cls(
            left_covariances=np.eye(2) * left_standard_deviation**2,
            right_covariances=np.eye(2) * right**2,
        )

    def information_matrices(self, count: int) -> FloatArray:
        """
        Return the inverse covariances of the stacked (left x, left y, right x, right y).

        Parameters
        ----------
        count : int
            Number of points M.

        Returns
        -------
        FloatArray
            Block-diagonal matrices with shape (M, 4, 4).

        Raises
        ------
        ValueError
            If per-point covariances do not describe ``count`` points.
        """
        information = np.zeros((count, 4, 4), dtype=np.float64)
        information[:, :2, :2] = self._broadcast(self.left_covariances, count, "left")
        information[:, 2:, 2:] = self._broadcast(self.right_covariances, count, "right")
        return self._invert_blocks(information)

    def point_covariances(
        self,
        rig: AnyStereoRig,
        points: npt.ArrayLike,
        jacobian_calculator: ProjectionJacobianCalculator = _DEFAULT_JACOBIAN_CALCULATOR,
    ) -> FloatArray:
        """
        Propagate the pixel covariances into covariances of triangulated world points.

        The covariance is ``(J.T @ W @ J)^-1`` with J the Jacobian of both projections
        at the point and W the information matrix: the first-order covariance of a
        point triangulated by minimizing the weighted reprojection error.

        Parameters
        ----------
        rig : StereoRig
            Cameras that observed the points.
        points : array_like
            World points with shape (M, 3).
        jacobian_calculator : ProjectionJacobianCalculator, default ProjectionJacobianCalculator()
            Differentiation of the projections.

        Returns
        -------
        FloatArray
            Covariances with shape (M, 3, 3) in squared world units. They are NaN
            for points that do not project validly into both cameras or whose rays
            are too close to parallel to fix a position.

        Raises
        ------
        ValueError
            If ``points`` does not have shape (M, 3).
        """
        array = np.asarray(points, dtype=np.float64)
        left_projection, right_projection = rig.project(array)
        jacobians = np.concatenate(
            [
                jacobian_calculator.jacobians(rig.left_camera, array),
                jacobian_calculator.jacobians(rig.right_camera, array),
            ],
            axis=-2,
        )
        weighted = np.swapaxes(jacobians, -1, -2) @ self.information_matrices(
            len(array)
        )
        normal = weighted @ jacobians
        is_valid = (
            left_projection.is_valid
            & right_projection.is_valid
            & np.all(np.isfinite(normal), axis=(-2, -1))
        )
        is_valid[is_valid] = np.linalg.cond(normal[is_valid]) < _CONDITION_LIMIT
        covariances = np.full_like(normal, np.nan)
        covariances[is_valid] = np.linalg.inv(normal[is_valid])
        return covariances

    @staticmethod
    def _broadcast(covariances: FloatArray, count: int, side: str) -> FloatArray:
        """Broadcast covariances to (count, 2, 2)."""
        if covariances.ndim == 3 and covariances.shape[0] != count:
            raise ValueError(
                f"Invalid {side} covariances: describe {covariances.shape[0]} points, expected {count}."
            )
        return np.broadcast_to(covariances, (count, 2, 2))

    @staticmethod
    def _invert_blocks(covariances: FloatArray) -> FloatArray:
        """Invert both 2x2 diagonal blocks of (M, 4, 4) block-diagonal matrices."""
        information = np.zeros_like(covariances)
        information[:, :2, :2] = np.linalg.inv(covariances[:, :2, :2])
        information[:, 2:, 2:] = np.linalg.inv(covariances[:, 2:, 2:])
        return information

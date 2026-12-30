from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast, override

import numpy as np
from array_type import FloatArray
from camera_parameter import Rays

from ...pixel_uncertainty import PixelUncertainty
from ...projection_jacobian_calculator import ProjectionJacobianCalculator
from ...stereo_rig import AnyStereoRig
from ..pixel_residuals import PixelResiduals
from ..triangulator import Triangulator
from .linear import LinearTriangulator


@dataclass(frozen=True)
class ReprojectionTriangulator(Triangulator):
    """
    The point that minimizes the weighted reprojection error in both images.

    It is the maximum-likelihood estimate under Gaussian pixel errors, refined from
    an initial triangulation by Levenberg-Marquardt with the projections of the
    actual camera models, distortion included.

    Parameters
    ----------
    initial : Triangulator, default LinearTriangulator()
        Triangulation of the starting points.
    pixel_uncertainty : PixelUncertainty, default isotropic 1 pixel
        Covariances that weight the reprojection errors. Only their relative
        sizes matter here.
    jacobian : ProjectionJacobianCalculator, default ProjectionJacobianCalculator()
        Differentiation of the projections.
    max_iterations : int, default 20
        Most Levenberg-Marquardt iterations.
    tolerance : float, default 1e-10
        A point converges when its step is at most this, relative to its distance
        from the world origin, or absolute within unit distance of it.
    initial_damping : float, default 1e-3
        Starting Levenberg-Marquardt damping, relative to the normal matrix's
        diagonal.

    Raises
    ------
    ValueError
        If ``max_iterations`` is not positive, or ``tolerance`` or
        ``initial_damping`` is negative or not finite.
    """

    initial: Triangulator = field(default_factory=LinearTriangulator)
    pixel_uncertainty: PixelUncertainty = field(
        default_factory=lambda: PixelUncertainty.isotropic(1.0)
    )
    jacobian: ProjectionJacobianCalculator = field(
        default_factory=ProjectionJacobianCalculator
    )
    max_iterations: int = 20
    tolerance: float = 1e-10
    initial_damping: float = 1e-3

    def __post_init__(self) -> None:
        """Validate the iteration settings."""
        if self.max_iterations < 1:
            raise ValueError(
                f"Invalid max iterations: must be positive, got {self.max_iterations}."
            )
        for name, value in (
            ("tolerance", self.tolerance),
            ("initial damping", self.initial_damping),
        ):
            if not (np.isfinite(value) and value >= 0.0):
                raise ValueError(
                    f"Invalid {name}: must be non-negative and finite, got {value}."
                )

    @override
    def estimate(
        self,
        rig: AnyStereoRig,
        left_pixels: FloatArray,
        right_pixels: FloatArray,
        left_rays: Rays,
        right_rays: Rays,
    ) -> FloatArray:
        """Return the points refined from the initial triangulation."""
        points = self.initial.estimate(
            rig, left_pixels, right_pixels, left_rays, right_rays
        )
        observed = np.concatenate([left_pixels, right_pixels], axis=-1)
        information = self.pixel_uncertainty.information_matrices(len(points))
        is_active = np.all(np.isfinite(points), axis=-1)
        points = np.where(is_active[:, np.newaxis], points, np.nan)
        residuals = self._residuals(rig, points, observed)
        costs = self._costs(residuals, information)
        is_active &= np.isfinite(costs)
        damping = np.full(len(points), self.initial_damping)
        for _ in range(self.max_iterations):
            if not np.any(is_active):
                break
            active = np.flatnonzero(is_active)
            steps = self._steps(
                rig,
                points[active],
                residuals[active],
                information[active],
                damping[active],
            )
            candidates = points[active] + steps
            candidate_residuals = self._residuals(rig, candidates, observed[active])
            candidate_costs = self._costs(candidate_residuals, information[active])
            is_improved = candidate_costs < costs[active]
            improved = active[is_improved]
            points[improved] = candidates[is_improved]
            residuals[improved] = candidate_residuals[is_improved]
            costs[improved] = candidate_costs[is_improved]
            damping[active] = np.where(
                is_improved, damping[active] * 0.1, damping[active] * 10.0
            )
            scales = np.maximum(np.linalg.norm(points[active], axis=-1), 1.0)
            is_converged = np.linalg.norm(steps, axis=-1) <= self.tolerance * scales
            is_active[active[is_converged]] = False
        return points

    def _steps(
        self,
        rig: AnyStereoRig,
        points: FloatArray,
        residuals: FloatArray,
        information: FloatArray,
        damping: FloatArray,
    ) -> FloatArray:
        """Return the damped Gauss-Newton steps of each point."""
        jacobians = np.concatenate(
            [
                self.jacobian.jacobians(rig.left_camera, points),
                self.jacobian.jacobians(rig.right_camera, points),
            ],
            axis=-2,
        )
        weighted = np.swapaxes(jacobians, -1, -2) @ information
        normal = weighted @ jacobians
        gradients = weighted @ residuals[:, :, np.newaxis]
        diagonal = np.diagonal(normal, axis1=-2, axis2=-1)
        damped = normal + damping[:, np.newaxis, np.newaxis] * (
            np.eye(3) * diagonal[:, np.newaxis, :]
        )
        is_solvable = np.all(np.isfinite(damped), axis=(-2, -1)) & (
            np.abs(
                cast(
                    FloatArray,
                    np.linalg.det(np.where(np.isfinite(damped), damped, 0.0)),
                )
            )
            > 0.0
        )
        steps = np.zeros_like(points)
        steps[is_solvable] = -np.linalg.solve(
            damped[is_solvable], gradients[is_solvable]
        )[..., 0]
        return steps

    @staticmethod
    def _residuals(
        rig: AnyStereoRig, points: FloatArray, observed: FloatArray
    ) -> FloatArray:
        """Return projected minus observed (left x, left y, right x, right y)."""
        left_projection, right_projection = rig.project(points)
        residuals = np.concatenate(
            [
                PixelResiduals.between(
                    rig.left_camera, left_projection.pixels, observed[:, :2]
                ),
                PixelResiduals.between(
                    rig.right_camera, right_projection.pixels, observed[:, 2:]
                ),
            ],
            axis=-1,
        )
        is_valid = left_projection.is_valid & right_projection.is_valid
        return np.where(is_valid[:, np.newaxis], residuals, np.nan)

    @staticmethod
    def _costs(residuals: FloatArray, information: FloatArray) -> FloatArray:
        """Return the squared Mahalanobis norms of the residuals."""
        return cast(
            FloatArray, np.einsum("mi,mij,mj->m", residuals, information, residuals)
        )

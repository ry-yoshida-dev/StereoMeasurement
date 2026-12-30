from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt
from array_type import FloatArray, IntegerArray

from ..pixel_uncertainty import PixelUncertainty
from ..projection_jacobian_calculator import ProjectionJacobianCalculator
from ..stereo_rig import AnyStereoRig
from ..triangulation import TriangulatedPoints
from .measured_values import MeasuredValues

_DEFAULT_JACOBIAN_CALCULATOR = ProjectionJacobianCalculator()


@dataclass(frozen=True, eq=False)
class MeasuredPoints:
    """
    World points with covariances, and measurements between them with propagated errors.

    Errors of different points are independent, as for points triangulated from
    independent pixel observations. Measurements involving an invalid point,
    whose position and covariance are NaN, are NaN.

    Parameters
    ----------
    positions : FloatArray
        World points with shape (M, 3).
    covariances : FloatArray
        Covariance of each point with shape (M, 3, 3), in squared world units.

    Raises
    ------
    ValueError
        If the shapes do not match.

    Examples
    --------
    >>> import numpy as np
    >>> points = MeasuredPoints(
    ...     positions=np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]]),
    ...     covariances=np.broadcast_to(np.eye(3) * 0.01, (2, 3, 3)),
    ... )
    >>> distances = points.distances([0], [1])
    >>> float(distances.values[0])
    5.0
    """

    positions: FloatArray
    covariances: FloatArray

    def __post_init__(self) -> None:
        """Validate the shapes and store read-only float64 copies."""
        positions = np.array(self.positions, dtype=np.float64, copy=True)
        covariances = np.array(self.covariances, dtype=np.float64, copy=True)
        if positions.ndim != 2 or positions.shape[-1] != 3:
            raise ValueError(
                f"Invalid positions: must have shape (M, 3), got shape {positions.shape}."
            )
        if covariances.shape != (positions.shape[0], 3, 3):
            raise ValueError(
                f"Invalid covariances: must have shape {(positions.shape[0], 3, 3)}, got shape {covariances.shape}."
            )
        positions.setflags(write=False)
        covariances.setflags(write=False)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "covariances", covariances)

    @classmethod
    def from_triangulation(
        cls,
        rig: AnyStereoRig,
        triangulated: TriangulatedPoints,
        pixel_uncertainty: PixelUncertainty,
        jacobian_calculator: ProjectionJacobianCalculator = _DEFAULT_JACOBIAN_CALCULATOR,
    ) -> MeasuredPoints:
        """
        Attach covariances propagated from pixel errors to triangulated points.

        Parameters
        ----------
        rig : StereoRig
            Cameras that observed the points.
        triangulated : TriangulatedPoints
            Points triangulated with ``rig``.
        pixel_uncertainty : PixelUncertainty
            Covariances of the observed pixels.
        jacobian_calculator : ProjectionJacobianCalculator, default ProjectionJacobianCalculator()
            Differentiation of the projections.
        """
        positions = triangulated.points
        safe_positions = np.where(triangulated.is_valid[:, np.newaxis], positions, 0.0)
        covariances = pixel_uncertainty.point_covariances(
            rig, safe_positions, jacobian_calculator
        )
        covariances[~triangulated.is_valid] = np.nan
        return cls(positions=positions, covariances=covariances)

    @property
    def standard_deviations(self) -> FloatArray:
        """Return the standard deviation of each coordinate with shape (M, 3)."""
        return np.sqrt(np.diagonal(self.covariances, axis1=-2, axis2=-1))

    def distances(
        self, first_indices: npt.ArrayLike, second_indices: npt.ArrayLike
    ) -> MeasuredValues:
        """
        Return the distances between pairs of points.

        Parameters
        ----------
        first_indices : array_like
            Indices of the first point of each pair, with shape (K,).
        second_indices : array_like
            Indices of the second point of each pair, with shape (K,).

        Returns
        -------
        MeasuredValues
            Distances with shape (K,). Pairs of coincident points have an undefined
            direction and a NaN deviation.

        Raises
        ------
        ValueError
            If the indices do not both have shape (K,) or are out of range.
        """
        first = self._indices(first_indices, "first indices")
        second = self._indices(second_indices, "second indices")
        if first.shape != second.shape:
            raise ValueError(
                f"Invalid indices: must have equal shapes, got {first.shape} and {second.shape}."
            )
        offsets = self.positions[second] - self.positions[first]
        lengths = np.linalg.norm(offsets, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            directions = offsets / lengths[:, np.newaxis]
        covariances = self.covariances[first] + self.covariances[second]
        variances = cast(
            FloatArray, np.einsum("ki,kij,kj->k", directions, covariances, directions)
        )
        return MeasuredValues(values=lengths, standard_deviations=np.sqrt(variances))

    def polygon_area(self, indices: npt.ArrayLike) -> MeasuredValues:
        """
        Return the area of the polygon through points in order.

        For a non-planar polygon it is the magnitude of the vector area, the area
        of its projection onto the best-fitting plane.

        Parameters
        ----------
        indices : array_like
            Indices of the vertices in order around the polygon, with shape (K,)
            and K >= 3. The first vertex may be repeated to close the ring.

        Returns
        -------
        MeasuredValues
            Area and its deviation as arrays of shape (), in squared world units.

        Raises
        ------
        ValueError
            If fewer than three indices are given or one is out of range.
        """
        vertices_indices = self._indices(indices, "indices")
        if vertices_indices.shape[0] < 3:
            raise ValueError(
                f"Invalid polygon: needs at least 3 vertices, got {vertices_indices.shape[0]}."
            )
        # About one vertex, as the products of large world coordinates lose precision.
        vertices = (
            self.positions[vertices_indices] - self.positions[vertices_indices[0]]
        )
        following = np.roll(vertices, -1, axis=0)
        preceding = np.roll(vertices, 1, axis=0)
        vector_area = 0.5 * np.sum(np.cross(vertices, following), axis=0)
        area = np.linalg.norm(vector_area)
        with np.errstate(divide="ignore", invalid="ignore"):
            normal = vector_area / area
        # A point that is several vertices, such as one that closes the ring, has one error.
        distinct, vertex_points = np.unique(
            vertices_indices % len(self.positions), return_inverse=True
        )
        gradients = np.zeros((len(distinct), 3), dtype=np.float64)
        np.add.at(
            gradients, vertex_points, 0.5 * np.cross(following - preceding, normal)
        )
        variance = cast(
            FloatArray,
            np.einsum("ki,kij,kj->", gradients, self.covariances[distinct], gradients),
        )
        return MeasuredValues(
            values=np.asarray(area), standard_deviations=np.sqrt(np.asarray(variance))
        )

    def _indices(self, indices: npt.ArrayLike, name: str) -> IntegerArray:
        """Validate point indices of shape (K,)."""
        array = np.asarray(indices)
        if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
            raise ValueError(
                f"Invalid {name}: must be integers of shape (K,), got {array.dtype} of shape {array.shape}."
            )
        count = len(self.positions)
        if np.any((array < -count) | (array >= count)):
            raise ValueError(
                f"Invalid {name}: must lie in [-{count}, {count}), got {array.tolist()}."
            )
        return array.astype(np.int64)

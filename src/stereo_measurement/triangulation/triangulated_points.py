from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, FloatArray


@dataclass(frozen=True)
class TriangulatedPoints:
    """
    World points triangulated from correspondences, with their quality.

    Parameters
    ----------
    points : FloatArray
        World points with shape (M, 3). Invalid points are NaN.
    is_valid : BoolArray
        Whether each point was found, lies ahead of both cameras along the rays of
        its pixels, and projects within both camera models' domains, with shape (M,).
    left_reprojection_errors : FloatArray
        Distance in pixels between each left pixel and the projection of its point,
        with shape (M,), NaN where invalid.
    right_reprojection_errors : FloatArray
        The same for the right pixels.
    parallax_angles : FloatArray
        Angle in radians between the rays from both camera centers to each point,
        with shape (M,), NaN where invalid. Small angles mean poorly fixed depth.
    """

    points: FloatArray
    is_valid: BoolArray
    left_reprojection_errors: FloatArray
    right_reprojection_errors: FloatArray
    parallax_angles: FloatArray

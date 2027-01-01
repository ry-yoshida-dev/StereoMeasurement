from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from array_type import FloatArray
from camera_parameter import DerivativeMethod

from stereo_measurement import (
    AnyStereoRig,
    MeasuredPoints,
    PixelUncertainty,
    ProjectionJacobianCalculator,
    ReprojectionTriangulator,
)


def test_jacobian_matches_linear_projection(
    rig: AnyStereoRig, world_points: FloatArray
) -> None:
    jacobians = ProjectionJacobianCalculator().jacobians(rig.left_camera, world_points)
    step = np.array([1e-7, -2e-7, 1.5e-7])
    shifted = rig.left_camera.project(world_points + step).pixels
    original = rig.left_camera.project(world_points).pixels
    np.testing.assert_allclose(shifted - original, jacobians @ step, atol=1e-8)


def test_covariances_match_monte_carlo(rig: AnyStereoRig) -> None:
    point = np.array([[0.2, 0.5, 0.1]])
    uncertainty = PixelUncertainty.isotropic(0.5, 0.8)
    covariance = uncertainty.point_covariances(rig, point).reshape(3, 3)
    left, right = rig.project(point)
    generator = np.random.default_rng(2)
    samples = 4000
    left_pixels = left.pixels + generator.normal(0.0, 0.5, (samples, 2))
    right_pixels = right.pixels + generator.normal(0.0, 0.8, (samples, 2))
    points = (
        ReprojectionTriangulator(pixel_uncertainty=uncertainty)
        .triangulate(rig, left_pixels, right_pixels)
        .points
    )
    empirical = np.cov(points.T)
    np.testing.assert_allclose(
        np.sqrt(np.diag(empirical)), np.sqrt(np.diag(covariance)), rtol=0.08
    )


def test_from_triangulation(rig: AnyStereoRig, world_points: FloatArray) -> None:
    left, right = rig.project(world_points)
    right_pixels = right.pixels.copy()
    right_pixels[0] = [1e6, 1e6]
    triangulated = ReprojectionTriangulator().triangulate(
        rig, left.pixels, right_pixels
    )
    measured = MeasuredPoints.from_triangulation(
        rig, triangulated, PixelUncertainty.isotropic(0.5)
    )
    assert np.all(np.isnan(measured.covariances[~triangulated.is_valid]))
    deviations = measured.standard_deviations[triangulated.is_valid]
    assert np.all(np.isfinite(deviations)) and np.all(deviations > 0.0)
    depth_axis = rig.left_camera.extrinsic.camera_to_world_rotation_matrix[:, 2]
    depth_variances = cast(
        FloatArray,
        np.einsum(
            "i,mij,j->m",
            depth_axis,
            measured.covariances[triangulated.is_valid],
            depth_axis,
        ),
    )
    assert np.all(np.sqrt(depth_variances) > deviations[:, 0])


def test_distances() -> None:
    covariances = np.stack([np.eye(3) * 0.01, np.diag([0.04, 0.0, 0.0]), np.eye(3)])
    points = MeasuredPoints(
        positions=np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]]),
        covariances=covariances,
    )
    result = points.distances([0, 1], [1, 2])
    np.testing.assert_allclose(result.values, [3.0, 5.0])
    direction = np.array([-3.0, 4.0, 0.0]) / 5.0
    pair_covariance = covariances[1:].sum(axis=0)
    expected = np.sqrt(direction @ pair_covariance @ direction)
    np.testing.assert_allclose(result.standard_deviations, [np.sqrt(0.05), expected])


def test_polygon_area_and_deviation() -> None:
    generator = np.random.default_rng(3)
    positions = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.1], [2.0, 1.0, 0.0], [0.0, 1.0, -0.1]]
    )
    factors = generator.normal(size=(4, 3, 3)) * 0.01
    covariances = factors @ np.swapaxes(factors, -1, -2)
    result = MeasuredPoints(positions=positions, covariances=covariances).polygon_area(
        [0, 1, 2, 3]
    )

    def area(vertices: FloatArray) -> float:
        return float(
            np.linalg.norm(
                0.5 * np.sum(np.cross(vertices, np.roll(vertices, -1, axis=0)), axis=0)
            )
        )

    assert float(result.values) == pytest.approx(area(positions))
    step = 1e-7
    gradients = np.zeros((4, 3))
    for vertex in range(4):
        for axis in range(3):
            offset = np.zeros((4, 3))
            offset[vertex, axis] = step
            gradients[vertex, axis] = (
                area(positions + offset) - area(positions - offset)
            ) / (2.0 * step)
    expected = np.sqrt(
        cast(FloatArray, np.einsum("ki,kij,kj->", gradients, covariances, gradients))
    )
    assert float(result.standard_deviations) == pytest.approx(expected, rel=1e-5)


def test_closed_polygon_has_the_deviation_of_the_open_one() -> None:
    points = MeasuredPoints(
        positions=np.array(
            [[0.0, 0.0, 0.0], [2.1, 0.1, 0.0], [2.7, 1.1, 0.1], [0.3, 1.9, 0.0]]
        ),
        covariances=np.broadcast_to(np.diag([1.0, 4.0, 9.0]) * 1e-6, (4, 3, 3)),
    )
    is_open = points.polygon_area([0, 1, 2, 3])
    for closing in (0, -4):
        is_closed = points.polygon_area([0, 1, 2, 3, closing])
        np.testing.assert_allclose(is_closed.values, is_open.values)
        np.testing.assert_allclose(
            is_closed.standard_deviations, is_open.standard_deviations
        )


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.uint64])
def test_polygon_area_takes_indices_of_any_integer_type(
    dtype: type[np.integer],
) -> None:
    # More points than 8-bit integers can number.
    positions = np.random.default_rng(0).normal(size=(300, 3))
    points = MeasuredPoints(
        positions=positions, covariances=np.broadcast_to(np.eye(3) * 1e-4, (300, 3, 3))
    )
    indices = [0, 1, 2, 120]
    expected = points.polygon_area(indices)
    result = points.polygon_area(np.array(indices, dtype=dtype))
    np.testing.assert_allclose(result.values, expected.values)
    np.testing.assert_allclose(result.standard_deviations, expected.standard_deviations)


def test_polygon_area_far_from_the_origin() -> None:
    positions = np.array([[0.0, 0.0, 0.0], [1.53, 0.27, 0.51], [0.48, 1.26, 0.13]])
    covariances = np.broadcast_to(np.eye(3) * 1e-6, (3, 3, 3))
    near = MeasuredPoints(positions=positions, covariances=covariances)
    far = MeasuredPoints(
        positions=positions + [-3957313.3, 3310237.7, 3737489.9],
        covariances=covariances,
    )
    assert float(far.polygon_area([0, 1, 2]).values) == pytest.approx(
        float(near.polygon_area([0, 1, 2]).values), abs=1e-7
    )


def test_rejects_invalid_input() -> None:
    points = MeasuredPoints(positions=np.zeros((2, 3)), covariances=np.zeros((2, 3, 3)))
    with pytest.raises(ValueError, match="covariances"):
        _ = MeasuredPoints(positions=np.zeros((2, 3)), covariances=np.zeros((3, 3, 3)))
    with pytest.raises(ValueError, match="at least 3"):
        _ = points.polygon_area([0, 1])
    with pytest.raises(ValueError, match="must lie in"):
        _ = points.distances([0], [2])
    with pytest.raises(ValueError, match="integers"):
        _ = points.distances([0.0], [1.0])
    with pytest.raises(ValueError, match="positive definite"):
        _ = PixelUncertainty.isotropic(0.0)
    with pytest.raises(ValueError, match="standard deviations"):
        _ = PixelUncertainty.isotropic(-0.5)
    with pytest.raises(ValueError, match="standard deviations"):
        _ = PixelUncertainty.isotropic(0.5, -0.5)


def test_central_differences_agree_with_analytic_jacobians(
    rig: AnyStereoRig, world_points: FloatArray
) -> None:
    numeric = ProjectionJacobianCalculator(DerivativeMethod.CENTRAL_DIFFERENCE)
    uncertainty = PixelUncertainty.isotropic(0.5, 0.8)
    for camera in (rig.left_camera, rig.right_camera):
        np.testing.assert_allclose(
            numeric.jacobians(camera, world_points),
            ProjectionJacobianCalculator().jacobians(camera, world_points),
            atol=1e-4,
        )
    np.testing.assert_allclose(
        uncertainty.point_covariances(rig, world_points, numeric),
        uncertainty.point_covariances(rig, world_points),
        rtol=1e-4,
        atol=1e-10,
    )


def test_points_keep_their_own_read_only_copies() -> None:
    positions = np.zeros((2, 3))
    points = MeasuredPoints(positions=positions, covariances=np.zeros((2, 3, 3)))
    positions[0] = 1.0
    np.testing.assert_array_equal(points.positions, np.zeros((2, 3)))
    assert not points.positions.flags.writeable
    assert not points.covariances.flags.writeable


@pytest.mark.parametrize("step", [0.0, -1e-6, float("nan"), float("inf")])
def test_jacobian_calculator_rejects_invalid_steps(step: float) -> None:
    with pytest.raises(ValueError, match="relative step"):
        _ = ProjectionJacobianCalculator(relative_step=step)


@pytest.mark.parametrize("shape", [(3,), (4, 2), (1, 4, 3)])
def test_point_arrays_need_three_columns(
    rig: AnyStereoRig, shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="points"):
        _ = ProjectionJacobianCalculator().jacobians(rig.left_camera, np.zeros(shape))
    with pytest.raises(ValueError, match="points"):
        _ = rig.project(np.zeros(shape))
    with pytest.raises(ValueError, match="positions"):
        _ = MeasuredPoints(positions=np.zeros(shape), covariances=np.zeros((1, 3, 3)))


@pytest.mark.parametrize(
    ("covariance", "message"),
    [
        ([1.0, 1.0], "shape"),
        ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "shape"),
        ([[np.inf, 0.0], [0.0, 1.0]], "finite"),
        ([[1.0, 0.5], [0.0, 1.0]], "symmetric"),
        ([[1.0, 2.0], [2.0, 1.0]], "positive definite"),
    ],
)
def test_pixel_uncertainty_rejects_invalid_covariances(
    covariance: list[float] | list[list[float]], message: str
) -> None:
    with pytest.raises(ValueError, match=f"left_covariances.*{message}"):
        _ = PixelUncertainty(np.array(covariance), np.eye(2))
    with pytest.raises(ValueError, match=f"right_covariances.*{message}"):
        _ = PixelUncertainty(np.eye(2), np.array(covariance))


def test_correlated_pixel_covariances_are_accepted() -> None:
    covariance = np.array([[1.0, 0.5], [0.5, 2.0]])
    information = PixelUncertainty(covariance, np.eye(2)).information_matrices(1)
    expected = np.zeros((1, 4, 4))
    # The inverse of [[a, b], [b, c]] is [[c, -b], [-b, a]] / (a c - b^2).
    expected[0, :2, :2] = np.array([[2.0, -0.5], [-0.5, 1.0]]) / 1.75
    expected[0, 2:, 2:] = np.eye(2)
    np.testing.assert_allclose(information, expected, atol=1e-15)


def test_covariances_of_another_point_count_are_rejected(
    rig: AnyStereoRig, world_points: FloatArray
) -> None:
    uncertainty = PixelUncertainty(
        np.eye(2), np.broadcast_to(np.eye(2), (len(world_points) - 1, 2, 2))
    )
    with pytest.raises(ValueError, match="right covariances: describe 49 points"):
        _ = uncertainty.point_covariances(rig, world_points)


def test_distances_reject_index_arrays_of_unequal_length() -> None:
    points = MeasuredPoints(positions=np.zeros((2, 3)), covariances=np.zeros((2, 3, 3)))
    with pytest.raises(ValueError, match="equal shapes"):
        _ = points.distances([0, 1], [1])

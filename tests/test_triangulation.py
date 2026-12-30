from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray
from camera_parameter import (
    EquirectangularCameraModel,
    KannalaBrandtCameraModel,
    PinholeCameraModel,
)

from stereo_measurement import (
    AnyStereoRig,
    LinearTriangulator,
    MidpointTriangulator,
    PixelUncertainty,
    ReprojectionTriangulator,
    StereoRig,
    Triangulator,
)

from .conftest import distorted_rig, make_camera, pinhole_rig

TRIANGULATORS: dict[str, Triangulator] = {
    "midpoint": MidpointTriangulator(),
    "linear": LinearTriangulator(),
    "reprojection": ReprojectionTriangulator(),
    "reprojection_from_midpoint": ReprojectionTriangulator(
        initial=MidpointTriangulator()
    ),
}


@pytest.mark.parametrize("name", sorted(TRIANGULATORS))
def test_recovers_exact_points(
    name: str, rig: AnyStereoRig, world_points: FloatArray
) -> None:
    left, right = rig.project(world_points)
    result = TRIANGULATORS[name].triangulate(rig, left.pixels, right.pixels)
    assert np.all(result.is_valid)
    np.testing.assert_allclose(result.points, world_points, atol=1e-7)
    np.testing.assert_allclose(result.left_reprojection_errors, 0.0, atol=1e-5)
    np.testing.assert_allclose(result.right_reprojection_errors, 0.0, atol=1e-5)
    left_offsets = world_points - rig.left_camera.extrinsic.camera_center
    right_offsets = world_points - rig.right_camera.extrinsic.camera_center
    cosines = np.sum(left_offsets * right_offsets, axis=-1) / (
        np.linalg.norm(left_offsets, axis=-1) * np.linalg.norm(right_offsets, axis=-1)
    )
    np.testing.assert_allclose(result.parallax_angles, np.arccos(cosines), atol=1e-8)


def test_reprojection_minimizes_reprojection_error(
    rig: AnyStereoRig, world_points: FloatArray
) -> None:
    left, right = rig.project(world_points)
    generator = np.random.default_rng(1)
    left_pixels = left.pixels + generator.normal(0.0, 1.0, left.pixels.shape)
    right_pixels = right.pixels + generator.normal(0.0, 1.0, right.pixels.shape)
    for initial in (MidpointTriangulator(), LinearTriangulator()):
        start = initial.triangulate(rig, left_pixels, right_pixels)
        refined = ReprojectionTriangulator(initial=initial).triangulate(
            rig, left_pixels, right_pixels
        )
        start_costs = (
            start.left_reprojection_errors**2 + start.right_reprojection_errors**2
        )
        refined_costs = (
            refined.left_reprojection_errors**2 + refined.right_reprojection_errors**2
        )
        assert np.all(refined_costs <= start_costs + 1e-9)


def test_reprojection_weights_follow_pixel_uncertainty(
    rig: AnyStereoRig, world_points: FloatArray
) -> None:
    left, right = rig.project(world_points)
    right_pixels = right.pixels + np.array([3.0, -2.0])
    trusted_left = ReprojectionTriangulator(
        pixel_uncertainty=PixelUncertainty.isotropic(0.01, 10.0)
    ).triangulate(rig, left.pixels, right_pixels)
    assert np.all(trusted_left.left_reprojection_errors < 0.01)
    per_point = ReprojectionTriangulator(
        pixel_uncertainty=PixelUncertainty(
            left_covariances=np.broadcast_to(np.eye(2) * 1e-4, (50, 2, 2)),
            right_covariances=np.broadcast_to(np.eye(2) * 100.0, (50, 2, 2)),
        )
    ).triangulate(rig, left.pixels, right_pixels)
    np.testing.assert_allclose(per_point.points, trusted_left.points, atol=1e-9)


@pytest.mark.parametrize("name", ["midpoint", "linear"])
def test_marks_points_behind_cameras_invalid(name: str) -> None:
    rig = pinhole_rig()
    points = np.array([[0.0, 0.0, 0.0], [0.0, -12.0, 0.0]])
    assert np.all(rig.left_camera.depths(points[1:]) < 0.0)
    # A point behind both cameras images through the opposite rays, whose lines
    # still meet at the point.
    left, right = (
        (camera.extrinsic.transform_points(points) / camera.depths(points)[:, None])
        @ camera.intrinsic.matrix.T
        for camera in (rig.left_camera, rig.right_camera)
    )
    result = TRIANGULATORS[name].triangulate(rig, left[:, :2], right[:, :2])
    np.testing.assert_array_equal(result.is_valid, [True, False])
    assert np.all(np.isnan(result.points[1:]))
    assert np.all(np.isnan(result.left_reprojection_errors[1:]))
    assert np.all(np.isnan(result.parallax_angles[1:]))


def test_parallel_rays_yield_no_midpoint(rig: AnyStereoRig) -> None:
    far = rig.left_camera.extrinsic.transform_points_to_world(
        np.array([[0.0, 0.0, 1e12]])
    )
    left, right = rig.project(far)
    result = MidpointTriangulator(parallel_tolerance=1e-6).triangulate(
        rig, left.pixels, right.pixels
    )
    assert not result.is_valid[0]


@pytest.mark.parametrize("name", sorted(TRIANGULATORS))
def test_points_at_infinity_are_invalid(name: str) -> None:
    model = PinholeCameraModel.create(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    rig = StereoRig(
        left_camera=make_camera(model, [0.0, -5.0, 0.3], [0.4, 0.0, 0.0]),
        right_camera=make_camera(model, [0.5, -5.0, 0.3], [0.9, 0.0, 0.0]),
    )
    pixels = np.random.default_rng(0).uniform([0.0, 0.0], [640.0, 480.0], (200, 2))
    result = TRIANGULATORS[name].triangulate(rig, pixels, pixels)
    assert not np.any(result.is_valid)


@pytest.mark.parametrize("name", sorted(TRIANGULATORS))
def test_fisheye_points_beyond_ninety_degrees(name: str) -> None:
    model = KannalaBrandtCameraModel.create(fx=150.0, fy=150.0, cx=320.0, cy=240.0)
    rig = StereoRig(
        left_camera=make_camera(model, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        right_camera=make_camera(model, [0.5, 0.0, 0.0], [0.5, 1.0, 0.0]),
    )
    points = np.array([[0.2, -0.5, 3.0], [0.2, -3.0, 3.0], [0.2, 0.5, 3.0]])
    assert np.all(rig.left_camera.depths(points[:2]) < 0.0)
    left, right = rig.project(points)
    result = TRIANGULATORS[name].triangulate(rig, left.pixels, right.pixels)
    assert np.all(result.is_valid)
    np.testing.assert_allclose(result.points, points, atol=1e-9)


def test_rays_that_meet_behind_a_fisheye_are_invalid() -> None:
    model = KannalaBrandtCameraModel.create(fx=150.0, fy=150.0, cx=320.0, cy=240.0)
    left_camera = make_camera(model, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    right_camera = make_camera(model, [0.5, 0.0, 0.0], [0.5, 1.0, 0.0])
    rig = StereoRig(left_camera=left_camera, right_camera=right_camera)
    point = np.array([[0.2, 0.5, 3.0]])
    result = LinearTriangulator().triangulate(
        rig,
        left_camera.project(-point).pixels,
        right_camera.project(np.array([[1.0, 0.0, 0.0]]) - point).pixels,
    )
    assert not result.is_valid[0]


def test_refinement_continues_after_a_step_out_of_the_image_domain() -> None:
    # The first steps from this start leave the domain of the distorted camera.
    rig = distorted_rig()
    left = np.array([[282.362948, 188.552445]])
    right = np.array([[336.496895, 236.995384]])
    result = ReprojectionTriangulator(initial=MidpointTriangulator()).triangulate(
        rig, left, right
    )
    assert result.is_valid[0]
    assert result.left_reprojection_errors[0] < 10.0
    assert result.right_reprojection_errors[0] < 10.0


@pytest.mark.parametrize("name", sorted(TRIANGULATORS))
def test_matches_across_the_seam_of_a_panorama_are_close(name: str) -> None:
    # The point is behind both cameras, and the noise puts its pixels on opposite edges.
    model = EquirectangularCameraModel.from_image_size(
        width=640, height=480, corner_offset=-0.5
    )
    rig = StereoRig(
        left_camera=make_camera(model, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        right_camera=make_camera(model, [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]),
    )
    point = np.array([[0.0, -5.0, 0.5]])
    left, right = rig.project(point)
    left_pixels = np.array([[-0.4, left.pixels[0, 1]]])
    right_pixels = np.array([[639.4, right.pixels[0, 1]]])
    result = TRIANGULATORS[name].triangulate(rig, left_pixels, right_pixels)
    assert result.is_valid[0]
    np.testing.assert_allclose(result.points, point, atol=0.1)
    assert result.left_reprojection_errors[0] < 0.5
    assert result.right_reprojection_errors[0] < 0.5


def test_small_parallax_angles_are_exact() -> None:
    model = PinholeCameraModel.create(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    rig = StereoRig(
        left_camera=make_camera(model, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        right_camera=make_camera(model, [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]),
    )
    left, right = rig.project(np.array([[0.0, 1e8, 0.0]]))
    result = LinearTriangulator().triangulate(rig, left.pixels, right.pixels)
    assert result.parallax_angles[0] == pytest.approx(1e-8, rel=1e-6)


def test_rejects_invalid_settings() -> None:
    with pytest.raises(ValueError, match="max iterations"):
        _ = ReprojectionTriangulator(max_iterations=0)
    with pytest.raises(ValueError, match="tolerance"):
        _ = ReprojectionTriangulator(tolerance=-1.0)
    with pytest.raises(ValueError, match="parallel tolerance"):
        _ = MidpointTriangulator(parallel_tolerance=float("nan"))

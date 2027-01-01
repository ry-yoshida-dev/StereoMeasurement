from __future__ import annotations

import numpy as np
import pytest
from array_type import FloatArray
from camera_parameter import (
    PinholeCameraModel,
    PixelOrigin,
    RadialTangentialCameraModel,
    SingleIntrinsic,
)

from stereo_measurement import AnyStereoRig, RectifiedStereoRig, StereoRig

from .conftest import make_camera


def test_rectified_points_share_rows(
    rig: AnyStereoRig, world_points: FloatArray
) -> None:
    rectified = rig.rectify().rig
    left = rectified.left_camera.project(world_points).pixels
    right = rectified.right_camera.project(world_points).pixels
    np.testing.assert_allclose(left[:, 1], right[:, 1], atol=1e-8)
    assert np.all(left[:, 0] > right[:, 0])


def test_rectified_cameras_keep_centers(rig: AnyStereoRig) -> None:
    rectified = rig.rectify().rig
    np.testing.assert_allclose(
        rectified.left_camera.extrinsic.camera_center,
        rig.left_camera.extrinsic.camera_center,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        rectified.right_camera.extrinsic.camera_center,
        rig.right_camera.extrinsic.camera_center,
        atol=1e-12,
    )
    assert rectified.baseline_length == pytest.approx(rig.baseline_length)


def test_sampling_maps_point_along_the_same_rays(rig: AnyStereoRig) -> None:
    rectification = rig.rectify()
    pairs = (
        (rectification.rig.left_camera, rig.left_camera, rectification.left_map),
        (rectification.rig.right_camera, rig.right_camera, rectification.right_map),
    )
    for rectified, original, sampling_map in pairs:
        rows, columns = np.nonzero(sampling_map.is_valid)
        assert rows.size > 0.5 * sampling_map.is_valid.size
        selection = np.arange(0, rows.size, 997)
        pixels = np.stack([columns[selection], rows[selection]], axis=-1).astype(float)
        rays = rectified.unproject(pixels)
        points = rays.origins + 7.0 * rays.directions
        np.testing.assert_allclose(
            original.project(points).pixels,
            sampling_map.pixels[rows[selection], columns[selection]],
            atol=1e-6,
        )


def test_unseen_directions_sample_outside_the_source() -> None:
    model = RadialTangentialCameraModel.create(
        fx=300.0, fy=300.0, cx=320.0, cy=240.0, k1=-0.3
    )
    rig = StereoRig(
        left_camera=make_camera(model, [0.0, 0.0, 0.0], [2.0, 1.0, 0.0]),
        right_camera=make_camera(model, [0.5, 0.0, 0.0], [-1.5, 1.0, 0.0]),
    )
    sampling_map = rig.rectify().left_map
    is_inside = np.all(
        (sampling_map.pixels >= -0.5) & (sampling_map.pixels < [639.5, 479.5]), axis=-1
    )
    np.testing.assert_array_equal(is_inside, sampling_map.is_valid)
    assert np.any(is_inside) and not np.all(is_inside)


def test_custom_rectified_intrinsic(rig: AnyStereoRig) -> None:
    intrinsic = SingleIntrinsic(
        camera_model=PinholeCameraModel.create(fx=400.0, fy=400.0, cx=200.0, cy=150.0),
        image_size=np.array([400, 300]),
        pixel_origin=PixelOrigin.CORNER,
    )
    rectification = rig.rectify(intrinsic)
    assert rectification.left_map.pixels.shape == (300, 400, 2)
    assert rectification.rig.focal_length == 400.0


def test_disparity_to_points(rig: AnyStereoRig, world_points: FloatArray) -> None:
    rectified = rig.rectify().rig
    left = rectified.left_camera.project(world_points).pixels
    right = rectified.right_camera.project(world_points).pixels
    disparities = left[:, 0] - right[:, 0]
    np.testing.assert_allclose(
        rectified.depths(disparities),
        rectified.left_camera.depths(world_points),
        rtol=1e-10,
    )
    result = rectified.points(left, disparities)
    assert np.all(result.is_valid)
    np.testing.assert_allclose(result.points, world_points, atol=1e-9)


def test_point_map_marks_missing_disparities(rig: AnyStereoRig) -> None:
    rectified = rig.rectify().rig
    disparity_map = np.full((480, 640), 50.0)
    disparity_map[0, 0] = 0.0
    disparity_map[1, 1] = np.nan
    disparity_map[2, 2] = np.inf
    result = rectified.point_map(disparity_map)
    assert result.points.shape == (480, 640, 3)
    assert not result.is_valid[0, 0] and not result.is_valid[1, 1]
    assert np.isnan(result.points[:1, :1]).all()
    assert not result.is_valid[2, 2] and np.isnan(result.points[2:3, 2:3]).all()
    expected_depth = rectified.focal_length * rectified.baseline_length / 50.0
    np.testing.assert_allclose(
        rectified.left_camera.depths(result.points[3:5, 3:5].reshape(-1, 3)),
        expected_depth,
    )


def test_depth_standard_deviation_matches_derivative(rig: AnyStereoRig) -> None:
    rectified = rig.rectify().rig
    disparities = np.array([10.0, 40.0, 120.0])
    step = 1e-6
    derivatives = (
        rectified.depths(disparities + step) - rectified.depths(disparities - step)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        rectified.depth_standard_deviations(disparities, 0.3),
        np.abs(derivatives) * 0.3,
        rtol=1e-6,
    )
    assert np.isnan(rectified.depth_standard_deviations(np.array([0.0]), 0.3)).all()
    with pytest.raises(ValueError, match="standard deviations"):
        _ = rectified.depth_standard_deviations(disparities, -1.0)


def test_rectified_rig_rejects_unrectified_cameras() -> None:
    model = PinholeCameraModel.create(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    left = make_camera(model, [0.0, -5.0, 0.0], [0.0, 0.0, 0.0])
    right = make_camera(model, [0.3, -5.0, 0.0], [0.3, 0.0, 0.0])
    _ = RectifiedStereoRig(left_camera=left, right_camera=right)
    with pytest.raises(ValueError, match="positive x axis"):
        _ = RectifiedStereoRig(left_camera=right, right_camera=left)
    toed_in = make_camera(model, [0.3, -5.0, 0.0], [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="orientation"):
        _ = RectifiedStereoRig(left_camera=left, right_camera=toed_in)


def test_rectify_rejects_baseline_along_view() -> None:
    model = PinholeCameraModel.create(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    rig = StereoRig(
        left_camera=make_camera(model, [0.0, -5.0, 0.0], [0.0, 0.0, 0.0]),
        right_camera=make_camera(model, [0.0, -4.0, 0.0], [0.0, 1.0, 0.0]),
    )
    with pytest.raises(ValueError, match="parallel"):
        _ = rig.rectify()


def test_rectified_rig_rejects_cameras_of_unequal_intrinsics() -> None:
    model = PinholeCameraModel.create(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    longer = PinholeCameraModel.create(fx=510.0, fy=510.0, cx=320.0, cy=240.0)
    eye, target = [0.3, -5.0, 0.0], [0.3, 0.0, 0.0]
    left = make_camera(model, [0.0, -5.0, 0.0], [0.0, 0.0, 0.0])
    for right in (
        make_camera(longer, eye, target),
        make_camera(model, eye, target, PixelOrigin.CORNER),
    ):
        with pytest.raises(ValueError, match="share intrinsics"):
            _ = RectifiedStereoRig(left_camera=left, right_camera=right)


def test_disparity_arrays_must_match_the_pixels_and_the_image(
    rig: AnyStereoRig,
) -> None:
    rectified = rig.rectify().rig
    with pytest.raises(ValueError, match="disparities"):
        _ = rectified.points(np.zeros((3, 2)), np.ones(4))
    with pytest.raises(ValueError, match="disparity map"):
        _ = rectified.point_map(np.ones((640, 480)))

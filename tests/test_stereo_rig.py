from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from array_type import FloatArray
from camera_parameter import CoordinateHandedness, PinholeCameraModel
from handedness_rotation import HandednessMismatchError

from stereo_measurement import AnyStereoRig, StereoRig

from .conftest import make_camera, pinhole_rig


def test_baseline_and_relative_pose(rig: AnyStereoRig) -> None:
    left_center = rig.left_camera.extrinsic.camera_center
    right_center = rig.right_camera.extrinsic.camera_center
    np.testing.assert_allclose(rig.baseline, right_center - left_center)
    relative = rig.relative_extrinsic
    np.testing.assert_allclose(
        relative.transform_points(
            rig.left_camera.extrinsic.transform_points(left_center[np.newaxis])
        ),
        rig.right_camera.extrinsic.transform_points(left_center[np.newaxis]),
        atol=1e-12,
    )
    assert rig.coordinate_handedness is CoordinateHandedness.RIGHT


def test_essential_matrix_holds_for_true_rays(
    rig: AnyStereoRig, world_points: FloatArray
) -> None:
    left_rays = rig.left_camera.extrinsic.transform_points(world_points)
    right_rays = rig.right_camera.extrinsic.transform_points(world_points)
    residuals = cast(
        FloatArray,
        np.einsum("mi,ij,mj->m", right_rays, rig.essential_matrix, left_rays),
    )
    np.testing.assert_allclose(residuals, 0.0, atol=1e-10)


def test_epipolar_errors(rig: AnyStereoRig, world_points: FloatArray) -> None:
    left_projection, right_projection = rig.project(world_points)
    errors = rig.epipolar_errors(left_projection.pixels, right_projection.pixels)
    np.testing.assert_allclose(errors, 0.0, atol=1e-9)
    shifted = right_projection.pixels + np.array([0.0, 5.0])
    assert np.all(rig.epipolar_errors(left_projection.pixels, shifted) > 1e-4)


def test_rejects_mismatched_handedness() -> None:
    rig = pinhole_rig()
    mirrored = rig.right_camera.extrinsic.change_basis(
        camera_basis=np.diag([-1.0, 1.0, 1.0]),
        world_basis=np.diag([-1.0, 1.0, 1.0]),
    )
    right = type(rig.right_camera)(
        intrinsic=rig.right_camera.intrinsic, extrinsic=mirrored
    )
    with pytest.raises(HandednessMismatchError):
        _ = StereoRig(left_camera=rig.left_camera, right_camera=right)


def test_rejects_coincident_cameras() -> None:
    model = PinholeCameraModel.create(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    camera = make_camera(model, [0.0, -5.0, 0.0], [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="same position"):
        _ = StereoRig(left_camera=camera, right_camera=camera)


def test_rejects_coincident_cameras_up_to_rounding() -> None:
    model = PinholeCameraModel.create(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    eye = [0.1, -5.3, 1.7]
    left = make_camera(model, eye, [0.0, 0.0, 0.0])
    right = make_camera(model, eye, [0.4, 0.3, 0.2])
    assert not np.array_equal(
        left.extrinsic.camera_center, right.extrinsic.camera_center
    )
    with pytest.raises(ValueError, match="same position"):
        _ = StereoRig(left_camera=left, right_camera=right)


def test_rejects_invalid_correspondences(rig: AnyStereoRig) -> None:
    with pytest.raises(ValueError, match="shape"):
        _ = rig.unproject(np.zeros((3, 2)), np.zeros((4, 2)))
    with pytest.raises(ValueError, match="finite"):
        _ = rig.unproject(np.full((1, 2), np.nan), np.zeros((1, 2)))

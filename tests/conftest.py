"""Shared fixtures for stereo_measurement tests."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from array_type import FloatArray
from camera_parameter import (
    CameraModel,
    CoordinateHandedness,
    KannalaBrandtCameraModel,
    PinholeCameraModel,
    PixelOrigin,
    RadialTangentialCameraModel,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)
from rotation import RotationMatrix

from stereo_measurement import AnyStereoRig, StereoRig

IMAGE_SIZE = (640, 480)


def make_camera[M: CameraModel](
    camera_model: M,
    eye: list[float],
    target: list[float],
    pixel_origin: PixelOrigin = PixelOrigin.CENTER,
) -> SingleCameraParameter[M, RotationMatrix]:
    return SingleCameraParameter(
        intrinsic=SingleIntrinsic(
            camera_model=camera_model,
            image_size=np.array(IMAGE_SIZE),
            pixel_origin=pixel_origin,
        ),
        extrinsic=SingleExtrinsic.look_at(
            eye=eye,
            target=target,
            up=[0.0, 0.0, 1.0],
            representation=RotationMatrix,
            coordinate_handedness=CoordinateHandedness.RIGHT,
        ),
    )


def pinhole_rig() -> AnyStereoRig:
    model = PinholeCameraModel.create(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    return StereoRig(
        left_camera=make_camera(model, [-0.25, -5.0, 0.2], [-0.1, 0.0, 0.0]),
        right_camera=make_camera(model, [0.25, -5.0, 0.2], [0.1, 0.0, 0.0]),
    )


def distorted_rig() -> AnyStereoRig:
    left_model = RadialTangentialCameraModel.create(
        fx=520.0, fy=510.0, cx=322.0, cy=238.0, k1=-0.12, k2=0.02, p1=1e-3, p2=-5e-4
    )
    right_model = KannalaBrandtCameraModel.create(
        fx=300.0, fy=305.0, cx=318.0, cy=242.0, k1=0.05, k2=-0.01, k3=1e-3, k4=-1e-4
    )
    return StereoRig(
        left_camera=make_camera(left_model, [-0.4, -5.0, 0.3], [0.0, 0.0, 0.0]),
        right_camera=make_camera(
            right_model, [0.5, -4.8, 0.1], [0.2, 0.0, 0.1], PixelOrigin.CORNER
        ),
    )


RIGS = {"pinhole": pinhole_rig, "distorted": distorted_rig}


@pytest.fixture(params=sorted(RIGS))
def rig(request: pytest.FixtureRequest) -> AnyStereoRig:
    name = cast(str, request.param)
    return RIGS[name]()


@pytest.fixture
def world_points() -> FloatArray:
    generator = np.random.default_rng(0)
    return generator.uniform([-1.0, -1.0, -0.8], [1.0, 1.5, 0.8], size=(50, 3))

# StereoMeasurement

## Overview

`stereo_measurement` measures 3D positions, distances, and areas from two calibrated images, and states how precise each measurement is. The cameras are [camera-parameter](https://github.com/ry-yoshida-dev/CameraParameter) cameras, so each may use any camera model, distortion and fisheye included; every computation goes through the models' own projections and rays, never through an undistorted approximation.

- **Stereo rig**: two cameras with their relative pose, essential matrix, and an epipolar error in radians that screens matches of any camera model.
- **Triangulation**: world points from corresponding pixels, with reprojection errors, parallax angles, and whether each point lies ahead of both cameras along its rays.
- **Uncertainty**: pixel covariances propagated into a covariance for every point, and from there into distances and polygon areas.
- **Rectification**: pinhole cameras whose matches share an image row, the maps that resample the original images, and disparities converted into depths and world points.

Finding the correspondences or the disparity map is left to the caller, such as [ImageKeypoint](https://github.com/ry-yoshida-dev/ImageKeypoint) for keypoint matches.

| Triangulator | Method | Use |
| --- | --- | --- |
| `MidpointTriangulator` | Midpoint of the shortest segment between the rays | Fastest, closed form |
| `LinearTriangulator` | Homogeneous linear (DLT) solution on ray directions | Closed form, independent of the world frame |
| `ReprojectionTriangulator` | Minimum of the weighted reprojection error by Levenberg-Marquardt | Most accurate under pixel noise |

## Installation

```bash
pip install .
```

## Usage

```python
import numpy as np
from camera_parameter import (
    CoordinateHandedness,
    PixelOrigin,
    RadialTangentialCameraModel,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)
from rotation import RotationMatrix

from stereo_measurement import (
    MeasuredPoints,
    PixelUncertainty,
    ReprojectionTriangulator,
    StereoRig,
)

intrinsic = SingleIntrinsic(
    camera_model=RadialTangentialCameraModel.create(
        fx=1000.0, fy=1000.0, cx=640.0, cy=360.0, k1=-0.1, k2=0.01
    ),
    image_size=np.array([1280, 720]),
    pixel_origin=PixelOrigin.CENTER,
)


def camera_at(
    x: float,
) -> SingleCameraParameter[RadialTangentialCameraModel, RotationMatrix]:
    extrinsic = SingleExtrinsic.look_at(
        eye=[x, -10.0, 1.5],
        target=[0.0, 0.0, 0.0],
        up=[0.0, 0.0, 1.0],
        representation=RotationMatrix,
        coordinate_handedness=CoordinateHandedness.RIGHT,
    )
    return SingleCameraParameter(intrinsic=intrinsic, extrinsic=extrinsic)


rig = StereoRig(left_camera=camera_at(-0.5), right_camera=camera_at(0.5))

# Matched pixels of three corners of a wall, here made by projecting them.
corners = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 2.0]])
left, right = rig.project(corners)
assert np.all(rig.epipolar_errors(left.pixels, right.pixels) < 1e-3)

pixel_uncertainty = PixelUncertainty.isotropic(0.5)  # matching error in pixels
triangulated = ReprojectionTriangulator(
    pixel_uncertainty=pixel_uncertainty
).triangulate(rig, left.pixels, right.pixels)
points = MeasuredPoints.from_triangulation(rig, triangulated, pixel_uncertainty)

width = points.distances([0], [1])  # 2.0 ± its standard deviation
area = points.polygon_area([0, 1, 2])  # 2.0 ± its standard deviation
print(width.values, width.standard_deviations, area.values, area.standard_deviations)

# Rectify, then turn a disparity map of the rectified left image into points.
rectification = rig.rectify()
point_map = rectification.rig.point_map(np.full((720, 1280), 100.0))
depth_error = rectification.rig.depth_standard_deviations(100.0, 0.25)
```

`rectification.left_map.pixels` is where each rectified pixel samples the original image; pass its two channels as float32 maps to `cv2.remap` to render the rectified images for a stereo matcher.

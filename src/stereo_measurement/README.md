# stereo_measurement

## Overview

Stereo photogrammetry with cameras of any camera model: triangulation, propagation of pixel errors, rectification, and measurements between points.

## Components

| Component | Description |
|---|---|
| [stereo_rig.py](stereo_rig.py) | `StereoRig`: two cameras, their relative pose, epipolar errors, and rectification |
| [pixel_uncertainty.py](pixel_uncertainty.py) | `PixelUncertainty`: pixel covariances, as weights and propagated into point covariances |
| [projection_jacobian_calculator.py](projection_jacobian_calculator.py) | `ProjectionJacobianCalculator`: derivatives of pixel coordinates with respect to world points |
| [triangulation/](triangulation/README.md) | World points from corresponding pixels |
| [rectification/](rectification/README.md) | Rectified pairs and the conversion of disparities |
| [measurement/](measurement/README.md) | Distances and areas with propagated errors |

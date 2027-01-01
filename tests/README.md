# tests

## Overview

Pytest suite for the `stereo_measurement` package. Every test that takes the `rig` fixture runs on a pinhole pair and on a pair of a radial-tangential and a fisheye camera.

## Components

| Component | Description |
|-----------|-------------|
| [conftest.py](./conftest.py) | Pinhole and distorted stereo rigs, and points in front of them |
| [test_stereo_rig.py](./test_stereo_rig.py) | Relative pose, essential matrix, epipolar errors, and validation |
| [test_triangulation.py](./test_triangulation.py) | Exact recovery by every triangulator, reprojection refinement and weights, and invalid points |
| [test_rectification.py](./test_rectification.py) | Shared rows, sampling maps, custom intrinsics, disparities to depths and points, and validation |
| [test_measurement.py](./test_measurement.py) | Jacobians by both derivative methods, covariances against Monte Carlo, distances, polygon areas, and validation |

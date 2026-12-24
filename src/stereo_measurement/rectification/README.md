# rectification

## Overview

Rectified stereo pairs, whose corresponding points share an image row, and the conversion of their disparities into depths and world points.

## Components

| Component | Description |
|---|---|
| [rectified_stereo_rig.py](rectified_stereo_rig.py) | `RectifiedStereoRig`: depths, depth deviations, and world points from disparities |
| [stereo_rectification.py](stereo_rectification.py) | `StereoRectification`: a rectified rig with the maps of both images |
| [sampling_map.py](sampling_map.py) | `SamplingMap`: where each pixel of a rendered image samples another camera's image |
| [point_map.py](point_map.py) | `PointMap`: world points from disparities with their validity |

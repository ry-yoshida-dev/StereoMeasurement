# triangulation

## Overview

Estimation of world points from corresponding pixels of a `StereoRig`, evaluated by reprojection error, parallax, and whether the points lie ahead of both cameras along their rays.

## Components

| Component | Description |
|---|---|
| [triangulator.py](triangulator.py) | `Triangulator`: validates correspondences and evaluates the points its subclasses estimate |
| [triangulators/](triangulators/README.md) | Triangulation methods |
| [pixel_residuals.py](pixel_residuals.py) | `PixelResiduals`: offsets of projected from observed pixels, across the seam of a panorama |
| [triangulated_points.py](triangulated_points.py) | `TriangulatedPoints`: points with their validity, reprojection errors, and parallax angles |

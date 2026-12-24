# triangulators

## Overview

Implementations of `Triangulator`. Each works with every camera model, because it uses the rays or projections of the cameras rather than projection matrices.

## Components

| Component | Description |
|---|---|
| [midpoint.py](midpoint.py) | `MidpointTriangulator`: midpoint of the shortest segment between the rays, closed form |
| [linear.py](linear.py) | `LinearTriangulator`: homogeneous linear (DLT) solution on ray directions |
| [reprojection.py](reprojection.py) | `ReprojectionTriangulator`: minimum of the weighted reprojection error by Levenberg-Marquardt |

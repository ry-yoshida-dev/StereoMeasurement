from __future__ import annotations

from dataclasses import dataclass

from rotation import SingleRotation

from .rectified_stereo_rig import RectifiedStereoRig
from .sampling_map import SamplingMap


@dataclass(frozen=True)
class StereoRectification:
    """
    A rectified stereo rig and the maps that render its images from the originals.

    Parameters
    ----------
    rig : RectifiedStereoRig
        Rectified cameras, whose images match points along rows.
    left_map : SamplingMap
        Where each rectified left pixel samples the original left image.
    right_map : SamplingMap
        Where each rectified right pixel samples the original right image.
    """

    rig: RectifiedStereoRig[SingleRotation, SingleRotation]
    left_map: SamplingMap
    right_map: SamplingMap

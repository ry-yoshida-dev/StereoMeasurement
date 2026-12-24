from __future__ import annotations

from dataclasses import dataclass

from array_type import FloatArray


@dataclass(frozen=True)
class MeasuredValues:
    """
    Measured quantities with their first-order standard deviations.

    Parameters
    ----------
    values : FloatArray
        Measured values, of any shape.
    standard_deviations : FloatArray
        Standard deviation of each value, in the same units and shape.
    """

    values: FloatArray
    standard_deviations: FloatArray

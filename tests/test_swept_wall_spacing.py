"""Physical spacing is projected onto the actual swept wall face."""
import numpy as np
import pytest

from turbodash.meshing.kernel.meshing.wall_spacing import measure_first_layer_spacing


@pytest.mark.parametrize("span_shear", [0., .5])
def test_discrete_wall_normal_distinguishes_chart_and_physical_height(span_shear):
    q = np.array([[0., 0.], [1., 0.], [1., .1], [0., .1]])
    first = np.column_stack((q, np.zeros(4)))
    second = first + [0, span_shear, 1]
    section = {"cells": {3: np.array([[0, 1, 2, 3]])},
               "boundaries": {"main_blade": np.array([[0, 1]])},
               "wall_names": ["main_blade"], "profile": {"heights": [.1]}}
    result = measure_first_layer_spacing(section, np.stack((first, second)), [0, 1])
    wall = result["walls"]["main_blade"]
    assert wall["coverage_fraction"] == 1
    assert wall["physical_center_offset_mm"]["median"] == pytest.approx(.1)
    assert wall["physical_normal_height_mm"]["median"] == pytest.approx(.1 / np.sqrt(1 + span_shear**2))

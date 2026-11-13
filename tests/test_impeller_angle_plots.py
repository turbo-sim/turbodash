"""Angle editor coordinates are generated from the accepted Python geometry."""

from copy import deepcopy

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.apps.app_impeller import angle_handles, model, plots
from turbodash.geometry.impeller.angles import metal_angle


@pytest.mark.parametrize("family,count", [("turning", 0), ("quartic_bezier", 5)])
def test_angle_editor_uses_actual_scalar_law_and_section_distance_maps(family, count):
    config = angle_handles.select_family(model.default_config(), family, "hub")
    config = angle_handles.select_family(config, family, "shroud")
    config["numerics"].update(
        streamwise_points=41, spanwise_points=3, integration_points=401
    )
    geometry = model.validate_config(config)
    figure = plots.build_figures(geometry, display_points=601, include_stacking=False)[
        "angles"
    ]
    editor = figure.layout.meta["angle_editor"]
    for index, name in ((0, "hub"), (-1, "shroud")):
        section = geometry.sections[index]
        mapping = editor["maps"][name]
        assert_allclose(mapping["u"], mapping["m_prime_normalized"], atol=2e-16)
        assert mapping["m_prime"][-1] == pytest.approx(section.mapping.prime_length)
        assert mapping["m"][-1] == pytest.approx(1000 * section.mapping.length_m)
        assert mapping["m_normalized"][-1] == pytest.approx(1)
        assert len(editor["sections"][name]["control_points"]) == count
        trace = figure.data[0 if name == "hub" else 1]
        assert_allclose(
            trace.y,
            np.rad2deg(
                metal_angle(np.asarray(trace.x), section.parameters["camberline"])
            ),
            atol=1e-12,
        )


def test_free_control_extents_keep_nonmonotonic_angle_handles_in_plot_autorange():
    config = angle_handles.select_family(model.default_config(), "quartic_bezier")
    config = deepcopy(config)
    config["sections"][0]["camberline"]["control_2_angle_deg"] = 45
    config["numerics"].update(
        streamwise_points=41, spanwise_points=3, integration_points=401
    )
    geometry = model.validate_config(config)
    figure = plots.build_figures(geometry, display_points=601, include_stacking=False)[
        "angles"
    ]
    extents = figure.data[2]
    assert extents.meta["kind"] == "angle_controls"
    assert extents.y[2] == 45
    assert extents.marker.opacity == 0
    assert not extents.showlegend
    assert len(extents.meta["coordinates"]["m"]) == 5

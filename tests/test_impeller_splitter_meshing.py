"""The two wall families share the authoritative 3D geometry and one chart."""
from pathlib import Path

import numpy as np
import pytest

from turbodash.geometry.impeller import load_config
from turbodash.geometry.impeller.splitter_meshing import build_wall_passage


@pytest.fixture(scope="module")
def passage():
    source = Path(__file__).parents[1] / "development/meshing_controls/data/impeller/source_case.yaml"
    config = load_config(source)
    config["construction"].update(splitters=True, splitter_length_fraction=.7)
    config["numerics"].update(streamwise_points=61, spanwise_points=5, integration_points=501)
    return build_wall_passage(config, options={"profile_points": 151})


@pytest.mark.parametrize("name", ["main_blade", "splitter"])
def test_common_chart_recovers_authoritative_xyz(passage, name):
    section = passage.sections[name]
    offset = getattr(section.mapping, "main_prime_start", 0.0)
    for side in ("plus", "minus"):
        chart = getattr(section, side + "_chart") + [offset, 0]
        q = -passage.mapping.reference_radius * chart[:, ::-1]
        actual = passage.mapping.map_points(q, passage.span_fraction)
        np.testing.assert_allclose(actual, getattr(section, side) * 1000, atol=1e-7, rtol=0)


def test_full_main_pitch_and_separate_contours(passage):
    pitch = passage.mapping.pitch
    np.testing.assert_allclose(passage.curves["periodic_right"] - passage.curves["periodic_left"],
                               np.tile([pitch, 0], (len(passage.curves["periodic_left"]), 1)))
    assert pitch == pytest.approx(passage.mapping.reference_radius * 2 * np.pi / passage.geometry.blade_count)
    assert set(passage.wall_blades) == {"main_blade", "splitter"}
    assert passage.placement["sampled_pitchwise_margin_mm"] > 0
    # The splitter retains the parent's downstream azimuth with one phase.
    parent = passage.geometry.sample_section(.5, np.array([1.0]))
    child = passage.geometry.splitter.sample_section(.5, np.array([1.0]))
    np.testing.assert_allclose(child.theta - parent.theta, np.pi / passage.geometry.blade_count, atol=1e-12)

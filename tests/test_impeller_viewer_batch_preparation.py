"""The bounded viewer validates once while retaining exact public samples."""

from copy import deepcopy

from numpy.testing import assert_array_equal
import pytest

from turbodash.apps.app_impeller import model, viewer
from turbodash.geometry.impeller import build_impeller


@pytest.fixture(scope="module")
def geometry():
    config = model.default_config()
    config["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=501
    )
    return build_impeller(config)


def test_viewer_batch_reuses_controls_and_matches_public_sampling(geometry, monkeypatch):
    original = viewer.normalize_config
    calls = []

    def counted(config):
        calls.append(True)
        return original(config)

    monkeypatch.setattr(viewer, "normalize_config", counted)
    display = viewer._display_geometry(geometry)
    assert calls == [True]
    assert len(display.v) == 9
    for index, span in enumerate(display.v):
        expected = geometry.sample_section(float(span), display.u)
        for side in ("plus", "minus", "camber"):
            assert_array_equal(getattr(display, side)[index], getattr(expected, side))


def test_viewer_batch_retains_stale_input_guard(geometry):
    edited = deepcopy(geometry)
    edited.config["sections"][0]["camberline"]["turning_location"] += 0.01
    with pytest.raises(ValueError, match="Geometry inputs changed"):
        viewer._display_geometry(edited)

"""Physical endwall controls retain topology and explicit wall heights."""

import numpy as np
import pytest
from turbodash.meshing.spanwise import layer_heights, redistribute, settings


def test_auto_adds_layers_and_matches_both_wall_heights_without_a_transition_jump():
    options = settings(dict(minimum_layers=10))
    heights, report = layer_heights([10.0, 30.0], [0.01, 0.01], [0.03, 0.03], options)
    np.testing.assert_allclose(heights.sum(axis=0), [10, 30], rtol=1e-12)
    np.testing.assert_allclose(heights[0], 0.01)
    np.testing.assert_allclose(heights[-1], 0.03)
    assert report["total_layers"] > 10
    assert (
        np.max(np.maximum(heights[1:] / heights[:-1], heights[:-1] / heights[1:]))
        <= 1.2 + 1e-12
    )
    refined, _ = layer_heights(
        [10.0, 30.0], [0.01, 0.01], [0.03, 0.03], dict(minimum_layers=100)
    )
    assert len(refined) >= 100
    np.testing.assert_allclose(refined[[0, -1]], heights[[0, -1]])


@pytest.mark.parametrize("mode", ["layers", "thickness"])
def test_manual_stack_and_auto_opposite_wall(mode):
    options = dict(hub_mode=mode, hub_layers=8, hub_thickness_mm=0.5, minimum_layers=30)
    heights, report = layer_heights([10.0], [0.02], [0.03], options)
    count = report["pinned_hub_layers"]
    assert count == 8 if mode == "layers" else count > 1
    if mode == "thickness":
        assert heights[:count].sum() == pytest.approx(0.5)
    np.testing.assert_allclose(heights.sum(axis=0), 10)


def test_varying_width_sheared_columns_use_physical_normals_not_span_fraction():
    eta = np.linspace(0, 1, 17)
    base = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    xyz = (
        base[None]
        + eta[:, None, None]
        * np.array([[0.6, 0, 10], [0.6, 0, 12], [0.6, 0, 12], [0.6, 0, 10]])[None]
    )
    cells = {3: np.array([[0, 1, 2, 3]])}
    result, local, report = redistribute(
        xyz, eta, cells, dict(first_height_hub_mm=0.04, first_height_shroud_mm=0.08)
    )
    np.testing.assert_array_equal(result[0], xyz[0])
    np.testing.assert_array_equal(result[-1], xyz[-1])
    assert np.ptp(local[1]) > 0
    for side, target in (("hub", 0.04), ("shroud", 0.08)):
        assert report["first_normal_height_mm"][side]["min"] == pytest.approx(
            target, rel=1e-7
        )
        assert report["first_normal_height_mm"][side]["max"] == pytest.approx(
            target, rel=1e-7
        )
    assert report["maximum_column_height_ratio"] <= 1.2 + 1e-12
    assert report["first_cell_normal_height_mm"]["hub"]["median"] == pytest.approx(0.04)
    assert report["first_cell_normal_height_mm"]["shroud"]["median"] == pytest.approx(
        0.08
    )


def test_curved_physical_columns_preserve_requested_first_heights():
    eta = np.linspace(0, 1, 33)
    xyz = np.tile(
        np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float), (len(eta), 1, 1)
    )
    xyz[:, :, 2] += (10 * eta + eta**2)[:, None]
    xyz[:, :, 0] += (eta**2)[:, None]
    result, _, report = redistribute(
        xyz,
        eta,
        {3: np.array([[0, 1, 2, 3]])},
        dict(first_height_hub_mm=0.01, first_height_shroud_mm=0.05),
    )
    assert report["first_normal_height_mm"]["hub"]["median"] == pytest.approx(
        0.01, rel=1e-7
    )
    assert report["first_normal_height_mm"]["shroud"]["median"] == pytest.approx(
        0.05, rel=1e-7
    )


@pytest.mark.parametrize(
    "value",
    [
        dict(growth_hub=1),
        dict(hub_layers=2.2),
        dict(minimum_layers=True),
        dict(hub_mode="thickness"),
    ],
)
def test_mesh_parameter_domains(value):
    with pytest.raises(ValueError):
        settings(value)

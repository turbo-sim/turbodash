import json
import numpy as np
import pytest
from turbodash.apps.app_impeller.model import default_config
from turbodash.apps.app_impeller import meshing_view
from turbodash.geometry.impeller.meshing import (
    build_design,
    _configuration_for_design,
    generate_mesh,
)


def test_app_requests_physical_endwalls_and_linking_retains_independent_inputs():
    values = [s[2] for s in meshing_view.SETTINGS] + [
        ["enabled"],
        ["enabled"],
        "auto",
        "shroud",
        ["enabled"],
        ["enabled"],
        "auto",
        "auto",
    ]
    result = meshing_view.options_from_values(values)
    assert result["spanwise_distribution"] == "endwall"
    assert result["endwall_linked"]
    assert "span_stretch" not in result
    result.update(endwall_hub_first_height_mm=0.04, endwall_shroud_first_height_mm=0.08)
    design = build_design(default_config(), options=result)
    numerics = _configuration_for_design(design)[0]["mesh"]["numerics"]
    assert numerics["endwall_inflation"]["first_height_shroud_mm"] == 0.04
    result["endwall_linked"] = False
    design = build_design(default_config(), options=result)
    numerics = _configuration_for_design(design)[0]["mesh"]["numerics"]
    assert numerics["endwall_inflation"]["first_height_shroud_mm"] == 0.08


def test_real_impeller_volume_preserves_endwalls_and_reports_physical_layers(tmp_path):
    config = default_config()
    manifest = generate_mesh(
        config,
        tmp_path,
        options=dict(
            spanwise_distribution="endwall",
            span_layers=25,
            target_size_mm=30.0,
            first_height_mm=0.24,
            profile_points=201,
            endwall_linked=False,
            endwall_hub_first_height_mm=0.12,
            endwall_shroud_first_height_mm=0.18,
        ),
    )
    summary = manifest["summary"]
    endwall = summary["endwall_inflation"]
    assert endwall["total_layers"] >= 25
    assert summary["quality"]["min_determinant_jacobian"] > 0
    assert summary["quality"]["max_periodic_error_mm"] < 1e-8
    for side, target in (("hub", 0.12), ("shroud", 0.18)):
        values = endwall["first_normal_height_mm"][side]
        assert values["median"] == pytest.approx(target, rel=0.015)
    assert endwall["maximum_column_height_ratio"] <= 1.2 + 1e-10
    assert endwall["maximum_mesh_edge_height_ratio"] <= 1.2 + 1e-8
    assert endwall["edge_growth_limit_achieved"]
    with np.load(tmp_path / "spanwise_grid.npz") as saved:
        assert saved["xyz"].shape[0] == endwall["total_layers"] + 1
        assert np.ptp(saved["local_span"][1]) > 0
    assert json.loads((tmp_path / "endwall_report.json").read_text()) == endwall


def test_shared_row_api_exposes_endwall_settings_without_changing_legacy_default():
    from turbodash.meshing.turbomoc import _options, _mesh_configuration

    baseline = _options(None, 100.0)
    assert "endwall_inflation" not in _mesh_configuration(baseline)["mesh"]["numerics"]
    value = _options(
        dict(
            endwall_inflation=dict(
                first_height_hub_mm=0.02, first_height_shroud_mm=0.04
            )
        ),
        100.0,
    )
    assert (
        _mesh_configuration(value)["mesh"]["numerics"]["endwall_inflation"][
            "first_height_hub_mm"
        ]
        == 0.02
    )

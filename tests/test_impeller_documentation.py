"""Documentation links serve the canonical notes and their generated figures."""

from pathlib import Path

import pytest

from turbodash.apps.app_impeller import model
from turbodash.apps.app_impeller.app import create_app

DOCS = Path(__file__).resolve().parents[1] / "development/impeller/docs"


@pytest.fixture(scope="module")
def client():
    config = model.default_config()
    config["numerics"].update(
        streamwise_points=41, spanwise_points=3, integration_points=301
    )
    return create_app(config).server.test_client()


@pytest.mark.parametrize(
    "filename",
    [
        "README.md",
        "hub_shroud_parametrization.md",
        "angle_distributions.md",
        "thickness_parametrizations.md",
        "blade_construction.md",
        "disk_backface_parametrization.md",
        "meshing.md",
        "endwall_inflation.md",
        "cutoff_trailing_edge_meshing.md",
        "potential_assisted_meshing.md",
    ],
)
def test_document_route_serves_the_canonical_note(client, filename):
    response = client.get("/_impeller/docs/" + filename)
    assert response.status_code == 200
    assert response.mimetype == "text/plain"
    assert response.data == (DOCS / filename).read_bytes()


def test_documentation_index_lists_all_geometry_notes(client):
    response = client.get("/_impeller/docs")
    assert response.status_code == 200
    for filename in (
        "hub_shroud_parametrization.md",
        "angle_distributions.md",
        "thickness_parametrizations.md",
        "blade_construction.md",
        "disk_backface_parametrization.md",
        "meshing.md",
        "endwall_inflation.md",
        "cutoff_trailing_edge_meshing.md",
        "potential_assisted_meshing.md",
    ):
        assert f'href="/_impeller/docs/{filename}"' in response.text
    assert "impeller_geometry_theory.md" not in response.text
    assert client.get("/_impeller/README.md").status_code == 200


@pytest.mark.parametrize(
    "filename",
    [
        "metal_angle_families.svg",
        "cutoff_mesh_comparison.svg",
        "cutoff_mesh_area_ratios.svg",
    ],
)
def test_generated_figure_route_serves_svg_and_rejects_other_files(client, filename):
    response = client.get("/_impeller/parametrization_figures/" + filename)
    assert response.status_code == 200
    assert response.mimetype == "image/svg+xml"
    assert b"<svg" in response.data
    assert (
        client.get("/_impeller/parametrization_figures/missing.svg").status_code == 404
    )
    assert client.get("/_impeller/parametrization_figures/README.md").status_code == 404

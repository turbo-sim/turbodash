"""Native mesh scenes preserve saved cells, units, stations and body contours."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from turbodash.apps.app_impeller import mesh_scenes as scenes, model


def section_design():
    # A quadrilateral and triangle share an edge. No quadrilateral diagonal
    # may appear when the actual saved mesh is converted to segment pairs.
    chart = np.array([[0, 0], [.5, .2], [1, .3], [1, 0], [1.5, .2]])
    mapping = SimpleNamespace(
        reference_radius=10.0, prime_chord=lambda span: 1.0,
        physical_distance_from_prime=lambda q, span: 25 * q + 8 * q**3,
    )
    section_map = SimpleNamespace(physical_distance=lambda u: .033 * u)
    geometry = SimpleNamespace(
        fingerprint="accepted", mapping=SimpleNamespace(section=lambda span: section_map),
    )
    return dict(
        xy=-10 * chart[:, ::-1],
        cells={3: np.array([[0, 1, 2, 3]]), 2: np.array([[2, 4, 3]])},
        boundaries={"blade": np.array([[0, 1], [1, 2], [2, 3], [3, 0]])},
    ), SimpleNamespace(meridional_channel=mapping, geometry=geometry), chart


@pytest.mark.parametrize("coordinate", list(scenes.COORDINATES))
def test_four_coordinates_preserve_exact_saved_edge_endpoints_and_signed_extensions(coordinate):
    section, design, chart = section_design()
    before = deepcopy(section)
    packet = scenes.profile_scene(section, design, coordinate)
    edges = np.array([[0, 1], [0, 3], [1, 2], [2, 3], [2, 4], [3, 4]])
    x = chart[:, 0]
    if coordinate in {"m", "m_normalized"}:
        x = 25 * x + 8 * x**3
        if coordinate == "m_normalized":
            x /= 33
    expected = np.column_stack((x, chart[:, 1]))
    actual = np.asarray(packet["curves"][0]["points"]).reshape(-1, 2, 2)
    assert_allclose(actual, expected[edges], atol=1e-15)
    assert packet["curves"][0]["segments"] is True
    assert packet["curves"][0]["hairline"] is True
    assert packet["meta"]["cell_edges"] == 6
    assert packet["meta"]["triangle_cells"] == 1
    assert packet["meta"]["quadrilateral_cells"] == 1
    assert packet["meta"]["section_cells"] == 2
    assert actual[..., 0].max() > (33 if coordinate == "m" else 1)
    assert packet["equalScale"] == (coordinate == "m_prime")
    assert_array_equal(section["xy"], before["xy"])
    for key in section["cells"]:
        assert_array_equal(section["cells"][key], before["cells"][key])


def test_concave_saved_blade_fill_remains_inside_actual_boundary():
    section, design, _ = section_design()
    polygon = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], dtype=float)
    section["xy"] = -10 * polygon[:, ::-1]
    section["cells"] = {2: np.array([[0, 1, 3], [1, 2, 3], [0, 3, 5], [3, 4, 5]])}
    ids = np.arange(6)
    section["boundaries"] = {"blade": np.column_stack((ids, np.roll(ids, -1)))}
    packet = scenes.profile_scene(section, design, "m_prime")
    patch = packet["patches"][0]
    vertices = np.asarray(patch["vertices"])
    triangles = vertices[np.asarray(patch["faces"])]
    a, b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    assert_allclose(.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), 3.0)
    centroids = triangles.mean(axis=1)
    assert not np.any((centroids[:, 0] > 1) & (centroids[:, 1] > 1))


@pytest.mark.parametrize("directory", [
    f"development/meshing_controls/data/{case}/new_level_{level}"
    for case in ("impulse", "reaction", "impeller") for level in range(3)
])
def test_nine_accepted_study_datasets_keep_every_triangle_and_quad_edge(directory):
    directory = Path(__file__).parents[1] / directory
    if not directory.is_dir():
        pytest.skip("Optional accepted study artifacts are not installed")
    with np.load(directory / "section.npz", allow_pickle=False) as source:
        cells = {key: source[key] for key in source.files if key.startswith("cells_")}
        expected = set()
        for values in cells.values():
            for cell in values:
                expected.update(tuple(sorted((int(a), int(b)))) for a, b in zip(cell, np.roll(cell, -1)))
        edges = scenes.cell_edges(cells)
        assert set(map(tuple, edges)) == expected


def test_saved_scenes_cache_only_artifacts_and_return_isolated_coordinate_packets(tmp_path, monkeypatch):
    from turbodash.geometry.impeller import meshing

    section, design, _ = section_design()
    calls = []
    monkeypatch.setattr(meshing, "load_section", lambda path: calls.append(path) or (section, design))
    monkeypatch.setattr(scenes, "meridional_scene", lambda *args: {"curves": [{"points": [[0, 1], [2, 3]]}]})
    for name in ("reference_mesh.npz", "reference_definition.json"):
        (tmp_path / name).write_bytes(b"saved artifact")
    (tmp_path / "mesh_configuration.json").write_text(json.dumps({"mesh": {"numerics": {}}}))
    scenes._saved_data.cache_clear()
    for coordinate in scenes.COORDINATES:
        profile, meridional = scenes.saved_scenes(tmp_path, coordinate)
        profile["curves"][0]["points"][0][0] = 9999
        meridional["curves"][0]["points"][0][0] = 9999
        again, other = scenes.saved_scenes(tmp_path, coordinate)
        assert again["curves"][0]["points"][0][0] != 9999
        assert other["curves"][0]["points"][0][0] != 9999
    assert len(calls) == 1
    assert scenes._saved_data.cache_info().maxsize == 2


def test_reference_scene_remains_available_when_meridional_projection_fails(tmp_path, monkeypatch):
    from turbodash.geometry.impeller import meshing

    section, design, _ = section_design()
    monkeypatch.setattr(meshing, "load_section", lambda path: (section, design))

    def failed_projection(*args):
        raise ValueError("Independent shroud projection failed")

    monkeypatch.setattr(scenes, "meridional_scene", failed_projection)
    for name in ("reference_mesh.npz", "reference_definition.json"):
        (tmp_path / name).write_bytes(b"saved reference")
    (tmp_path / "mesh_configuration.json").write_text(json.dumps({"mesh": {"numerics": {}}}))
    profile, meridional = scenes.saved_scenes(tmp_path)
    assert profile["meta"]["section_cells"] == 2
    assert meridional["empty"]
    assert "shroud projection" in meridional["error"]


def test_meridional_projection_uses_actual_boundary_stations_and_common_domain_interfaces():
    from turbodash.geometry.impeller.meshing import build_design
    from turbodash.meshing.turbomoc import _mesh_configuration

    config = model.default_config()
    config["numerics"].update(streamwise_points=41, spanwise_points=5, integration_points=501)
    design = build_design(config, options={
        "profile_points": 101, "span_layers": 4,
        "interspace_length_mm": 30.0, "diffuser_length_mm": 60.0,
    })
    numerics = _mesh_configuration(design.options)["mesh"]["numerics"]
    ids = np.linspace(0, len(design.curves["periodic_left"]) - 1, 7).astype(int)
    left = design.curves["periodic_left"][ids]
    right = design.curves["periodic_right"][ids]
    n = len(left)
    section = dict(
        xy=np.vstack((left, right)),
        cells={3: np.array([[i, i + 1, n + i + 1, n + i] for i in range(n - 1)])},
        boundaries={"periodic_left": np.column_stack((np.arange(n - 1), np.arange(1, n)))},
    )
    packet = scenes.meridional_scene(section, design, numerics)
    assert packet["meta"]["span_layers"] == 4
    assert packet["meta"]["streamwise_stations"] == n
    assert packet["curves"][0]["hairline"] is True
    segments = np.asarray(packet["curves"][0]["points"]).reshape(-1, 2, 2)
    assert len(segments) == 5 * (n - 1) + 4 * n
    streamwise = segments[:5 * (n - 1)].reshape(5, n - 1, 2, 2)
    middle = np.vstack((streamwise[2, :, 0], streamwise[2, -1, 1]))
    ordered = left[np.argsort(-left[:, 1])]
    prime = -ordered[:, 1] / design.meridional_channel.reference_radius
    u = design.meridional_channel.parameter_from_prime(prime, 0.5)
    expected = design.meridional_channel.meridional_points(u, 0.5)[:, ::-1]
    assert_allclose(middle, expected, atol=2e-9)
    records = {curve["name"]: curve for curve in packet["curves"]}
    for interface in design.meridional_channel.domain_interfaces():
        assert_allclose(records[interface["name"]]["points"], interface["points"], atol=0)
    assert packet["patches"][0]["name"] == "Hub and disk metal"
    metal = np.asarray(packet["patches"][0]["vertices"])
    assert metal[:, 0].min() < 0
    assert metal[:, 1].min() == 0


def test_app_and_native_mesh_scene_do_not_construct_plotly_figures(monkeypatch):
    import plotly.graph_objects as go
    from dash import dcc
    from turbodash.apps.app_impeller.app import create_app

    def unexpected(*args, **kwargs):
        raise AssertionError("Native app views must not construct Plotly figures")

    monkeypatch.setattr(go, "Figure", unexpected)
    config = model.default_config()
    config["numerics"].update(streamwise_points=41, spanwise_points=3, integration_points=501)
    app = create_app(config)
    pending = [app.layout]
    while pending:
        component = pending.pop()
        assert not isinstance(component, dcc.Graph)
        children = getattr(component, "children", None)
        pending.extend(children if isinstance(children, (list, tuple)) else [children] if children is not None else [])
    section, design, _ = section_design()
    assert scenes.profile_scene(section, design)["meta"]["section_cells"] == 2


def test_impeller_startup_does_not_import_unused_plotly_mesh_presentation():
    import os
    import subprocess
    import sys

    script = """
import sys
from turbodash.apps.app_impeller import model
from turbodash.apps.app_impeller.app import create_app
config = model.default_config()
config['numerics'].update(streamwise_points=41,spanwise_points=3,integration_points=501)
create_app(config)
assert 'turbodash.apps.shared.components.meshing' not in sys.modules
assert 'turbodash.visualization.plotly_mesh' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=Path(__file__).parents[1],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr

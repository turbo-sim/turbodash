"""Physical export coordinates stay independent of rounded-cap mesh progress."""

import csv
from copy import copy
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest

from turbodash.geometry.impeller import build_impeller, load_config
from turbodash.geometry.impeller.output import (
    _passage_data,
    export_geometry,
    plot_geometry,
)


@pytest.fixture(scope="module")
def separate_sample_grid():
    config = load_config(
        Path(__file__).parents[1]
        / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    config["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=501
    )
    geometry = copy(build_impeller(config))
    # Emulate a mesh progress interval extending beyond the physical law
    # coordinate, independently of any particular cap equation.
    geometry.u = 2 * geometry.u
    return geometry


def test_passage_endpoints_use_physical_bounds_once(separate_sample_grid):
    geometry = separate_sample_grid
    patches, diagnostics = _passage_data(geometry)
    vertices = patches["periodic_minus"].vertices.reshape(
        len(geometry.v), len(geometry.u), 3
    )
    for index, bounds in enumerate(diagnostics["conformal_bounds_by_span"]):
        actual_zr = np.column_stack(
            (
                vertices[index, [0, -1], 2],
                np.linalg.norm(vertices[index, [0, -1], :2], axis=1),
            )
        )
        expected_zr = geometry.mapping.section(float(geometry.v[index])).from_prime(
            np.asarray(bounds)
        )
        assert_allclose(actual_zr, expected_zr, atol=1e-15, rtol=0)


def test_export_distinguishes_mesh_samples_from_physical_coordinates(
    separate_sample_grid, tmp_path
):
    geometry = separate_sample_grid
    manifest = export_geometry(geometry, tmp_path, write_html=False)
    assert "sample_u" in manifest["sampling_coordinates"]["surface_grid"]
    with np.load(tmp_path / manifest["files"]["surface_arrays"]) as arrays:
        assert_allclose(arrays["u"], geometry.u, atol=0, rtol=0)
        for index, section in enumerate(geometry.sections):
            assert_allclose(
                arrays["section_prime"][index], section.prime, atol=0, rtol=0
            )
            assert_allclose(
                arrays["section_u"][index],
                section.prime / section.mapping.prime_length,
                atol=0,
                rtol=0,
            )
            assert_allclose(
                arrays["plus_chart"][index], section.plus_chart, atol=0, rtol=0
            )
    with (tmp_path / manifest["files"]["sections"]).open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    section = geometry.sections[0]
    for index, row in enumerate(rows[: len(geometry.u)]):
        assert float(row["sample_u"]) == geometry.u[index]
        assert float(row["u"]) == section.prime[index] / section.mapping.prime_length


def test_matplotlib_law_axes_use_actual_section_coordinates(separate_sample_grid):
    import matplotlib.pyplot as plt

    geometry = separate_sample_grid
    figure = plot_geometry(geometry)
    try:
        beta_axes, thickness_axes = figure.axes[2:4]
        selected = sorted({0, len(geometry.v) // 2, len(geometry.v) - 1})
        for line, index in zip(beta_axes.lines, selected):
            section = geometry.sections[index]
            expected = section.prime / section.mapping.prime_length
            assert_allclose(line.get_xdata(), expected, atol=0, rtol=0)
        for line, index in zip(thickness_axes.lines[::2], selected):
            section = geometry.sections[index]
            assert_allclose(
                line.get_xdata(),
                section.prime / section.mapping.prime_length,
                atol=0,
                rtol=0,
            )
    finally:
        plt.close(figure)


def test_offline_report_uses_physical_section_law_coordinates(
    separate_sample_grid, monkeypatch
):
    from matplotlib.figure import Figure
    from turbodash.geometry.impeller.disk import build_disk
    from turbodash.geometry.impeller.report import _diagnostic_figures

    geometry = separate_sample_grid
    captured = []
    savefig = Figure.savefig

    def capture(figure, *args, **kwargs):
        captured.append(figure)
        return savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    figures = _diagnostic_figures(geometry, build_disk(geometry))
    assert set(figures) == {"channel", "angles", "thickness", "stacking"}
    selected = sorted({0, len(geometry.v) // 2, len(geometry.v) - 1})
    for figure, stride in ((captured[1], 1), (captured[2], 2)):
        for line, index in zip(figure.axes[0].lines[::stride], selected):
            section = geometry.sections[index]
            assert_allclose(
                line.get_xdata(),
                section.prime / section.mapping.prime_length,
                atol=0,
                rtol=0,
            )

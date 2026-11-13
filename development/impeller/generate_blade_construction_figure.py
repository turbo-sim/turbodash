"""Illustrate the actual Python mapping from channel walls to a blade row."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.integrate import quad

from turbodash.geometry.impeller import build_impeller, load_config
from turbodash.visualization.matplotlib_style import set_plot_options

DEST = ROOT / "development/impeller/parametrization_figures"
PREVIEW = ROOT / "development/impeller/output/blade_construction_note"
MAIN, SPLITTER, PASSIVE = "#0072bd", "#d95319", "#606060"


def reference_config():
    config = load_config(
        ROOT / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    config["name"] = "blade_construction_figure"
    config["blade_count"] = 8
    config["meridional_family"] = "cubic_bezier"
    config["construction"].update(splitters=True, splitter_length_fraction=0.65)
    config["numerics"].update(
        streamwise_points=61, spanwise_points=7, integration_points=1001
    )
    for index, control in enumerate(config["sections"]):
        control["camberline"].update(
            family="turning", turning_location=0.4, turning_concentration=1.8
        )
        control["thickness"] = dict(
            family="naca",
            leading_edge_radius_m=0.0003,
            maximum_thickness_m=0.006 * (1 - 0.2 * index),
            maximum_thickness_location=0.32,
            trailing_edge_thickness_m=0.001,
            trailing_edge_wedge_angle_deg=8.0,
            trailing_edge_shape="rounded",
        )
    return config


def rotate(points, angle):
    result = np.array(points, copy=True)
    c, s = np.cos(angle), np.sin(angle)
    result[..., 0] = c * points[..., 0] - s * points[..., 1]
    result[..., 1] = s * points[..., 0] + c * points[..., 1]
    return result


def surface_polygons(geometry, angle=0.0):
    # The figure uses a coarse subset of evaluated vertices, not a new law.
    stream = np.unique(np.r_[np.arange(0, len(geometry.u), 8), len(geometry.u) - 1])
    span = np.unique(np.r_[np.arange(0, len(geometry.v), 2), len(geometry.v) - 1])
    polygons = []
    for side in (geometry.plus, geometry.minus):
        points = 1000 * rotate(side[np.ix_(span, stream)], angle)
        for iv in range(len(span) - 1):
            for iu in range(len(stream) - 1):
                polygons.append(
                    points[[iv, iv, iv + 1, iv + 1], [iu, iu + 1, iu + 1, iu]]
                )
    return polygons


def add_blade(ax, geometry, color, angle=0.0, alpha=0.8):
    ax.add_collection3d(
        Poly3DCollection(
            surface_polygons(geometry, angle),
            facecolor=color,
            edgecolor="none",
            alpha=alpha,
            zsort="average",
        )
    )
    for edge in (geometry.camber[:, 0], geometry.camber[:, -1]):
        points = 1000 * rotate(edge, angle)
        ax.plot(*points.T, color=color, linewidth=1.0)


def set_3d_axes(ax, points):
    bounds = np.array([points.min(axis=0), points.max(axis=0)]) * 1000
    center = bounds.mean(axis=0)
    extent = np.maximum(np.ptp(bounds, axis=0), 1.0)
    for set_limit, mid, width in zip(
        (ax.set_xlim, ax.set_ylim, ax.set_zlim), center, extent
    ):
        set_limit(mid - 0.55 * width, mid + 0.55 * width)
    ax.set_box_aspect(extent)
    ax.set_xlabel("Cartesian X [mm]", labelpad=6)
    ax.set_ylabel("Cartesian Y [mm]", labelpad=6)
    ax.set_zlabel("Axial position [mm]", labelpad=7)
    ax.view_init(elev=28, azim=-58)
    ax.tick_params(labelsize=8, pad=0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 1))
        axis.set_major_locator(MaxNLocator(nbins=3))


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    geometry = build_impeller(reference_config())
    span = 0.5
    section = geometry.section(span)
    splitter = geometry.splitter.section(span)
    set_plot_options(fontsize=10, linewidth=1.5, minor_ticks=False)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "text.color": "black",
            "axes.labelcolor": "black",
            "svg.fonttype": "none",
            "svg.hashsalt": "turbodash-blade-construction-v1",
            "savefig.facecolor": "white",
        }
    )
    fig = plt.figure(figsize=(12.3, 9.2), layout="constrained")
    ax = fig.add_subplot(2, 2, 1)
    samples = np.linspace(0, 1, 301)
    for v, color, label in ((0, MAIN, "Hub wall"), (1, SPLITTER, "Shroud wall")):
        zr = 1000 * geometry.channel.point(samples, v)
        ax.plot(*zr.T, color=color, label=label, linewidth=2)
    for v in np.linspace(0, 1, 7)[1:-1]:
        zr = 1000 * geometry.mapping.point(samples, v)
        ax.plot(*zr.T, color=PASSIVE, alpha=0.25, linewidth=0.8)
    zr = 1000 * geometry.mapping.point(samples, span)
    ax.plot(*zr.T, color=PASSIVE, linestyle="--", label="Selected span: 0.5")
    for value in (0, 1):
        edge = 1000 * geometry.mapping.point(value, np.linspace(0, 1, 51))
        ax.plot(*edge.T, color="#32946a", linewidth=1.2)
    start = 1000 * splitter.mapping.point(0)
    ax.plot(*start, marker="o", markersize=5, markerfacecolor="white", color=SPLITTER)
    ax.set(xlabel="Axial position [mm]", ylabel="Radius [mm]")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("A   Meridional channel and span curves", loc="left")
    ax.legend(loc="upper left", frameon=False)

    ax = fig.add_subplot(2, 2, 2)
    for selected, color, label in (
        (section, MAIN, "Main section"),
        (splitter, SPLITTER, "Splitter section"),
    ):
        shift = getattr(selected.mapping, "main_prime_start", 0.0)
        outline = np.vstack(
            (selected.plus_chart, selected.minus_chart[-2::-1], selected.plus_chart[:1])
        )
        ax.plot(
            outline[:, 0] + shift,
            outline[:, 1],
            color=color,
            linewidth=1.8,
            label=label,
        )
        ax.plot(
            selected.prime + shift,
            selected.theta,
            color=color,
            linestyle="--",
            linewidth=0.9,
        )
    ax.set(
        xlabel="Conformal distance [dimensionless]",
        ylabel="Angular position [rad]",
    )
    ax.set_title("B   Angle integration and thickness offsets", loc="left")
    ax.legend(frameon=False)

    ax = fig.add_subplot(2, 2, 3, projection="3d")
    add_blade(ax, geometry, MAIN)
    add_blade(ax, geometry.splitter, SPLITTER)
    set_3d_axes(
        ax,
        np.concatenate(
            (geometry.plus.reshape(-1, 3), geometry.splitter.plus.reshape(-1, 3))
        ),
    )
    ax.set_title("C   One main blade and its splitter", loc="left", pad=10)

    ax = fig.add_subplot(2, 2, 4, projection="3d")
    row_points = []
    for index in range(geometry.blade_count):
        angle = 2 * np.pi * index / geometry.blade_count
        add_blade(ax, geometry, MAIN, angle, alpha=0.85)
        add_blade(ax, geometry.splitter, SPLITTER, angle, alpha=0.85)
        row_points.extend(
            (
                rotate(geometry.plus.reshape(-1, 3), angle),
                rotate(geometry.splitter.plus.reshape(-1, 3), angle),
            )
        )
    set_3d_axes(ax, np.concatenate(row_points))
    ax.set_title(
        "D   Periodic row: eight main blades and eight splitters", loc="left", pad=10
    )
    fig.savefig(
        DEST / "blade_construction.svg",
        metadata={"Date": None},
        bbox_inches="tight",
        pad_inches=0.15,
    )
    svg = DEST / "blade_construction.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )
    fig.savefig(
        PREVIEW / "blade_construction.png", dpi=170, bbox_inches="tight", pad_inches=0.15
    )
    plt.close(fig)

    parent_map = section.mapping
    split_map = splitter.mapping
    remaining = quad(
        lambda u: np.linalg.norm(parent_map.derivative(u)),
        split_map.main_u_start,
        1.0,
        epsabs=1e-10,
    )[0]
    checks = dict(
        selected_span=span,
        main_meridional_length_m=parent_map.length_m,
        splitter_meridional_length_m=split_map.length_m,
        splitter_fraction_from_independent_quadrature=remaining / parent_map.length_m,
        target_splitter_fraction=0.65,
        trailing_azimuth_difference_rad=float(splitter.theta[-1] - section.theta[-1]),
        target_half_pitch_rad=float(np.pi / geometry.blade_count),
        maximum_source_normal_thickness_relative_error=geometry.diagnostics[
            "maximum_relative_thickness_error"
        ],
        main_blade_count=geometry.blade_count,
        splitter_count=geometry.blade_count,
        visible_surface_polygons_are_subsets_of_evaluated_vertices=True,
    )
    assert abs(checks["splitter_fraction_from_independent_quadrature"] - 0.65) < 2e-6
    assert (
        abs(checks["trailing_azimuth_difference_rad"] - checks["target_half_pitch_rad"])
        < 1e-12
    )
    record = {
        "config": geometry.config,
        "fingerprint": geometry.fingerprint,
        "verification": checks,
    }
    (DEST / "blade_construction_reference_inputs_and_verification.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()

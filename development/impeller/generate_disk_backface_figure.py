"""Generate backface engineering figures from the authoritative Python profile."""

from copy import deepcopy
import json
from math import comb
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from turbodash.apps.app_impeller.model import default_config
from turbodash.geometry.impeller import build_impeller
from turbodash.geometry.impeller.backface import backface_scene
from turbodash.geometry.impeller.disk import build_disk
from turbodash.visualization.matplotlib_style import set_plot_options

DEST = ROOT / "development/impeller/parametrization_figures"
PREVIEW = ROOT / "development/impeller/output/disk_backface_note"
HUB, SHROUD, PURPLE, GOLD = "#0072bd", "#d95319", "#7e2f8e", "#a97615"


def reference_config():
    config = default_config()
    config["name"] = "disk_backface_figure"
    config["numerics"].update(
        streamwise_points=61, spanwise_points=5, integration_points=1001
    )
    diameter = 2 * config["dimensions"]["outlet_radius"]
    config["disk"].update(
        back_thickness_m=0.015 * diameter,
        backface_center_depth_m=0.055 * diameter,
        backface_transition_radius_m=0.25 * diameter,
    )
    return config


def curve_coordinates(scene, reference, outer_radius):
    points = np.asarray(scene["backface_profile_zr_m"])
    return 1000 * (points[:, 0] - reference), points[:, 1] / outer_radius


def normalized_axes(ax, title):
    ax.set_title(title, loc="left", pad=11)
    ax.set_xlabel("Backface axial extension [mm]")
    ax.set_ylabel("Normalized radius")
    ax.set_ylim(-0.04, 1.07)
    ax.grid(True, alpha=0.35)
    ax.set_axisbelow(True)


def engineering_handle(
    ax, point, label, direction, color=PURPLE, offset=(8, 8), ha="left"
):
    x, y = point
    dx, dy = direction
    ax.annotate(
        "",
        (x + dx, y + dy),
        (x - dx, y - dy),
        arrowprops=dict(arrowstyle="<->", color=color, lw=1.2, mutation_scale=10),
    )
    ax.plot(x, y, "o", ms=7.5, mfc="white", mec=color, mew=1.8, zorder=6)
    ax.annotate(
        label,
        (x, y),
        xytext=offset,
        textcoords="offset points",
        color=color,
        ha=ha,
        va="bottom",
        fontsize=10,
    )


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    set_plot_options(fontsize=12, grid=True, minor_ticks=False, linewidth=1.8)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
            "svg.fonttype": "none",
            "svg.hashsalt": "turbodash-disk-backface-v1",
            "axes.labelcolor": "black",
            "text.color": "black",
            "xtick.color": "black",
            "ytick.color": "black",
        }
    )
    config = reference_config()
    geometry = build_impeller(config)
    disk = build_disk(
        geometry,
        stream_samples=161,
        angular_samples=24,
        nose_samples=161,
        include_root_stations=False,
        validate_geometry=False,
    )
    context = disk.metadata["backface_context"]
    scene = backface_scene(config["disk"], context, samples=1001)
    reference = scene["backface_reference_z_m"]
    outer = context["outer_radius_m"]
    bore = context["bore_radius_m"]
    rim = scene["back_thickness_m"]
    centre = scene["backface_center_depth_m"]
    transition = scene["backface_transition_radius_m"]
    controls = np.asarray(scene["backface_control_points_zr_m"])
    t = np.linspace(0, 1, 1001)
    basis = np.column_stack([comb(5, i) * t**i * (1 - t) ** (5 - i) for i in range(6)])
    independent = basis @ controls
    authoritative = np.asarray(scene["backface_profile_zr_m"])[1:]
    coefficient_error = float(np.max(np.abs(independent - authoritative)))
    np.testing.assert_allclose(independent, authoritative, atol=2e-16, rtol=0)
    first, second = 5 * np.diff(controls, axis=0), 20 * np.diff(controls, n=2, axis=0)
    np.testing.assert_array_equal(first[[0, -1], 0], 0)
    np.testing.assert_array_equal(second[[0, -1], 0], 0)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.2), layout="constrained")
    a, b, c, d = axes.flat

    profile = np.asarray(scene["profile_zr_m"])
    front = np.asarray(context["front_boundary_zr_m"])
    a.fill(profile[:, 0] * 1000, profile[:, 1] * 1000, color="#b7bec4", alpha=0.43)
    a.plot(
        front[:, 0] * 1000, front[:, 1] * 1000, color=HUB, label="Nose and hub front"
    )
    shroud = geometry.channel.shroud.point(np.linspace(0, 1, 201))
    a.plot(
        shroud[:, 0] * 1000, shroud[:, 1] * 1000, color=SHROUD, label="Shroud reference"
    )
    back = np.asarray(scene["backface_profile_zr_m"])
    a.plot(
        back[:, 0] * 1000,
        back[:, 1] * 1000,
        color=PURPLE,
        lw=2.6,
        label="Shaped backface",
    )
    flat_context = dict(context, legacy_reference_z_m=reference)
    flat = backface_scene({"back_thickness_m": rim}, flat_context)
    flat_points = np.asarray(flat["backface_profile_zr_m"])
    a.plot(
        flat_points[:, 0] * 1000,
        flat_points[:, 1] * 1000,
        "--",
        color="#777777",
        lw=1.1,
        label="Flat backface at rim plane",
    )
    a.set_title("A  Disk meridional section", loc="left", pad=11)
    a.set_xlabel("Axial position [mm]")
    a.set_ylabel("Radius [mm]")
    a.set_aspect("equal", adjustable="box")
    a.legend(loc="upper left", frameon=False, fontsize=9)
    a.grid(True, alpha=0.35)
    a.set_axisbelow(True)

    bx, by = curve_coordinates(scene, reference, outer)
    b.plot(bx, by, color=PURPLE, lw=2.4)
    b.plot(
        1000 * (controls[:, 0] - reference),
        controls[:, 1] / outer,
        ":o",
        color=PURPLE,
        alpha=0.5,
        ms=3.5,
        lw=1.1,
    )
    engineering_handle(b, (rim * 1000, 1), "Rim thickness", (1.7, 0), offset=(11, -22))
    engineering_handle(
        b,
        (centre * 1000, bore / outer),
        "Central extension",
        (1.7, 0),
        offset=(-9, 10),
        ha="right",
    )
    engineering_handle(
        b,
        (rim * 1000, transition / outer),
        "Transition radius",
        (0, 0.07),
        offset=(11, 7),
    )
    normalized_axes(b, "B  Derived coefficients and three controls")
    b.set_xlim(0, 1.2 * max(centre, rim) * 1000)

    variants = (
        ("Reference", {}, PURPLE, "-"),
        ("Smaller rim thickness", {"back_thickness_m": 0.6 * rim}, HUB, "--"),
        (
            "Larger central extension",
            {"backface_center_depth_m": 1.3 * centre},
            SHROUD,
            "-.",
        ),
    )
    variation_inputs, front_checks = [], []
    for label, change, color, style in variants:
        settings = deepcopy(config["disk"])
        settings.update(change)
        evaluated = backface_scene(settings, context, samples=501)
        front_checks.append(
            np.array_equal(np.asarray(evaluated["profile_zr_m"])[: len(front)], front)
        )
        c.plot(
            *curve_coordinates(evaluated, reference, outer),
            color=color,
            ls=style,
            label=label,
        )
        variation_inputs.append(dict(label=label, settings=settings))
    normalized_axes(c, "C  Independent rim and central dimensions")
    c.legend(loc="upper right", frameon=False, fontsize=9)

    for fraction, color in ((0.3, HUB), (0.5, PURPLE), (0.7, SHROUD)):
        settings = deepcopy(config["disk"])
        settings["backface_transition_radius_m"] = fraction * outer
        evaluated = backface_scene(settings, context, samples=501)
        front_checks.append(
            np.array_equal(np.asarray(evaluated["profile_zr_m"])[: len(front)], front)
        )
        d.plot(
            *curve_coordinates(evaluated, reference, outer),
            color=color,
            label=f"Transition radius: {fraction:.1f} of rim radius",
        )
        variation_inputs.append(
            dict(label=f"transition_radius_{fraction}", settings=settings)
        )
    normalized_axes(d, "D  Radial extent of the curved transition")
    d.legend(loc="upper right", frameon=False, fontsize=9)

    assert all(front_checks)
    svg = DEST / "disk_backface.svg"
    png = PREVIEW / "disk_backface.png"
    fig.savefig(svg, bbox_inches="tight")
    svg.write_text(
        "\n".join(
            line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()
        )
        + "\n",
        encoding="utf-8",
    )
    fig.savefig(png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    record = {
        "generator": "development/impeller/generate_disk_backface_figure.py",
        "reference_config": geometry.config,
        "backface_context": context,
        "reference_dimensions_m": {
            "rim_thickness": rim,
            "central_extension": centre,
            "transition_radius": transition,
            "outer_radius": outer,
            "inner_radius": bore,
            "reference_axial_position": reference,
        },
        "derived_bezier_coefficients_zr_m": controls.tolist(),
        "checks": {
            "maximum_independent_bernstein_error_m": coefficient_error,
            "axial_first_derivative_at_ends_m": first[[0, -1], 0].tolist(),
            "axial_second_derivative_at_ends_m": second[[0, -1], 0].tolist(),
            "front_boundary_unchanged_in_variations": bool(all(front_checks)),
        },
        "variation_inputs": variation_inputs,
        "textbook_basis": {
            "chapter_doi": "10.1017/9781108241663.021",
            "section": "19.10.2",
            "figure": "19.13",
            "printed_pages": [673, 674, 675],
            "implementation": "Custom three-input C2 quintic; not a textbook stress solution",
        },
    }
    (DEST / "disk_backface_reference_inputs_and_verification.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(record["checks"], indent=2))
    print(f"SVG: {svg}\nPNG: {png}")


if __name__ == "__main__":
    main()

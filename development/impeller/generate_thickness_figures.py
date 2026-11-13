"""Generate thickness-note figures from the authoritative Python evaluators."""

from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from turbodash.geometry.blade_parametrization.thickness_models import (
    full_thickness,
    leading_edge_radius,
    rounded_edge_data,
    thickness_curve,
)
from turbodash.geometry.impeller import build_impeller, load_config
from turbodash.geometry.impeller.geometry import thickness_context

DEST = ROOT / "development/impeller/parametrization_figures"
PREVIEW = ROOT / "development/impeller/output/thickness_note"
LENGTH = METRIC = 0.2
MAXIMUM, LOCATION, RADIUS, TRAILING = 0.006, 0.3, 0.0002, 0.001
BASE = dict(
    maximum_thickness_m=MAXIMUM,
    maximum_thickness_location=LOCATION,
    leading_edge_thickness_m=0.002,
    trailing_edge_thickness_m=TRAILING,
    leading_edge_fraction=0.08,
    trailing_edge_fraction=0.08,
    leading_edge_rounding_exponent=3.0,
    trailing_edge_rounding_exponent=3.0,
    shape_exponent=2.0,
    leading_edge_fullness=0.0,
    trailing_edge_fullness=0.0,
)
SPECS = {
    "denton": dict(BASE, family="denton"),
    "naca_cut_off": dict(
        BASE,
        family="naca",
        leading_edge_radius_m=RADIUS,
        trailing_edge_wedge_angle_deg=6.0,
        trailing_edge_shape="cut_off",
    ),
    "naca_rounded": dict(
        BASE,
        family="naca",
        leading_edge_radius_m=RADIUS,
        trailing_edge_wedge_angle_deg=6.0,
        trailing_edge_shape="rounded",
    ),
}
COLORS = {"denton": "#0072bd", "naca_cut_off": "#d95319", "naca_rounded": "#7e2f8e"}
LABELS = {
    "denton": "Modified Denton",
    "naca_cut_off": "Modified NACA: cut-off",
    "naca_rounded": "Modified NACA: rounded",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "text.color": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.edgecolor": "black",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "grid.color": "#cccccc",
        "grid.linewidth": 0.6,
        "svg.fonttype": "none",
        "svg.hashsalt": "turbodash-thickness-note-v2",
        "savefig.facecolor": "white",
    }
)


def save(figure, name):
    DEST.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    path = DEST / f"{name}.svg"
    figure.savefig(
        path,
        metadata={
            "Date": None,
            "Creator": "Turbodash Python thickness laws / Matplotlib",
        },
    )
    path.write_text(
        "\n".join(
            line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()
        )
        + "\n",
        encoding="utf-8",
    )
    figure.savefig(PREVIEW / f"{name}.png", dpi=160)
    plt.close(figure)


def comparison():
    figure, axes = plt.subplots(
        1, 2, figsize=(12.0, 4.8), gridspec_kw={"width_ratios": [1.6, 1]}
    )
    report = {}
    for key, parameters in SPECS.items():
        curve = thickness_curve(
            parameters,
            5001,
            length_m=LENGTH,
            leading_metric_m=METRIC,
            trailing_metric_m=METRIC,
        )
        u, values = curve.T
        for axis in axes:
            axis.plot(
                u,
                1000 * values,
                lw=1.8 if key == "naca_cut_off" else 2.3,
                ls="--" if key == "naca_cut_off" else "-",
                zorder=4 if key == "naca_cut_off" else 3,
                color=COLORS[key],
                label=LABELS[key],
            )
        data = dict(
            inputs=parameters,
            final_tip_thickness_m=float(values[-1]),
            body_endpoint_thickness_m=float(
                full_thickness(1.0, parameters, LENGTH, METRIC, METRIC)
            ),
            sampled_maximum_thickness_m=float(values.max()),
            leading_radius_m=float(
                leading_edge_radius(parameters, LENGTH, METRIC, METRIC)
            ),
        )
        if key == "naca_rounded":
            cap = rounded_edge_data(parameters, LENGTH, METRIC, METRIC)
            j = cap["junction_location"]
            thickness = float(full_thickness(j, parameters, LENGTH, METRIC, METRIC))
            assert np.isclose(thickness, TRAILING, atol=1e-14)
            axes[1].scatter(
                [j],
                [1000 * thickness],
                s=35,
                facecolors="white",
                edgecolors=COLORS[key],
                zorder=4,
            )
            axes[1].annotate(
                "Body/circle connection: 1 mm",
                (j, 1000 * thickness),
                xytext=(0.08, 0.2),
                textcoords="axes fraction",
                arrowprops={"arrowstyle": "->", "color": COLORS[key]},
                color=COLORS[key],
                fontsize=9,
            )
            data["rounded_cap"] = cap
            assert values[-1] == 0
        elif key == "naca_cut_off":
            assert values[-1] == TRAILING
        else:
            assert values[0] == values[-1] == 0
        report[key] = data
    for axis in axes:
        axis.set_xlabel("Normalized conformal distance")
        axis.set_ylabel("Full normal thickness [mm]")
        axis.grid(True)
    axes[0].set(
        title="Two thickness laws and NACA edge options",
        xlim=(-0.01, 1.01),
        ylim=(-0.1, 6.6),
    )
    axes[0].legend(loc="lower center", frameon=False)
    axes[1].set(
        title="Trailing-edge thickness detail", xlim=(0.975, 1.003), ylim=(-0.04, 1.65)
    )
    figure.tight_layout(pad=1.8)
    save(figure, "thickness_families")
    return report


def actual_trailing_edges():
    source = load_config(
        ROOT / "development/impeller/examples/reversible_impeller_zero_rake.yaml"
    )
    source["meridional_family"] = "cubic_bezier"
    source["numerics"].update(
        streamwise_points=601, spanwise_points=3, integration_points=2001
    )
    figure, axes = plt.subplots(1, 3, figsize=(12.8, 5.0))
    report = {}
    visible_curves = []
    for axis, (key, parameters) in zip(axes, SPECS.items()):
        config = deepcopy(source)
        for section in config["sections"]:
            section["thickness"].update(parameters)
        geometry = build_impeller(config)
        section = geometry.sections[0]
        body_end = np.flatnonzero(section.sample_u == 1.0)[0]
        center = np.array([section.mapping.prime_length, section.theta[body_end]])
        scale = 1000 * section.mapping.from_prime(section.mapping.prime_length)[1]
        sides = [
            (np.asarray(section.plus_chart) - center) * scale,
            (np.asarray(section.minus_chart) - center) * scale,
        ]
        for side in sides:
            axis.plot(side[:, 0], side[:, 1], color=COLORS[key], lw=2.0)
        if key == "naca_cut_off":
            axis.plot(
                [sides[0][-1, 0], sides[1][-1, 0]],
                [sides[0][-1, 1], sides[1][-1, 1]],
                lw=2.5,
                color=COLORS[key],
            )
        extent = max(1.6, 2.0 * 1000 * TRAILING)
        visible = np.concatenate([side[side[:, 0] >= -extent] for side in sides])
        visible_curves.append(visible)
        ylow, yhigh = visible[:, 1].min(), visible[:, 1].max()
        padding = 0.15 * max(yhigh - ylow, 1.0)
        axis.set(
            title=LABELS[key],
            xlabel="Local conformal displacement [mm]",
            ylabel="Local circumferential displacement [mm]",
            xlim=(-extent, 0.3 * extent),
            ylim=(ylow - padding, yhigh + padding),
            aspect="equal",
        )
        axis.axvline(0, color="#888888", lw=0.8, ls=":")
        axis.grid(True)
        context = thickness_context(section.mapping, section.parameters)
        report[key] = dict(
            inputs=section.parameters["thickness"],
            final_endpoints_mprime_theta=[
                section.plus_chart[-1].tolist(),
                section.minus_chart[-1].tolist(),
            ],
            sample_count=len(section.u),
            trailing_normal_input_m=TRAILING,
        )
        if key == "naca_rounded":
            cap = rounded_edge_data(parameters, **context)
            report[key]["rounded_cap"] = cap
            tangent = np.array(
                [np.cos(section.beta[body_end]), np.sin(section.beta[body_end])]
            )
            circle_center = (
                -1000 * cap["radius_m"] * np.sin(cap["half_wedge_angle_rad"]) * tangent
            )
            cap_points = np.vstack([side[body_end:] for side in sides])
            circle_error = np.max(
                np.abs(
                    np.linalg.norm(cap_points - circle_center, axis=1)
                    - 1000 * abs(cap["radius_m"])
                )
            )
            assert circle_error < 1e-10
            report[key]["maximum_circle_radius_error_mm"] = float(circle_error)
            axis.scatter(*circle_center, s=18, marker="+", color=COLORS[key], zorder=5)
    visible = np.concatenate(visible_curves)
    low, high = visible[:, 1].min(), visible[:, 1].max()
    margin = 0.15 * (high - low)
    for axis in axes:
        axis.set_ylim(low - margin, high + margin)
    figure.suptitle("Actual profiles on the curved impeller hub", fontsize=15)
    figure.tight_layout(pad=1.4)
    save(figure, "thickness_trailing_edges")
    return report


def main():
    report = dict(
        length_m=LENGTH,
        endpoint_camber_metric_m=METRIC,
        families=comparison(),
        curved_impeller_trailing_edges=actual_trailing_edges(),
    )
    (DEST / "thickness_reference_inputs_and_verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print("Generated and verified the two-law thickness figures.")


if __name__ == "__main__":
    main()

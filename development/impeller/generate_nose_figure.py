"""Generate an exact-code quintic nose and G2-continuation figure."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_simpson

from generate_parametrization_figures import HUB, INK, MUTED, PURPLE, SHROUD
from turbodash.geometry.impeller import build_impeller, load_config
from turbodash.geometry.impeller.disk import build_disk
from turbodash.geometry.impeller.nose import (
    bezier_points,
    hub_continuation,
    nose_profile,
)

DEST = ROOT / "development/impeller/parametrization_figures"
PREVIEW = ROOT / "development/impeller/output/standalone_note"
GREEN = "#42836d"
U = np.linspace(0.0, 1.0, 1001)
LENGTH, TIP_RADIUS = 0.090, 0.280
REFERENCE = ROOT / "development/impeller/examples/reversible_impeller_zero_rake.yaml"


def curvature(first, second):
    return (
        first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
    ) / np.linalg.norm(first, axis=-1) ** 3


def samples(controls):
    point = bezier_points(controls, U)
    first = bezier_points(controls, U, order=1)
    second = bezier_points(controls, U, order=2)
    distance = cumulative_simpson(np.linalg.norm(first, axis=-1), x=U, initial=0.0)
    return point, first, second, distance, curvature(first, second)


def style(ax, title, equal=True):
    ax.set_title(title, loc="left", pad=12)
    ax.set_xlabel("Axial coordinate z [mm]")
    ax.set_ylabel("Radius r [mm]")
    ax.grid(True)
    ax.set_axisbelow(True)
    if equal:
        ax.set_aspect("equal", adjustable="box")


def label(ax, point, text, offset=(5, 7), color=INK, size=9):
    ax.annotate(
        text,
        point * 1000,
        xytext=offset,
        textcoords="offset points",
        fontsize=size,
        color=color,
        annotation_clip=False,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.4},
    )


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"svg.fonttype": "none", "svg.hashsalt": "turbodash-nose-g2-v1"}
    )
    config = load_config(REFERENCE)
    config["meridional_family"] = "cubic_bezier"
    config["disk"].update(
        nose_length_m=LENGTH, nose_tip_radius_m=TIP_RADIUS, bore_radius_m=0.0
    )
    geometry = build_impeller(config)
    disk = build_disk(
        geometry, stream_samples=101, angular_samples=16, nose_samples=1001,
        include_root_stations=False,
    )
    hub = geometry.channel.hub
    inlet = hub.start.copy()
    tangent = hub.derivative(0.0)
    tangent /= np.linalg.norm(tangent)
    hub_curvature = float(curvature(hub.derivative(0.0), hub.derivative(0.0, order=2)))
    join = np.asarray(disk.metadata["nose_join_point_zr_m"])
    extent = float(disk.metadata["hub_continuation_length_m"])
    join_curvature = float(disk.metadata["nose_join_curvature_per_m"])
    bridge, bridge_controls = hub_continuation(
        join, inlet, tangent, hub_curvature, samples=1001
    )
    nose, controls, metadata = nose_profile(
        join, tangent, join_curvature, LENGTH, TIP_RADIUS, samples=1001
    )
    assert np.array_equal(nose, disk.nose_profile_zr)
    tip = controls[0]
    nose_state, bridge_state = samples(controls), samples(bridge_controls)
    hub_u = np.linspace(0, 0.35, 1001)
    hub_points = hub.point(hub_u)
    hub_first, hub_second = hub.derivative(hub_u), hub.derivative(hub_u, order=2)
    hub_distance = cumulative_simpson(
        np.linalg.norm(hub_first, axis=-1), x=hub_u, initial=0.0
    )
    hub_kappa = curvature(hub_first, hub_second)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))
    fig.subplots_adjust(
        left=0.07, right=0.98, bottom=0.12, top=0.9, wspace=0.24, hspace=0.28
    )
    fig.suptitle(
        "Quintic nose: length, tip radius, and curvature-continuous attachment",
        x=0.07,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    ax = axes[0, 0]
    style(ax, "Two nose inputs; six derived Bezier coefficients")
    ax.plot(*nose.T * 1000, color=PURPLE, lw=2.2, label="Quintic nose")
    ax.plot(*bridge.T * 1000, color=GREEN, lw=2, label="G2 hub continuation")
    ax.plot(*hub_points.T * 1000, color=HUB, lw=2.2, label="Actual cubic hub")
    ax.plot(*controls.T * 1000, color=PURPLE, lw=1, ls=(0, (1, 3)), alpha=0.65)
    for i, point in enumerate(controls):
        editable = i in (0, 1)
        ax.scatter(
            *(point * 1000),
            s=28 if editable else 19,
            facecolor="white" if editable else PURPLE,
            edgecolor=PURPLE,
            zorder=5,
        )
        offsets = {
            0: (-17, -12),
            1: (-17, 0),
            2: (4, -13),
            3: (-8, 8),
            4: (-4, 14),
            5: (5, 7),
        }
        label(ax, point, rf"$N_{i}$", offsets[i], PURPLE, size=8)
    label(ax, inlet, "$A_h$", (5, -13), HUB, size=9)
    centre = tip + np.array([TIP_RADIUS, 0])
    angle = np.linspace(0, min(0.3, 0.55 * join[1] / TIP_RADIUS), 81)
    circle = centre + TIP_RADIUS * np.column_stack((-np.cos(angle), np.sin(angle)))
    ax.plot(*circle.T * 1000, color=MUTED, ls=":", lw=1,
            label="Local tip osculating circle")
    ax.annotate(
        "", xy=(1000 * join[0], -8), xytext=(1000 * tip[0], -8),
        arrowprops={"arrowstyle": "<->", "color": MUTED, "lw": 1},
    )
    ax.text(500 * (join[0] + tip[0]), -6, f"L = {LENGTH*1000:.0f} mm",
            ha="center", color=MUTED, fontsize=9)
    ax.text(0.97, 0.04, rf"$\rho = {TIP_RADIUS*1000:.0f}$ mm",
            ha="right", transform=ax.transAxes, color=MUTED, fontsize=9)
    ax.set_xlim(-115, 65)
    ax.set_ylim(-15, 165)
    ax.legend(loc="upper left", frameon=False, fontsize=8.2)

    ax = axes[0, 1]
    style(ax, "Curvature is continuous at both joins", equal=False)
    n_length = nose_state[3][-1]
    b_length = bridge_state[3][-1]
    for x, y, color, text in [
        (nose_state[3], nose_state[4], PURPLE, "Nose"),
        (n_length + bridge_state[3], bridge_state[4], GREEN, "Continuation"),
        (n_length + b_length + hub_distance, hub_kappa, HUB, "Hub"),
    ]:
        ax.plot(x * 1000, y, color=color, lw=2, label=text)
    ax.axvline(n_length * 1000, color=MUTED, lw=0.9, ls=":")
    ax.text(n_length * 1000, 31, "Nose / hub joins",
            ha="center", va="bottom", color=MUTED, fontsize=8)
    ax.set_xlabel("Physical arclength from the nose tip [mm]")
    ax.set_ylabel("Signed meridional curvature [1/m]")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlim(0, 1000 * (n_length + b_length + hub_distance[-1]))
    ax.set_ylim(-20, 35)
    ax.legend(loc="upper left", frameon=False)
    # The actual blade-root continuation can be extremely short. Its own
    # normalized parameter reveals both exact joins without exaggerating its length.
    inset = ax.inset_axes([0.74, 0.10, 0.23, 0.30])
    inset.plot(U, bridge_state[4], color=GREEN, lw=1.5)
    inset.scatter([0, 1], bridge_state[4][[0, -1]], s=15, color=GREEN, zorder=3)
    inset.axhline(0, color=MUTED, lw=0.5)
    inset.set_title("Continuation", fontsize=8, loc="left")
    inset.set_xlabel("Local u", fontsize=7)
    inset.set_xticks([0, 0.5, 1])
    inset.set_yticks([-10, 0, 20])
    inset.set_ylabel("Curvature [1/m]", fontsize=7)
    inset.tick_params(labelsize=7)
    inset.grid(True)

    length_cases = [(0.060, SHROUD, "--"), (LENGTH, PURPLE, "-"), (0.120, HUB, "-.")]
    ax = axes[1, 0]
    style(ax, "Length changes with tip radius fixed")
    for length, color, ls in length_cases:
        curve, _, _ = nose_profile(join, tangent, join_curvature, length, TIP_RADIUS, samples=1001)
        ax.plot(
            *curve.T * 1000, color=color, lw=2, ls=ls, label=f"L = {length*1000:.0f} mm"
        )
        ax.scatter(
            *(curve[0] * 1000), s=23, facecolor="white", edgecolor=color, zorder=5
        )
    ax.plot(*bridge.T * 1000, color=GREEN, lw=1.6)
    ax.plot(*hub_points[:260].T * 1000, color=MUTED, lw=1.4)
    ax.set_xlim(-135, 10)
    ax.set_ylim(-5, 140)
    ax.legend(loc="upper left", frameon=False)
    ax.text(
        0.98,
        0.03,
        f"Tip radius = {TIP_RADIUS*1000:.0f} mm",
        ha="right",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=9,
    )

    radius_cases = [(0.140, SHROUD, "--"), (TIP_RADIUS, PURPLE, "-"), (2.240, HUB, "-.")]
    ax = axes[1, 1]
    style(ax, "Roundness remains editable beyond the hub radius")
    radius_checks = []
    for rho, color, ls in radius_cases:
        curve, cp, _ = nose_profile(join, tangent, join_curvature, LENGTH, rho, samples=1001)
        ax.plot(
            *curve.T * 1000,
            color=color,
            lw=2,
            ls=ls,
            label=f"Tip radius = {rho*1000:.0f} mm",
        )
        _, first, second, _, kap = samples(cp)
        radius_checks.append(
            {"input_radius_m": rho, "computed_radius_m": float(-1 / kap[0])}
        )
    ax.plot(*bridge.T * 1000, color=GREEN, lw=1.6)
    ax.plot(*hub_points[:260].T * 1000, color=MUTED, lw=1.4)
    ax.set_xlim(-115, 30)
    ax.set_ylim(-5, 140)
    ax.legend(loc="upper right", frameon=False)
    ax.text(
        0.98,
        0.03,
        f"Nose length = {LENGTH*1000:.0f} mm",
        ha="right",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=9,
    )
    fig.text(
        0.07,
        0.062,
        f"Actual default-example hub: inlet radius {inlet[1]*1000:.3f} mm; upstream blade-root extent {extent*1000:.4f} mm. Nose defaults: L = 90 mm, rho = 280 mm.",
        fontsize=9,
        color=MUTED,
    )
    fig.text(
        0.07,
        0.039,
        "Only length and tip radius are independent inputs. The radial handle has no upper bound; all six coefficients preserve the specified endpoint curvatures.",
        fontsize=9,
        color=MUTED,
    )
    path = DEST / "nose.svg"
    fig.savefig(
        path,
        metadata={
            "Date": None,
            "Creator": "Turbodash exact nose geometry / Matplotlib",
        },
    )
    path.write_text(
        "\n".join(
            line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()
        )
        + "\n",
        encoding="utf-8",
    )
    fig.savefig(PREVIEW / "nose.png", dpi=170)
    plt.close(fig)

    def unit(value):
        return value / np.linalg.norm(value)

    def endpoint(cp, u):
        d1 = bezier_points(cp, np.asarray(u), order=1)
        d2 = bezier_points(cp, np.asarray(u), order=2)
        return unit(d1), float(curvature(d1, d2))

    tip_t, tip_k = endpoint(controls, 0)
    nose_t, nose_k = endpoint(controls, 1)
    bridge_t0, bridge_k0 = endpoint(bridge_controls, 0)
    bridge_t1, bridge_k1 = endpoint(bridge_controls, 1)
    assert np.allclose(tip_t, [0, 1], rtol=0, atol=1e-14)
    assert abs(tip_k + 1 / TIP_RADIUS) < 1e-11
    assert np.linalg.norm(nose_t - bridge_t0) < 1e-13
    assert abs(nose_k - bridge_k0) < 1e-10
    assert np.linalg.norm(bridge_t1 - tangent) < 1e-13
    # Actual root extensions can be tens of micrometres long. Recovering
    # curvature from global-coordinate coefficients then amplifies roundoff.
    curvature_tolerance = max(
        1e-10,
        64 * np.finfo(float).eps * np.abs(bridge_controls).max() / extent**2,
    )
    assert abs(bridge_k1 - hub_curvature) < curvature_tolerance
    assert np.array_equal(controls[-1], bridge_controls[0])
    assert np.array_equal(bridge_controls[-1], hub.start)
    report = {
        "reference_source": str(REFERENCE.relative_to(ROOT)).replace("\\", "/"),
        "reference_hub_family": "cubic_bezier",
        "nose_length_m": LENGTH,
        "nose_tip_radius_m": TIP_RADIUS,
        "upstream_extent_m": extent,
        "actual_hub_inlet_zr_m": inlet.tolist(),
        "nose_join_zr_m": join.tolist(),
        "nose_metadata": metadata,
        "continuation_controls_zr_m": bridge_controls.tolist(),
        "curvature_per_m": {
            "tip": tip_k,
            "nose_join_left": nose_k,
            "nose_join_right": bridge_k0,
            "hub_join_left": bridge_k1,
            "hub_join_right": hub_curvature,
        },
        "coefficient_curvature_tolerance_per_m": float(curvature_tolerance),
        "max_join_tangent_error": float(
            max(np.linalg.norm(nose_t - bridge_t0), np.linalg.norm(bridge_t1 - tangent))
        ),
        "max_join_curvature_error_per_m": float(
            max(abs(nose_k - bridge_k0), abs(bridge_k1 - hub_curvature))
        ),
        "radius_variation_checks": radius_checks,
        "length_variations_m": [row[0] for row in length_cases],
        "radius_handle_distance_m": float(controls[1, 1]),
        "radius_handle_upper_bound": None,
        "large_radius_handle_distance_m": float(
            nose_profile(join, tangent, join_curvature, LENGTH, radius_cases[-1][0])[1][1, 1]
        ),
    }
    (DEST / "nose_reference_inputs_and_verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "Generated nose.svg from nose_profile / hub_continuation; both G2 joins and tip radius verified."
    )


if __name__ == "__main__":
    main()

"""Generate the two metal-angle laws from their authoritative Python evaluator."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from turbodash.geometry.impeller.angles import (
    control_points,
    metal_angle,
    normalize_camber,
)
from turbodash.visualization.matplotlib_style import set_plot_options

DEST = ROOT / "development/impeller/parametrization_figures"
PREVIEW = ROOT / "development/impeller/output/metal_angles"
BASE = dict(
    inlet_metal_angle_deg=-25.0,
    outlet_metal_angle_deg=-65.0,
    interpolation="angle",
    turning_location=0.45,
    turning_concentration=2.0,
)
U = np.linspace(0, 1, 1601)
COLORS = ("#0072bd", "#d95319")


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    set_plot_options(fontsize=11, minor_ticks=False)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "svg.fonttype": "none",
            "svg.hashsalt": "turbodash-metal-angle-v2",
            "text.color": "black",
            "axes.labelcolor": "black",
        }
    )
    specs = [
        normalize_camber(BASE),
        normalize_camber(
            dict(
                BASE,
                family="quartic_bezier",
                control_1_location=0.20,
                control_1_angle_deg=-12.0,
                control_2_location=0.55,
                control_2_angle_deg=-80.0,
                control_3_location=0.80,
                control_3_angle_deg=-45.0,
            )
        ),
    ]
    titles = [
        "Location and concentration",
        "Five-point Bézier: free interior coordinates",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), sharey=True)
    report = {
        "coordinate": "normalized conformal distance",
        "angle_unit": "degrees",
        "families": {},
    }
    for index, (ax, params, title, color) in enumerate(
        zip(axes, specs, titles, COLORS)
    ):
        beta = np.rad2deg(metal_angle(U, params))
        ax.plot(U, beta, color=color, lw=2.3, label="Python angle law")
        points = control_points(params)
        if len(points):
            ax.plot(*points.T, color=color, lw=1.1, ls=(0, (1, 3)), alpha=0.7)
            for i, (x, y) in enumerate(points):
                ax.annotate(
                    "",
                    xy=(x, y + 3.5),
                    xytext=(x, y - 3.5),
                    arrowprops={
                        "arrowstyle": "<->",
                        "color": color,
                        "lw": 0.9,
                        "alpha": 0.6,
                    },
                )
                if 0 < i < len(points) - 1:
                    ax.annotate(
                        "",
                        xy=(x + 0.04, y),
                        xytext=(x - 0.04, y),
                        arrowprops={
                            "arrowstyle": "<->",
                            "color": color,
                            "lw": 0.9,
                            "alpha": 0.6,
                        },
                    )
            ax.scatter(
                points[:, 0],
                points[:, 1],
                edgecolors=color,
                facecolors="white",
                s=42,
                zorder=4,
            )
            for i, (x, y) in enumerate(points):
                ax.annotate(
                    f"P{i}",
                    (x, y),
                    xytext=(5, 8 if i % 2 else -15),
                    textcoords="offset points",
                    fontsize=9,
                    color=color,
                )
        else:
            for k, style in [(1.0, "--"), (5.0, ":")]:
                alternate = dict(params, turning_concentration=k)
                ax.plot(
                    U,
                    np.rad2deg(metal_angle(U, alternate)),
                    color="#93a6b0",
                    ls=style,
                    lw=1.4,
                    label=f"Concentration {k:g}",
                )
            c = params["turning_location"]
            y = float(np.rad2deg(metal_angle(c, params)))
            ax.scatter([c], [y], edgecolors=color, facecolors="white", s=55, zorder=4)
            ax.annotate(
                "Half turning",
                (c, y),
                xytext=(8, 8),
                textcoords="offset points",
                fontsize=9,
            )
            ax.legend(frameon=False, fontsize=8, loc="lower left")
        assert np.allclose(
            beta[[0, -1]],
            [BASE["inlet_metal_angle_deg"], BASE["outlet_metal_angle_deg"]],
            atol=1e-12,
        )
        if index == 1:
            assert np.any(np.diff(beta) > 0) and np.any(np.diff(beta) < 0)
        ax.set(
            title=title,
            xlabel="Conformal fraction xi = m'/M",
            xlim=(-0.035, 1.035),
            ylim=(-86, -6),
        )
        ax.grid(True, color="#e0e7eb", lw=0.7)
        report["families"][params.get("family", "turning")] = {
            "inputs": params,
            "control_points_xi_deg": points.tolist(),
            "endpoint_angles_deg": beta[[0, -1]].tolist(),
            "min_angle_deg": float(beta.min()),
            "max_angle_deg": float(beta.max()),
        }
    axes[0].set_ylabel("Metal angle beta [deg]")
    fig.suptitle(
        "Two metal-angle parametrizations with common inlet and outlet angles",
        fontsize=16,
        weight="bold",
        y=0.99,
    )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.80, bottom=0.18, wspace=0.18)
    path = DEST / "metal_angle_families.svg"
    fig.savefig(
        path,
        metadata={
            "Date": None,
            "Creator": "Turbodash Python angle evaluator / Matplotlib",
        },
    )
    path.write_text(
        "\n".join(
            line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()
        )
        + "\n",
        encoding="utf-8",
    )
    fig.savefig(PREVIEW / "metal_angle_families.png", dpi=160)
    plt.close(fig)
    (DEST / "metal_angle_reference_inputs_and_verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "Generated metal_angle_families.svg; endpoint clamps and free five-point law verified"
    )


if __name__ == "__main__":
    main()

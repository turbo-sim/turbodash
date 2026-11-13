"""Generate technical wall-parametrization figures from the geometry classes.

Run from the checkout with its Python environment. SVGs and numerical reference
inputs are written beside the note; PNG previews go to the ignored output tree.
"""

from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
import numpy as np
from scipy.interpolate import BSpline

from turbodash.geometry.impeller.meridional import (
    MeanlineDimensions,
    MeridionalChannel,
    WallShape,
)
from turbodash.geometry.impeller.meridional.curves import (
    CubicWallCurve,
    EllipseWallCurve,
    QuinticWallCurve,
    WallCurve,
)

DEST = ROOT / "development/impeller/parametrization_figures"
PREVIEW = ROOT / "development/impeller/output/standalone_note"
HUB, SHROUD, INK, MUTED = "#176b89", "#d16b27", "#233d4d", "#687d89"
PURPLE, GREEN = "#875f9f", "#42836d"
U = np.linspace(0.0, 1.0, 1001)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": "#a0afb8",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#e0e7eb",
        "grid.linewidth": 0.7,
        "svg.fonttype": "none",
        "svg.hashsalt": "turbodash-meridional-note-v1",
        "savefig.facecolor": "white",
    }
)


def dimensions(phi1=0.0, phi2=90.0, hub_z=0.14):
    return MeanlineDimensions(
        inlet_hub_radius=0.05,
        inlet_shroud_radius=0.10,
        outlet_radius=0.20,
        outlet_width=0.02,
        axial_length=hub_z - 0.5 * 0.02 * np.sin(np.deg2rad(phi2)),
        inlet_flow_angle_deg=phi1,
        outlet_flow_angle_deg=phi2,
    )


SHAPES = {
    "hub": WallShape(
        inlet_angle_deg=0.0,
        outlet_angle_deg=90.0,
        inlet_tangent_length_m=0.035,
        outlet_tangent_length_m=0.040,
    ),
    "shroud": WallShape(
        inlet_angle_deg=0.0,
        outlet_angle_deg=90.0,
        inlet_tangent_length_m=0.025,
        outlet_tangent_length_m=0.030,
    ),
}


def channel(family, dims=None, bowed=False):
    shapes = dict(SHAPES)
    if bowed:
        shapes = {
            "hub": replace(shapes["hub"], bow=0.02),
            "shroud": replace(shapes["shroud"], bow=-0.02),
        }
    return MeridionalChannel(
        dims or dimensions(), shapes["hub"], shapes["shroud"], family=family
    )


def axes_style(ax, title, xlim=(-15, 170), ylim=(30, 225), equal=True):
    ax.set_title(title, loc="left", pad=14, color=INK)
    ax.set_xlabel("Axial coordinate z [mm]")
    ax.set_ylabel("Radius r [mm]")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if equal:
        ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.set_axisbelow(True)


def label(ax, point, text, offset=(6, 7), color=INK, size=9):
    ax.annotate(
        text,
        np.asarray(point) * 1000,
        xytext=offset,
        textcoords="offset points",
        fontsize=size,
        color=color,
        annotation_clip=False,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.5},
    )


def plot_walls(ax, ch, control=False, endpoints=True):
    for name, color, short in (("hub", HUB, "h"), ("shroud", SHROUD, "s")):
        wall = getattr(ch, name)
        xy = wall.point(U) * 1000
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=2.2, label=name.title(), zorder=3)
        if control:
            cp = wall.as_nurbs()["control_points"]
            ax.plot(
                cp[:, 0] * 1000,
                cp[:, 1] * 1000,
                color=color,
                lw=1.2,
                linestyle=(0, (1, 3)),
                dash_capstyle="round",
                alpha=0.7,
                zorder=2,
            )
            derived = [2, 3, 4] if len(cp) == 7 else [2, 3] if len(cp) == 6 else []
            for i, point in enumerate(cp):
                ax.scatter(
                    *(point * 1000),
                    s=27 if i in derived else 33,
                    facecolor=color if i in derived else "white",
                    edgecolor=color,
                    lw=1.2,
                    zorder=5,
                )
                # Separate the two outlet columns and their labels.
                offsets = {
                    "hub": {
                        0: (-22, -14),
                        1: (-7, -16),
                        2: (-5, -16),
                        3: (5, -16),
                        4: (7, -1),
                        5: (7, -1),
                        6: (7, 4),
                    },
                    "shroud": {
                        0: (-25, 4),
                        1: (-7, 7),
                        2: (-27, 3),
                        3: (5, -10),
                        4: (-28, 2),
                        5: (-28, 2),
                        6: (-26, 7),
                    },
                }
                if len(cp) == 6:
                    offsets = {
                        "hub": {0: (-22, -14), 1: (-7, -16), 2: (-5, -16), 3: (7, -1), 4: (7, -1), 5: (7, 4)},
                        "shroud": {0: (-25, 4), 1: (-7, 7), 2: (-27, 3), 3: (-28, 2), 4: (-28, 2), 5: (-26, 7)},
                    }
                if len(cp) == 4:
                    offsets = {
                        "hub": {0: (-22, -14), 1: (-7, -16), 2: (7, -1), 3: (7, 4)},
                        "shroud": {0: (-25, 4), 1: (-7, 7), 2: (-30, -9), 3: (-26, 7)},
                    }
                label(
                    ax,
                    point,
                    rf"${'C' if len(cp) == 4 else 'P'}_{{{i}{short}}}$",
                    offsets[name][i],
                    color,
                )
        elif endpoints:
            for point, prefix, offset in (
                (wall.start, "A", (-25, -13) if name == "hub" else (-25, 5)),
                (wall.end, "B", (7, 2) if name == "hub" else (-25, 7)),
            ):
                ax.scatter(
                    *(point * 1000),
                    s=30,
                    facecolor="white",
                    edgecolor=color,
                    lw=1.2,
                    zorder=5,
                )
                label(ax, point, rf"${prefix}_{short}$", offset, color)


def dimension_arrow(ax, a, b, text, text_point, color=MUTED, rotation=0):
    ax.annotate(
        "",
        xy=b,
        xytext=a,
        arrowprops={
            "arrowstyle": "<->",
            "color": color,
            "lw": 1.1,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )
    ax.text(
        *text_point,
        text,
        color=color,
        fontsize=9,
        ha="center",
        va="center",
        rotation=rotation,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )


def save(fig, name):
    fig.savefig(
        DEST / (name + ".svg"),
        metadata={"Date": None, "Creator": "Turbodash geometry / Matplotlib"},
    )
    # Matplotlib emits trailing spaces inside multiline SVG path attributes.
    # Normalize those separators for clean, reproducible repository diffs.
    svg_path = DEST / (name + ".svg")
    svg_path.write_text(
        "\n".join(
            line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()
        )
        + "\n",
        encoding="utf-8",
    )
    fig.savefig(PREVIEW / (name + ".png"), dpi=170)
    plt.close(fig)


def common_parameters():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.12, top=0.88, wspace=0.24)
    fig.suptitle(
        "Shared dimensions locate the hub and shroud endpoints",
        x=0.06,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    for ax, dims, title in (
        (axes[0], dimensions(), "Axial inlet and radial outlet"),
        (axes[1], dimensions(12, 70), "Inclined stations: 12 deg inlet, 70 deg outlet"),
    ):
        ch = channel("ellipse", dims)
        axes_style(ax, title, xlim=(-55, 183), ylim=(0, 242))
        plot_walls(ax, ch, endpoints=False)
        for name, color, short in (("hub", HUB, "h"), ("shroud", SHROUD, "s")):
            wall = getattr(ch, name)
            end_offset = (7, 2) if name == "hub" else (-25, 7)
            if dims.inlet_flow_angle_deg != 0:
                end_offset = (7, -9) if name == "hub" else (-32, -10)
            for point, prefix, offset in (
                (wall.start, "A", (-25, -13) if name == "hub" else (-25, 5)),
                (wall.end, "B", end_offset),
            ):
                ax.scatter(
                    *(point * 1000),
                    s=30,
                    facecolor="white",
                    edgecolor=color,
                    lw=1.2,
                    zorder=5,
                )
                label(ax, point, rf"${prefix}_{short}$", offset, color)
        for a, b in ((ch.hub.start, ch.shroud.start), (ch.hub.end, ch.shroud.end)):
            ax.plot(
                [a[0] * 1000, b[0] * 1000],
                [a[1] * 1000, b[1] * 1000],
                color=MUTED,
                lw=1.2,
            )
        ax.axhline(0, color="#a0afb8", lw=0.8)
        for x, r, txt in (
            (-30, 50, r"$R_{1h}$"),
            (-46, 100, r"$R_{1s}$"),
            (168, 200, r"$R_2$"),
        ):
            dimension_arrow(ax, (x, 0), (x, r), txt, (x - 1, r / 2))
        hubz = ch.hub.end[0] * 1000
        ax.plot([0, 0], [0, 35], color="#b9c6cc", lw=0.8, ls=":")
        ax.plot([hubz, hubz], [0, 200], color="#b9c6cc", lw=0.8, ls=":")
        dimension_arrow(ax, (0, 16), (hubz, 16), r"$Z_h$", (hubz / 2, 16))
        if dims.inlet_flow_angle_deg == 0:
            for z in (120, 140):
                ax.plot([z, z], [200, 229], color="#b9c6cc", lw=0.8, ls=":")
            dimension_arrow(ax, (120, 224), (140, 224), r"$b_2$", (130, 232))
        else:
            bh, bs = ch.hub.end * 1000, ch.shroud.end * 1000
            offset = np.array([10.0, 0.0])
            dimension_arrow(ax, bh + offset, bs + offset, r"$b_2$", (107, 216))
            for center, phi, tag in (
                (np.mean(dims.inlet_points, axis=0) * 1000, 12, r"$\phi_1$"),
                (np.mean(dims.outlet_points, axis=0) * 1000, 70, r"$\phi_2$"),
            ):
                direction = np.array([np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))])
                ax.plot(
                    [center[0], center[0] + 36],
                    [center[1], center[1]],
                    color="#a0afb8",
                    ls=":",
                    lw=0.9,
                )
                ax.annotate(
                    "",
                    xy=center + 33 * direction,
                    xytext=center,
                    arrowprops={"arrowstyle": "->", "color": GREEN, "lw": 1.4},
                )
                ax.add_patch(
                    Arc(center, 38, 38, theta1=0, theta2=phi, color=GREEN, lw=1)
                )
                ax.text(
                    center[0] + (28 if phi == 70 else 22),
                    center[1] + (18 if phi == 70 else 12),
                    tag,
                    color=GREEN,
                    fontsize=10,
                )
        ax.legend(loc="upper left", frameon=False)
    fig.text(
        0.06,
        0.025,
        "R1h = 50 mm; R1s = 100 mm; R2 = 200 mm; Zh = 140 mm; b2 = 20 mm. Both panels use actual endpoint and wall evaluations.",
        fontsize=9,
        color=MUTED,
    )
    save(fig, "common_parameters")


def ellipse_figure():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.14, top=0.88, wspace=0.24)
    fig.suptitle(
        "Elliptic arcs: shape follows the shared dimensions",
        x=0.06,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    ch = channel("ellipse")
    axes_style(axes[0], "Reference hub and shroud", xlim=(-30, 175), ylim=(30, 235))
    plot_walls(axes[0], ch)
    center = np.array([0, 0.20])
    axes[0].scatter(*(center * 1000), marker="+", s=60, color=MUTED)
    label(axes[0], center, r"$C_h=C_s$", (-19, 10), MUTED)
    axes[0].plot([0, 140], [200, 200], ls=":", color=MUTED, lw=1)
    axes[0].plot([0, 0], [50, 200], ls=":", color=MUTED, lw=1)
    dimension_arrow(axes[0], (0, 222), (140, 222), r"$a_{z,h}=140$ mm", (70, 222))
    dimension_arrow(
        axes[0], (-18, 50), (-18, 200), r"$a_{r,h}=150$ mm", (-18, 125), rotation=90
    )
    axes[0].legend(loc="lower right", frameon=False)
    axes_style(
        axes[1], "Circle as the equal-semiaxis case", xlim=(-15, 178), ylim=(30, 235)
    )
    wall = ch.hub
    circle = EllipseWallCurve(wall.start, np.array([0.15, 0.20]))
    for w, color, style, legend in (
        (wall, HUB, "-", r"Ellipse: $a_z=140$ mm, $a_r=150$ mm"),
        (circle, PURPLE, "--", r"Circle: $a_z=a_r=150$ mm"),
    ):
        xy = w.point(U) * 1000
        axes[1].plot(xy[:, 0], xy[:, 1], color=color, ls=style, lw=2.2, label=legend)
        axes[1].scatter(
            *(w.end * 1000), s=30, facecolor="white", edgecolor=color, zorder=5
        )
    axes[1].scatter(*(center * 1000), marker="+", s=60, color=MUTED)
    axes[1].plot([0, 150], [200, 200], ls=":", color=MUTED, lw=1)
    axes[1].plot([0, 0], [50, 200], ls=":", color=MUTED, lw=1)
    axes[1].legend(loc="lower right", frameon=False, fontsize=9)
    label(axes[1], wall.start, r"$A_h$", (-20, -14), HUB)
    label(axes[1], wall.end, r"$B_h$", (-21, 7), HUB)
    label(axes[1], circle.end, "Circle outlet", (3, 14), PURPLE)
    fig.text(
        0.06,
        0.03,
        "Left: reference dimensions. Right: the circle example changes the hub outlet axial position from 140 to 150 mm.",
        fontsize=9,
        color=MUTED,
    )
    save(fig, "elliptic_arcs")


def cubic_figure():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.14, top=0.88, wspace=0.27)
    fig.suptitle(
        "Four-point Bezier: tangent angle and Cartesian length are independent",
        x=0.06,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    ch = channel("cubic_bezier")
    axes_style(axes[0], "Reference walls and four-point polygons")
    plot_walls(axes[0], ch, control=True)
    axes[0].legend(loc="upper left", frameon=False)
    axes_style(axes[1], "Hub inlet detail", xlim=(-5, 80), ylim=(40, 115))
    wall = ch.hub
    cases = [
        (SHAPES["hub"], HUB, "-", "L0 = 35 mm; inlet angle = 0 deg"),
        (
            replace(SHAPES["hub"], inlet_angle_deg=25),
            SHROUD,
            "--",
            "L0 = 35 mm; inlet angle = 25 deg",
        ),
        (
            replace(SHAPES["hub"], inlet_tangent_length_m=0.055),
            PURPLE,
            "-.",
            "L0 = 55 mm; inlet angle = 0 deg",
        ),
    ]
    for shape, color, style, legend in cases:
        curve = CubicWallCurve(wall.start, wall.end, shape)
        xy = curve.point(U) * 1000
        cp = curve.as_nurbs()["control_points"] * 1000
        axes[1].plot(xy[:, 0], xy[:, 1], color=color, ls=style, lw=2, label=legend)
        axes[1].plot(cp[:2, 0], cp[:2, 1], color=color, ls=":", lw=1.2)
        axes[1].scatter(*cp[1], s=35, facecolor="white", edgecolor=color, zorder=5)
    axes[1].add_patch(
        Arc(wall.start * 1000, 70, 70, theta1=0, theta2=25, color=MUTED, ls=":", lw=1)
    )
    axes[1].scatter(*(wall.start * 1000), s=35, color=HUB, zorder=5)
    axes[1].text(17, 62, "25 deg", color=MUTED, fontsize=9)
    axes[1].text(30, 43, "35 mm", color=HUB, fontsize=9)
    axes[1].text(51, 43, "55 mm", color=PURPLE, fontsize=9)
    axes[1].legend(loc="upper left", frameon=False, fontsize=8.8)
    fig.text(
        0.06,
        0.03,
        "Reference tangent lengths: hub 35 / 40 mm; shroud 25 / 30 mm. Dotted polygons connect the actual Bezier coefficients.",
        fontsize=9,
        color=MUTED,
    )
    save(fig, "cubic_bezier")


def signed_curvature(wall, u):
    first, second = wall.derivative(u), wall.derivative(u, order=2)
    return (
        first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
    ) / np.linalg.norm(first, axis=-1) ** 3


def quintic_figure():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.17, top=0.87, wspace=0.29)
    fig.suptitle(
        "Six-point quintic Bezier: zero endpoint curvature without bow",
        x=0.06,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    ch = channel("quintic_bezier")
    axes_style(axes[0], "Six-point wall polygons; two derived interior coefficients")
    plot_walls(axes[0], ch, control=True)
    axes[0].legend(loc="upper left", frameon=False)
    axes[1].set_title("Signed curvature evaluated from analytical derivatives", loc="left", pad=14)
    axes[1].set_xlabel("Curve parameter u [-]")
    axes[1].set_ylabel("Signed curvature [1/m]")
    axes[1].set_xlim(-0.02, 1.02)
    axes[1].set_xticks(np.linspace(0, 1, 6))
    axes[1].grid(True)
    axes[1].set_axisbelow(True)
    axes[1].axhline(0, color="#a0afb8", lw=0.8)
    for name, color in (("hub", HUB), ("shroud", SHROUD)):
        wall = getattr(ch, name)
        axes[1].plot(U, signed_curvature(wall, U), color=color, lw=2.2, label=name.title())
        axes[1].scatter(
            [0, 1], signed_curvature(wall, np.array([0.0, 1.0])),
            s=40 if name == "hub" else 20,
            facecolor="white", edgecolor=color, lw=1.4, zorder=5,
        )
    axes[1].set_ylim(bottom=-0.5)
    axes[1].text(
        0.05, 0.96, "Both walls: curvature = 0 at u = 0 and u = 1",
        transform=axes[1].transAxes, va="top", fontsize=9,
    )
    axes[1].legend(loc="upper left", bbox_to_anchor=(0, 0.89), frameon=False)
    fig.text(
        0.06, 0.065,
        "Tangent lengths: hub 35 / 40 mm; shroud 25 / 30 mm. P1 and P4 lie at the specified Cartesian distances from their endpoints.",
        fontsize=9, color=MUTED,
    )
    fig.text(
        0.06, 0.025,
        "Filled P2 and P3 are derived; each endpoint and its two adjacent coefficients are collinear. Bow is absent from this family.",
        fontsize=9, color=MUTED,
    )
    save(fig, "quintic_bezier")


def smooth_figure():
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.05, 1, 1.08]}
    )
    fig.subplots_adjust(left=0.045, right=0.98, bottom=0.15, top=0.87, wspace=0.36)
    fig.suptitle(
        "Custom smooth Bezier: derived points, interior bow, and zero endpoint curvature",
        x=0.045,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    ch = channel("smooth_bezier", bowed=True)
    axes_style(axes[0], "Seven-point wall representation")
    plot_walls(axes[0], ch, control=True)
    axes[0].legend(loc="upper left", frameon=False)
    for name, color in (("hub", HUB), ("shroud", SHROUD)):
        point = getattr(ch, name).point(0.5)
        axes[0].scatter(
            *(point * 1000),
            marker="D",
            s=30,
            facecolor="white",
            edgecolor=color,
            zorder=6,
        )
        if name == "hub":
            axes[0].annotate(
                r"$W_h(0.5)$",
                point * 1000,
                xytext=(-40, -12),
                textcoords="offset points",
                fontsize=8,
                color=color,
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.7},
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.85,
                    "pad": 0.5,
                },
            )
        else:
            label(axes[0], point, r"$W_s(0.5)$", (5, 12), color, size=8)
    axes_style(axes[1], "Hub bow variation")
    wall = ch.hub
    bow_cases = [(-0.02, SHROUD, "--"), (0, MUTED, ":"), (0.02, HUB, "-")]
    for bow, color, style in bow_cases:
        w = WallCurve(wall.start, wall.end, replace(SHAPES["hub"], bow=bow))
        xy = w.point(U) * 1000
        axes[1].plot(
            xy[:, 0], xy[:, 1], color=color, ls=style, lw=2, label=f"b = {bow:+.2f}"
        )
        axes[2].plot(
            U,
            signed_curvature(w, U),
            color=color,
            ls=style,
            lw=2,
            label=f"b = {bow:+.2f}",
        )
        axes[1].scatter(
            *(w.point(0.5) * 1000), s=20, facecolor="white", edgecolor=color, zorder=4
        )
    axes[1].scatter(*(wall.start * 1000), s=28, color=MUTED, zorder=5)
    axes[1].scatter(*(wall.end * 1000), s=28, color=MUTED, zorder=5)
    axes[1].legend(loc="upper left", frameon=False)
    axes[2].set_title("Hub signed curvature", loc="left", pad=14)
    axes[2].set_xlabel("Curve parameter u [-]")
    axes[2].set_ylabel("Signed curvature [1/m]")
    axes[2].set_xlim(0, 1)
    axes[2].set_ylim(-0.4, 11.7)
    axes[2].grid(True)
    axes[2].set_axisbelow(True)
    axes[2].axhline(0, color="#a0afb8", lw=0.8)
    axes[2].scatter([0, 1], [0, 0], s=26, facecolor="white", edgecolor=HUB, zorder=5)
    axes[2].text(
        0.05,
        0.95,
        "Both ends: curvature = 0",
        transform=axes[2].transAxes,
        va="top",
        fontsize=9,
    )
    axes[2].legend(loc="upper right", frameon=False)
    fig.text(
        0.045,
        0.035,
        "Left: hub b = +0.02, shroud b = -0.02. Middle/right: hub b = -0.02, 0, +0.02; endpoints, angles, and tangent lengths are fixed.",
        fontsize=9,
        color=MUTED,
    )
    fig.text(
        0.045,
        0.01,
        "Diamonds mark on-curve bow handles; filled P2, P3 and P4 dots are derived control coefficients.",
        fontsize=9,
        color=MUTED,
    )
    save(fig, "smooth_bezier_bow")


def verification():
    result = {
        "length_units": "metres in inputs; millimetres in figures",
        "dimensions": asdict(dimensions()),
        "hub_outlet_axial_position_m": 0.14,
        "shapes": {n: asdict(s) for n, s in SHAPES.items()},
        "inclined_station_angles_deg": [12, 70],
        "cubic_sensitivity": {"inlet_angle_deg": [0, 25], "inlet_length_mm": [35, 55]},
        "smooth_primary_bow": {"hub": 0.02, "shroud": -0.02},
        "smooth_hub_bow_comparison": [-0.02, 0, 0.02],
        "circle_example_endpoints_mm": [[0, 50], [150, 200]],
        "checks": {},
    }
    for family in ("ellipse", "cubic_bezier", "quintic_bezier", "smooth_bezier"):
        ch = channel(family, bowed=family == "smooth_bezier")
        data = {}
        for name in ("hub", "shroud"):
            wall = getattr(ch, name)
            nurbs = wall.as_nurbs()
            endpoint_error = float(
                max(
                    np.max(np.abs(wall.point(0) - wall.start)),
                    np.max(np.abs(wall.point(1) - wall.end)),
                )
            )
            row = {
                "endpoint_max_error_m": endpoint_error,
                "degree": int(nurbs["degree"]),
                "control_point_count": len(nurbs["weights"]),
                "control_points_m": nurbs["control_points"].tolist(),
            }
            assert endpoint_error < 1e-15
            if family == "ellipse":
                point = wall.point(U)
                normalized = (
                    point - np.array([wall.start[0], wall.end[1]])
                ) / np.array([wall.end[0] - wall.start[0], wall.end[1] - wall.start[1]])
                err = float(np.max(np.abs(np.sum(normalized**2, axis=1) - 1)))
                weights = nurbs["weights"]
                numerator = BSpline(
                    nurbs["knots"],
                    nurbs["control_points"] * weights[:, None],
                    nurbs["degree"],
                )(U)
                denominator = BSpline(nurbs["knots"], weights, nurbs["degree"])(U)
                point2 = numerator / denominator[:, None]
                normalized2 = (
                    point2 - np.array([wall.start[0], wall.end[1]])
                ) / np.array([wall.end[0] - wall.start[0], wall.end[1] - wall.start[1]])
                rational_err = float(np.max(np.abs(np.sum(normalized2**2, axis=1) - 1)))
                row.update(
                    ellipse_equation_residual=err,
                    rational_export_ellipse_residual=rational_err,
                )
                assert err < 1e-13 and rational_err < 1e-13
            else:
                cp = nurbs["control_points"]
                lengths = [
                    float(np.linalg.norm(cp[1] - cp[0])),
                    float(np.linalg.norm(cp[-1] - cp[-2])),
                ]
                expected = [
                    SHAPES[name].inlet_tangent_length_m,
                    SHAPES[name].outlet_tangent_length_m,
                ]
                err = float(np.max(np.abs(np.array(lengths) - expected)))
                equivalence = float(
                    np.max(np.abs(wall.as_bspline()(U) - wall.point(U)))
                )
                row.update(
                    adjacent_control_distances_m=lengths,
                    handle_length_max_error_m=err,
                    bspline_equivalence_max_error_m=equivalence,
                    endpoint_signed_curvature_per_m=signed_curvature(
                        wall, np.array([0.0, 1.0])
                    ).tolist(),
                )
                assert err < 1e-15 and equivalence < 1e-14
                if family == "quintic_bezier":
                    assert row["degree"] == 5 and row["control_point_count"] == 6
                    second = wall.derivative(np.array([0.0, 1.0]), order=2)
                    ignored = QuinticWallCurve(
                        wall.start, wall.end, replace(SHAPES[name], bow=0.2)
                    )
                    bow_ignored_error = float(np.max(np.abs(ignored.point(U) - wall.point(U))))
                    derivative_error = float(np.max(np.abs(
                        np.linalg.norm(wall.derivative(np.array([0.0, 1.0])), axis=1)
                        - 5 * np.array(expected)
                    )))
                    row.update(
                        endpoint_second_derivatives_m=second.tolist(),
                        endpoint_derivative_length_error_m=derivative_error,
                        ignored_bow_max_error_m=bow_ignored_error,
                    )
                    assert np.max(np.abs(second)) < 1e-14
                    assert max(abs(k) for k in row["endpoint_signed_curvature_per_m"]) < 1e-12
                    assert derivative_error < 1e-14 and bow_ignored_error == 0
                if family == "smooth_bezier":
                    zero = WallCurve(wall.start, wall.end, replace(SHAPES[name], bow=0))
                    bow = 0.02 if name == "hub" else -0.02
                    chord = wall.end - wall.start
                    expected_mid = bow * np.array([-chord[1], chord[0]])
                    bow_err = float(
                        np.max(np.abs(wall.point(0.5) - zero.point(0.5) - expected_mid))
                    )
                    derivative_errors = [
                        float(
                            np.max(
                                np.abs(
                                    wall.derivative(np.array([0.0, 1.0]), order=order)
                                    - zero.derivative(np.array([0.0, 1.0]), order=order)
                                )
                            )
                        )
                        for order in (1, 2)
                    ]
                    row.update(
                        bow_midpoint_displacement_error_m=bow_err,
                        bow_endpoint_derivative_errors_m=derivative_errors,
                    )
                    assert bow_err < 1e-15 and max(derivative_errors) < 1e-14
            data[name] = row
        result["checks"][family] = data
    (DEST / "reference_inputs_and_verification.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    verification()
    common_parameters()
    ellipse_figure()
    cubic_figure()
    quintic_figure()
    smooth_figure()
    print("Generated five SVG figures and verified the geometry equations.")
    print(DEST.relative_to(ROOT))


if __name__ == "__main__":
    main()

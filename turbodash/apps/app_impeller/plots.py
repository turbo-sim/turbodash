"""Engineering figures from evaluated geometry; no duplicate shape laws."""

import numpy as np
import plotly.graph_objects as go
from dash import html
from scipy.special import expit

from turbodash.geometry.blade_parametrization.geometry import (
    turning_angle,
    denton_thickness,
)
from turbodash.geometry.impeller.config import _section_thickness
from turbodash.geometry.impeller.geometry import (
    _build_section,
    _mapping_for_design,
    _SectionInterpolator,
)
from turbodash.geometry.impeller.rake import section_camber

HUB_COLOR = "#176b89"
SHROUD_COLOR = "#d16b27"
MID_COLOR = "#8b9aa5"

GRAPH_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "scrollZoom": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    "toImageButtonOptions": {"format": "svg", "filename": "impeller_geometry"},
}


def _figure(key, xlabel, ylabel):
    figure = go.Figure()
    figure.update_layout(
        template="plotly_white",
        margin=dict(l=58, r=18, t=35, b=48),
        font=dict(family="Segoe UI, Arial, sans-serif", size=11, color="#294553"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        hovermode="closest",
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
        uirevision=f"impeller-{key}",
    )
    figure.update_xaxes(title=xlabel, gridcolor="#e9eef1", zerolinecolor="#cbd8df")
    figure.update_yaxes(title=ylabel, gridcolor="#e9eef1", zerolinecolor="#cbd8df")
    return figure


def _refined_law(function, initial, tolerance):
    """Sample the maintained law until straight display segments resolve it."""
    u = np.unique(initial)
    for _ in range(12):
        y = function(u)
        middle = 0.5 * (u[:-1] + u[1:])
        error = np.abs(function(middle) - 0.5 * (y[:-1] + y[1:]))
        indices = np.flatnonzero(error > tolerance)
        if not len(indices) or len(u) >= 4000:
            return u, y
        if len(u) + len(indices) > 4000:
            indices = indices[np.argsort(error[indices])[-(4000 - len(u)) :]]
        u = np.unique(np.r_[u, middle[indices]])
    return u, function(u)


def _section_laws(section, count):
    control = section.parameters
    camber = control["camberline"]
    thickness = _section_thickness(control, section.mapping.length_m)
    base = 0.5 * (1 - np.cos(np.linspace(0, np.pi, count)))
    fraction = np.linspace(1e-6, 1 - 1e-6, 161)
    log_odds = (np.log(fraction) - np.log1p(-fraction)) / camber[
        "turning_concentration"
    ]
    log_odds += np.log(camber["turning_location"]) - np.log1p(
        -camber["turning_location"]
    )
    # Resolve concentrated turning using its known parameter scale, then
    # evaluate/refine the maintained function itself; no smoothing surrogate.
    turning_grid = expit(log_odds)
    angle = _refined_law(
        lambda u: turning_angle(u, camber),
        np.r_[base, turning_grid, camber["turning_location"]],
        np.deg2rad(0.002),
    )
    edge = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 51)))
    thickness_grid = np.r_[
        base,
        thickness["leading_edge_fraction"] * edge,
        1 - thickness["trailing_edge_fraction"] * edge,
        thickness["maximum_thickness_location"],
    ]
    full = _refined_law(
        lambda u: section.mapping.length_m * denton_thickness(u, thickness)[1],
        thickness_grid,
        5e-7,
    )
    return angle, full


def _stacking_samples(geometry, count):
    v = np.unique(
        np.r_[np.linspace(0, 1, count), [s["v"] for s in geometry.config["sections"]]]
    )
    mapping = _mapping_for_design(geometry.config, v, True)
    interpolate = _SectionInterpolator(geometry.config, mapping)
    theta = []
    for span in v:
        _, values, _ = section_camber(
            mapping.section(float(span)),
            interpolate(float(span)),
            np.array([0.0, 1.0]),
            geometry.config["numerics"]["integration_points"],
            rake=geometry.rake_control,
        )
        theta.append(values)
    return v, np.asarray(theta)


def _coordinates(section, prime):
    """Section distances and fractions, all relative to the reference LE/TE."""
    prime = np.asarray(prime)
    meridional_u = section.mapping.u_from_prime(prime)
    physical = section.mapping.physical_distance(meridional_u)
    return {
        "m_prime": prime.tolist(),
        "m": (1000 * physical).tolist(),
        "m_prime_normalized": (prime / section.mapping.prime_length).tolist(),
        "m_normalized": (physical / section.mapping.length_m).tolist(),
    }


def _coordinate_meta(section, prime, name, kind, **extra):
    return {
        "coordinates": _coordinates(section, prime),
        "x_kind": "m_prime",
        "section": name,
        "kind": kind,
        **extra,
    }


def _coordinate_figure(key, ylabel, *, equal_scale=False):
    figure = _figure(key, "Conformal distance m′ = ∫ dm/r", ylabel)
    figure.update_layout(
        meta={
            "coordinate_axis": True,
            "coordinate_kind": "m_prime",
            "coordinate_equal_scale": equal_scale,
        }
    )
    if equal_scale:
        figure.update_yaxes(scaleanchor="x", scaleratio=1)
    return figure


def _profile_section(geometry, section, count):
    """Evaluate a dense display section without changing the accepted design.

    Only the two plotted sections are evaluated. The grid resolves their own
    edge rounding and concentrated turning, independent of interior span grids.
    """
    count = min(1201, max(601, count or 601))
    control = section.parameters
    thickness, camber = control["thickness"], control["camberline"]
    edge = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 51)))
    fraction = np.linspace(1e-6, 1 - 1e-6, 161)
    turning_grid = expit(
        (np.log(fraction) - np.log1p(-fraction)) / camber["turning_concentration"]
        + np.log(camber["turning_location"])
        - np.log1p(-camber["turning_location"])
    )
    grid = np.unique(
        np.r_[
            0.5 * (1 - np.cos(np.linspace(0, np.pi, count))),
            thickness["maximum_thickness_location"],
            thickness["leading_edge_fraction"] * edge,
            1 - thickness["trailing_edge_fraction"] * edge,
            turning_grid,
        ]
    )
    grid = grid[np.r_[True, np.diff(grid) > 1e-13]]
    grid[0], grid[-1] = 0.0, 1.0
    return _build_section(
        geometry.mapping,
        control,
        grid,
        geometry.config["numerics"]["integration_points"],
        rake=geometry.rake_control,
    )


def _add_profiles(figure, geometry, section, name, color, count):
    section = _profile_section(geometry, section, count)
    # Pressure/suction sides share their rounded LE/TE endpoints. Traverse one
    # side downstream, then the other upstream, closing on the original LE.
    outline = np.vstack((section.plus_chart, section.minus_chart[-2::-1]))
    coordinates = _coordinates(section, outline[:, 0])
    pitch = 2 * np.pi / geometry.blade_count
    for blade_index in (-1, 0, 1):
        figure.add_trace(
            go.Scatter(
                x=outline[:, 0],
                y=outline[:, 1] + blade_index * pitch,
                name=name,
                legendgroup=name,
                showlegend=blade_index == 0,
                visible=name == "Hub",
                mode="lines",
                line=dict(
                    color=color,
                    width=2.2 if blade_index == 0 else 1.5,
                    dash="solid" if name == "Hub" else "dash",
                ),
                opacity=1 if blade_index == 0 else 0.68,
                meta={
                    "coordinates": coordinates,
                    "x_kind": "m_prime",
                    "section": name,
                    "kind": "profile",
                    "blade_index": blade_index,
                },
                hovertemplate=name
                + f" · blade {blade_index:+d}"
                + "<br>m′=%{x:.5f}<br>θ=%{y:.5f} rad<extra></extra>",
            )
        )


def build_figures(
    geometry,
    *,
    disk=None,
    display_points=None,
    stacking_points=None,
    include_stacking=True,
):
    figures = {
        "angles": _coordinate_figure("angles", "Metal angle β [deg]"),
        "thickness": _coordinate_figure("thickness", "Thickness [mm]"),
        "profiles": _coordinate_figure(
            "profiles", "Circumferential position θ [rad]", equal_scale=True
        ),
        "channel": _figure("channel", "Axial coordinate z [mm]", "Radius r [mm]"),
    }
    if include_stacking:
        figures["stacking"] = _figure(
            "stacking",
            "Span v · hub = 0, shroud = 1",
            "Circumferential position θ [deg]",
        )
    for index, name, color in ((0, "Hub", HUB_COLOR), (-1, "Shroud", SHROUD_COLOR)):
        section = geometry.sections[index]
        if display_points is None:
            angle_u, beta = geometry.u, section.beta
            thickness_u, full = geometry.u, section.target_thickness_m
        else:
            (angle_u, beta), (thickness_u, full) = _section_laws(
                section, display_points
            )
        figures["angles"].add_trace(
            go.Scatter(
                x=section.mapping.prime_length * angle_u,
                y=np.degrees(beta),
                name=name,
                mode="lines",
                line=dict(color=color, width=2.3),
                meta=_coordinate_meta(
                    section, section.mapping.prime_length * angle_u, name, "angle"
                ),
                hovertemplate=name + "<br>m′=%{x:.5f}<br>β=%{y:.3f}°<extra></extra>",
            )
        )
        figures["thickness"].add_trace(
            go.Scatter(
                x=section.mapping.prime_length * thickness_u,
                y=full * 1000,
                name=name,
                mode="lines",
                line=dict(color=color, width=2.3),
                meta=_coordinate_meta(
                    section,
                    section.mapping.prime_length * thickness_u,
                    name,
                    "thickness",
                ),
                hovertemplate=name + "<br>m′=%{x:.5f}<br>t=%{y:.4f} mm<extra></extra>",
            )
        )
        # Dashed shroud remains distinguishable when both thickness laws coincide.
        if index == -1:
            figures["thickness"].data[-1].line.dash = "dash"
        _add_profiles(
            figures["profiles"], geometry, section, name, color, display_points
        )
        points = (
            geometry.channel.point(
                np.linspace(0, 1, 201 if display_points is None else display_points),
                0 if index == 0 else 1,
            )
            * 1000
        )
        figures["channel"].add_trace(
            go.Scatter(
                x=points[:, 0],
                y=points[:, 1],
                name=name,
                mode="lines",
                line=dict(color=color, width=2.4),
                hovertemplate=name
                + "<br>z=%{x:.2f} mm<br>r=%{y:.2f} mm<extra></extra>",
            )
        )
    for station, label in ((0, "Inlet"), (1, "Outlet")):
        points = geometry.channel.point(station, np.array([0.0, 1.0])) * 1000
        figures["channel"].add_trace(
            go.Scatter(
                x=points[:, 0],
                y=points[:, 1],
                mode="lines",
                line=dict(color="#899ca8", width=1.3, dash="dot"),
                name=label,
                showlegend=False,
                hoverinfo="skip",
            )
        )
    if disk is None and geometry.config.get("disk", {}).get("nose_length_m", 0) > 0:
        from turbodash.geometry.impeller.disk import build_disk

        disk = build_disk(
            geometry,
            stream_samples=101,
            angular_samples=16,
            nose_samples=81,
            include_root_stations=False,
        )
    nose = getattr(disk, "nose_profile_zr", None)
    if nose is not None and len(nose):
        points = np.asarray(nose) * 1000
        figures["channel"].add_trace(
            go.Scatter(
                x=points[:, 0],
                y=points[:, 1],
                name="Hub nose",
                mode="lines",
                line=dict(color=MID_COLOR, width=1.8, dash="dot"),
                hovertemplate="Hub nose<br>z=%{x:.2f} mm<br>r=%{y:.2f} mm<extra></extra>",
            )
        )
    if include_stacking:
        if stacking_points is None:
            stacking_v = geometry.v
            stacking_theta = np.asarray(
                [[s.theta[0], s.theta[-1]] for s in geometry.sections]
            )
        else:
            stacking_v, stacking_theta = _stacking_samples(geometry, stacking_points)
        for edge, index, color in (
            ("Leading edge", 0, HUB_COLOR),
            ("Trailing edge", -1, SHROUD_COLOR),
        ):
            theta = np.degrees(stacking_theta[:, index])
            figures["stacking"].add_trace(
                go.Scatter(
                    x=stacking_v,
                    y=theta,
                    name=edge,
                    mode="lines",
                    line=dict(color=color, width=2.2),
                    hovertemplate=edge + "<br>v=%{x:.3f}<br>θ=%{y:.3f}°<extra></extra>",
                )
            )
    figures["channel"].update_yaxes(scaleanchor="x", scaleratio=1)
    return figures


def metric_cards(geometry):
    rake = geometry.diagnostics["rake"]
    lean = np.degrees(geometry.sections[-1].theta[0] - geometry.sections[0].theta[0])
    requested = rake["target_angle_deg"]
    items = [
        ("Main blades", str(geometry.blade_count), "One repeated blade family"),
        (
            "Exit rake",
            "Free" if requested is None else f"{requested:g}°",
            (
                "Prescribed trailing-edge angle"
                if requested is not None
                else "Result of the section wraps"
            ),
        ),
        (
            "LE azimuth shift",
            f"{lean:+.2f}°",
            "Shroud relative to hub; not local lean",
        ),
        (
            "Thickness residual",
            f"{100*geometry.diagnostics['maximum_relative_thickness_error']:.4f}%",
            "Maximum sampled paired-distance error",
        ),
    ]
    return [
        html.Div(
            [html.Span(label), html.Strong(value), html.Small(detail)],
            className="impeller-metric",
        )
        for label, value, detail in items
    ]

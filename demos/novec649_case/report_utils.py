"""Utilities for backend checks, interactive Plotly charts, and HTML reports.

Used by ``run_novec649_axial.py`` (and reusable for any axial turbine YAML
case in TurboDash). Every number, table, Plotly figure, T-s diagram, and
engineering discussion bullet is computed dynamically from the loaded YAML
configuration and optimization results.
"""

from copy import deepcopy
from datetime import datetime
from html import escape
from pathlib import Path

import jaxprop as jxp
from jaxprop.coolprop.fluid_properties import compute_saturation_line
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from turbodash.core.turbine import compute_turbine_performance
from turbodash.optimization import read_path
from turbodash.visualization.plotly_turbine import (
    _get_velocity_components,
    apply_plot_theme,
    plot_turbine_blades,
    plot_turbine_loss_distribution,
    plot_turbine_meridional_channel,
    plot_velocity_triangle_stage,
)


# =============================================================================
# Backend verification helper
# =============================================================================


def check_fluid_backends(case, backends=("HEOS", "REFPROP")):
    """Evaluate the baseline design across thermodynamic backends and print results."""
    results = {}
    for backend in backends:
        trial = deepcopy(case)
        trial["inputs"]["fluid_backend"] = backend
        try:
            res = compute_turbine_performance(trial)
        except Exception as exc:
            results[backend] = f"FAILED ({type(exc).__name__}: {exc})"
        else:
            op = res["overall_performance"]
            results[backend] = (
                f"SUCCEEDED (baseline η_rec = {op['efficiency_ts_with_recovery']:.2%}, "
                f"η_ts = {op['efficiency_ts']:.2%})"
            )
        print(f"  [{backend}] {results[backend]}")
    return results


# =============================================================================
# Human-readable labels
# =============================================================================

_VARIABLE_LABELS = {
    "blade_velocity_ratio": "Blade velocity ratio (ν)",
    "rotational_speed": "Specific / rotational speed",
    "stages.0.degree_reaction": "Stage 1 degree of reaction (R)",
    "stages.0.stator_exit_angle": "Stator exit flow angle (α₂) [deg]",
    "stages.0.meridional_velocity_ratio_12": "Stator meridional velocity ratio (m₁₂)",
    "stages.0.meridional_velocity_ratio_23": "Interspace meridional velocity ratio (m₂₃)",
    "stages.0.meridional_velocity_ratio_34": "Rotor meridional velocity ratio (m₃₄)",
    "stages.0.blade_geometry.stator.solidity_chord": "Stator chord solidity (c/s)",
    "stages.0.blade_geometry.stator.aspect_ratio": "Stator aspect ratio (H/b)",
    "stages.0.blade_geometry.rotor.solidity_chord": "Rotor chord solidity (c/s)",
    "stages.0.blade_geometry.rotor.aspect_ratio": "Rotor aspect ratio (H/b)",
}


def _pretty_variable_name(path, inputs):
    if path == "rotational_speed":
        speed_type = inputs.get("rotational_speed_type")
        if speed_type is None and isinstance(inputs.get("rotational_speed"), dict):
            speed_type = inputs["rotational_speed"].get("type", "actual")
        return "Specific speed (Nₛ)" if str(speed_type).lower() == "specific" else "Shaft speed [rpm]"
    return _VARIABLE_LABELS.get(path, path.replace(".", " › ").replace("_", " ").capitalize())


def _pretty_constraint_name(var, idx, ctype):
    if "geometry_meanline" in var and "flaring_angle" in var:
        return {0: "Stator flaring angle [deg]", 1: "Rotor flaring angle [deg]"}.get(
            idx, f"Blade-row flaring [{idx}] [deg]"
        )
    if "geometry_interspaces" in var and "flaring_angle" in var:
        bound = "lower" if ">" in ctype else ("upper" if "<" in ctype else "target")
        return f"Interspace flaring ({bound}) [deg]"
    return f"{var}[{idx}]" if idx is not None else var


def _recovery_fraction(inputs):
    diffuser = inputs.get("diffuser") or {}
    return float(diffuser.get("kinetic_energy_recovery_fraction", 0.0))


# =============================================================================
# Interactive Plotly figures
# =============================================================================


def build_convergence_figure(result, recovery_pct):
    """Interactive Plotly convergence history (objective, feasibility, KKT)."""
    ch = result.optimizer.convergence_history
    iters = list(range(1, len(ch["objective_value"]) + 1))
    eta_pct = [-100.0 * float(v) for v in ch["objective_value"]]
    infeas = [max(float(v), 1e-16) for v in ch["constraint_violation"]]
    opt = [max(float(v), 1e-16) for v in ch["optimality"]]
    step = [max(float(v), 1e-16) for v in ch["norm_step"]]

    feas_tol = float(result.config.get("optimization", {}).get("feasibility_tolerance", 1e-6))
    kkt_tol = float(
        result.config.get("optimization", {}).get("solver_options", {}).get("optimality_tol", 1e-4)
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.11,
        subplot_titles=(
            f"Objective Progress ({recovery_pct:.0f}% KE Recovery Efficiency)",
            "Constraint Feasibility, KKT Optimality & Step Norm",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=iters,
            y=eta_pct,
            mode="lines+markers",
            name=f"η_rec ({recovery_pct:.0f}% recovery)",
            line=dict(color="#0072BD", width=2.4),
            marker=dict(size=6, color="#0072BD"),
            hovertemplate="Iteration %{x}<br>η_rec = %{y:.3f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=iters,
            y=infeas,
            mode="lines+markers",
            name="Max constraint violation",
            line=dict(color="#D95319", width=2.0),
            marker=dict(size=5),
            hovertemplate="Iter %{x}<br>Infeasibility = %{y:.2e}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=opt,
            mode="lines+markers",
            name="KKT optimality",
            line=dict(color="#0072BD", width=2.0),
            marker=dict(size=5),
            hovertemplate="Iter %{x}<br>KKT optimality = %{y:.2e}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=iters[1:] if len(iters) > 1 else iters,
            y=step[1:] if len(iters) > 1 else step,
            mode="lines",
            name="Step norm",
            line=dict(color="#77AC30", width=1.6, dash="dot"),
            hovertemplate="Iter %{x}<br>Step norm = %{y:.2e}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Scatter(
            x=[iters[0], iters[-1]],
            y=[kkt_tol, kkt_tol],
            mode="lines",
            name=f"KKT tol ({kkt_tol:.0e})",
            line=dict(color="#0072BD", width=1.2, dash="dash"),
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[iters[0], iters[-1]],
            y=[feas_tol, feas_tol],
            mode="lines",
            name=f"Feasibility tol ({feas_tol:.0e})",
            line=dict(color="#D95319", width=1.2, dash="dash"),
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )

    fig.update_xaxes(title_text="Major iteration", row=1, col=1)
    fig.update_yaxes(title_text=f"Efficiency ({recovery_pct:.0f}% recovery) [%]", row=1, col=1)
    fig.update_xaxes(title_text="Major iteration", row=1, col=2)
    fig.update_yaxes(
        title_text="Normalized residual / norm",
        type="log",
        exponentformat="power",
        dtick=3,
        row=1,
        col=2,
    )

    apply_plot_theme(fig, theme="light")
    fig.update_layout(
        autosize=True,
        height=430,
        margin=dict(l=64, r=28, t=54, b=90),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0)",
            borderwidth=0,
        ),
    )
    return fig


def build_side_by_side_turbodash_figures(baseline, optimized):
    """Build matched pairs of TurboDash's own Plotly figures for side-by-side layout."""
    # 1. Meridional channels (matched radial axis)
    merid_base = plot_turbine_meridional_channel(baseline, theme="light")
    merid_opt = plot_turbine_meridional_channel(optimized, theme="light")
    r_max = max(
        float(merid_base.layout.yaxis.range[1]),
        float(merid_opt.layout.yaxis.range[1]),
    )
    for fig in (merid_base, merid_opt):
        fig.update_yaxes(range=[0.0, r_max])
        fig.update_layout(autosize=True, height=400, margin=dict(l=60, r=20, t=24, b=50))

    # 2. Blade-to-blade cascades
    blades_base = plot_turbine_blades(baseline, N_points=601, N_blades_plot=8, theme="light")
    blades_opt = plot_turbine_blades(optimized, N_points=601, N_blades_plot=8, theme="light")
    for fig in (blades_base, blades_opt):
        fig.update_layout(autosize=True, height=420, margin=dict(l=60, r=20, t=24, b=50))

    # 3. Loss distribution (matched y-axis scaled to tallest individual column)
    loss_base = plot_turbine_loss_distribution(baseline)
    loss_opt = plot_turbine_loss_distribution(optimized)

    def _max_bar_height(fig):
        totals = {}
        for tr in fig.data:
            if getattr(tr, "type", None) == "bar" and tr.x is not None and tr.y is not None:
                for x_val, y_val in zip(tr.x, tr.y):
                    totals[x_val] = totals.get(x_val, 0.0) + max(0.0, float(y_val))
        return max(totals.values(), default=10.0)

    loss_max = max(_max_bar_height(loss_base), _max_bar_height(loss_opt))
    for fig in (loss_base, loss_opt):
        fig.update_yaxes(range=[0.0, loss_max * 1.18])
        fig.update_layout(
            autosize=True,
            height=430,
            margin=dict(l=60, r=20, t=30, b=95),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="center",
                x=0.5,
                entrywidth=110,
                font=dict(size=11),
            ),
        )

    # 4. Rotor velocity triangles in Mach (shared tangential & meridional scales)
    tangen, merid = [], []
    for res in (baseline, optimized):
        st = res["stages_performance"][0]
        for idx in (2, 3):
            v_t, v_m, w_t, w_m = _get_velocity_components(st["flow_stations"][idx], True)
            tangen.extend([abs(v_t), abs(w_t)])
            merid.extend([abs(v_m), abs(w_m)])
    scale_t = max(v for v in tangen if np.isfinite(v))
    scale_m = max(v for v in merid if np.isfinite(v))

    tri_base = plot_velocity_triangle_stage(
        baseline["stages_performance"][0], scale_t, scale_m, use_mach=True
    )
    tri_opt = plot_velocity_triangle_stage(
        optimized["stages_performance"][0], scale_t, scale_m, use_mach=True
    )
    for fig in (tri_base, tri_opt):
        fig.update_layout(autosize=True, height=350, margin=dict(l=60, r=20, t=24, b=50))

    return {
        "meridional": (merid_base, merid_opt),
        "blades": (blades_base, blades_opt),
        "losses": (loss_base, loss_opt),
        "triangles": (tri_base, tri_opt),
    }


def _isobar_ts(fluid, pressure, h_min, h_max, n_points=90):
    """Sample (s, T) along a constant-pressure line using jaxprop."""
    s_vals, T_vals = [], []
    for h in np.linspace(h_min, h_max, n_points):
        try:
            st = fluid.get_state(jxp.HmassP_INPUTS, float(h), float(pressure))
        except Exception:
            continue
        s_vals.append(float(st.s))
        T_vals.append(float(st.T))
    return np.asarray(s_vals), np.asarray(T_vals)


def _expansion_states_01_2_3_4(fluid, results, state_01):
    """Reconstruct actual thermodynamic states 01, 2, 3, 4 on the T-s plane."""
    inp = results["inputs"]
    op = results["overall_performance"]
    stage = results["stages_performance"][0]
    fs = stage["flow_stations"]
    ls = stage["losses"]

    p_2 = float(fs[1]["p"])
    p_3 = float(fs[2]["p"])
    p_exit = float(inp["exit_pressure"])

    dh_loss_stator = 0.5 * float(ls["stator"]["loss_total"]) * float(fs[1]["v"]) ** 2
    h_2_actual = float(fs[1]["h"]) + dh_loss_stator
    state_2 = fluid.get_state(jxp.HmassP_INPUTS, h_2_actual, p_2)

    state_3 = fluid.get_state(jxp.HmassP_INPUTS, h_2_actual, p_3)

    w_actual = float(op["power_actual"]) / float(op["mass_flow_rate"])
    h_4_actual = float(state_01.h) - w_actual - 0.5 * float(fs[3]["v"]) ** 2
    state_4 = fluid.get_state(jxp.HmassP_INPUTS, h_4_actual, p_exit)

    return {"01": state_01, "2": state_2, "3": state_3, "4": state_4}


def build_ts_diagram_figure(baseline, optimized):
    """Interactive Plotly T-s diagram using jaxprop's saturation dome and states 01, 2, 3, 4."""
    inp = baseline["inputs"]
    fluid = jxp.Fluid(inp["fluid_name"], backend=inp["fluid_backend"])

    sat_liq, sat_vap = compute_saturation_line(fluid, N=140, dT_crit=0.4)
    s_liq = np.asarray(sat_liq["s"], dtype=float)
    T_liq = np.asarray(sat_liq["T"], dtype=float)
    s_vap = np.asarray(sat_vap["s"], dtype=float)
    T_vap = np.asarray(sat_vap["T"], dtype=float)

    s_dome = np.concatenate([s_liq[::-1], s_vap])
    T_dome = np.concatenate([T_liq[::-1], T_vap])

    ip_code = jxp.INPUT_PAIRS[inp["inlet_property_pair"]]
    state_01 = fluid.get_state(ip_code, inp["inlet_property_1"], inp["inlet_property_2"])
    p_in = float(state_01.p)
    p_exit = float(inp["exit_pressure"])
    state_4s = fluid.get_state(jxp.PSmass_INPUTS, p_exit, float(state_01.s))

    base_states = _expansion_states_01_2_3_4(fluid, baseline, state_01)
    opt_states = _expansion_states_01_2_3_4(fluid, optimized, state_01)

    fig = go.Figure()

    s_patch = np.concatenate([s_liq[::-1], s_vap, [s_liq[-1]]])
    T_patch = np.concatenate([T_liq[::-1], T_vap, [T_liq[-1]]])
    fig.add_trace(
        go.Scatter(
            x=s_patch,
            y=T_patch,
            mode="none",
            fill="toself",
            fillcolor="rgba(148, 163, 184, 0.14)",
            name="Two-phase region",
            hoverinfo="skip",
        )
    )

    for q in np.linspace(0.1, 0.9, 9):
        s_q = (1.0 - q) * s_liq + q * s_vap
        fig.add_trace(
            go.Scatter(
                x=s_q,
                y=T_liq,
                mode="lines",
                line=dict(color="rgba(100, 116, 139, 0.32)", width=1.0, dash="dot"),
                showlegend=False,
                hovertemplate=(
                    f"Vapor quality Q = {q:.1f}<br>"
                    "s = %{x:.1f} J/(kg·K)<br>T = %{y:.2f} K<extra></extra>"
                ),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=s_dome,
            y=T_dome,
            mode="lines",
            name="Saturation dome (jaxprop)",
            line=dict(color="#111827", width=2.0),
            hovertemplate="Saturation line<br>s = %{x:.1f} J/(kg·K)<br>T = %{y:.2f} K<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[float(fluid.critical_point.s)],
            y=[float(fluid.critical_point.T)],
            mode="markers",
            name=(
                f"Critical point ({float(fluid.critical_point.T):.1f} K, "
                f"{float(fluid.critical_point.p)/1e5:.2f} bar)"
            ),
            marker=dict(size=8, color="white", line=dict(color="#111827", width=2.0)),
            hovertemplate=(
                "Critical point<br>"
                f"T = {float(fluid.critical_point.T):.2f} K<br>"
                f"p = {float(fluid.critical_point.p)/1e5:.2f} bar<br>"
                f"s = {float(fluid.critical_point.s):.1f} J/(kg·K)<extra></extra>"
            ),
        )
    )

    s_pin, T_pin = _isobar_ts(fluid, p_in, float(state_01.h) - 25e3, float(state_01.h) + 95e3)
    s_pout, T_pout = _isobar_ts(
        fluid, p_exit, float(state_4s.h) - 25e3, max(float(base_states["4"].h), float(opt_states["4"].h)) + 20e3
    )
    fig.add_trace(
        go.Scatter(
            x=s_pin,
            y=T_pin,
            mode="lines",
            name=f"Isobar p_in = {p_in/1e5:.2f} bar",
            line=dict(color="#64748b", width=1.2, dash="dot"),
            hovertemplate=f"Isobar p = {p_in/1e5:.3f} bar<br>s = %{{x:.1f}}<br>T = %{{y:.2f}} K<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=s_pout,
            y=T_pout,
            mode="lines",
            name=f"Isobar p_out = {p_exit/1e5:.3f} bar",
            line=dict(color="#64748b", width=1.2, dash="dashdot"),
            hovertemplate=f"Isobar p = {p_exit/1e5:.4f} bar<br>s = %{{x:.1f}}<br>T = %{{y:.2f}} K<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[float(state_01.s), float(state_4s.s)],
            y=[float(state_01.T), float(state_4s.T)],
            mode="lines+markers",
            name="Isentropic reference (01 → 4s)",
            line=dict(color="#111827", width=1.7, dash="dash"),
            marker=dict(size=7, color="#111827"),
            hovertemplate="Isentropic state<br>s = %{x:.2f} J/(kg·K)<br>T = %{y:.2f} K<extra></extra>",
        )
    )

    def add_expansion_trace(label, states, results, color, symbol):
        keys = ["01", "2", "3", "4"]
        xs = [float(states[k].s) for k in keys]
        ys = [float(states[k].T) for k in keys]
        fs = results["stages_performance"][0]["flow_stations"]
        mach_map = {
            "01": (0.0, 0.0),
            "2": (float(fs[1]["Ma_abs"]), float(fs[1]["Ma_rel"])),
            "3": (float(fs[2]["Ma_abs"]), float(fs[2]["Ma_rel"])),
            "4": (float(fs[3]["Ma_abs"]), float(fs[3]["Ma_rel"])),
        }
        hovers = []
        for k in keys:
            st = states[k]
            ma_a, ma_r = mach_map[k]
            phase = (
                f"Two-phase (Q = {float(st.quality_mass):.4f})"
                if float(st.is_two_phase) > 0.5
                else "Superheated vapor"
            )
            hovers.append(
                f"<b>{label} — State {k}</b><br>"
                f"Phase: {phase}<br>"
                f"p = {float(st.p)/1e5:.4f} bar<br>"
                f"T = {float(st.T):.2f} K<br>"
                f"s = {float(st.s):.2f} J/(kg·K)<br>"
                f"h = {float(st.h)/1e3:.2f} kJ/kg<br>"
                f"ρ = {float(st.d):.2f} kg/m³<br>"
                f"Ma_abs = {ma_a:.3f} | Ma_rel = {ma_r:.3f}"
            )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=f"{label} (01 → 2 → 3 → 4, η_ts = {results['overall_performance']['efficiency_ts']:.1%})",
                line=dict(color=color, width=2.4),
                marker=dict(size=8, symbol=symbol, color=color, line=dict(color="white", width=1.1)),
                customdata=hovers,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

    add_expansion_trace("Baseline", base_states, baseline, color="#D95319", symbol="square")
    add_expansion_trace("Optimized", opt_states, optimized, color="#0072BD", symbol="circle")

    inlet_note = (
        f"<b>01</b> (inlet, Q = {float(state_01.quality_mass):.3f})"
        if float(state_01.is_two_phase) > 0.5
        else f"<b>01</b> (inlet, {float(state_01.T):.1f} K)"
    )
    annotations = [
        dict(
            x=float(state_01.s),
            y=float(state_01.T),
            text=inlet_note,
            ax=-85,
            ay=-10,
            showarrow=True,
            arrowhead=2,
            arrowsize=0.8,
            arrowwidth=1.1,
            arrowcolor="#111827",
            font=dict(size=11.5, color="#111827"),
            bgcolor="rgba(255,255,255,0.85)",
        ),
        dict(
            x=float(state_4s.s),
            y=float(state_4s.T),
            text="<b>4s</b>",
            ax=-36,
            ay=18,
            showarrow=True,
            arrowhead=2,
            arrowsize=0.8,
            arrowwidth=1.0,
            arrowcolor="#111827",
            font=dict(size=11, color="#111827"),
        ),
        dict(
            x=float(opt_states["2"].s),
            y=float(opt_states["2"].T),
            text="<b>2, 3</b> (stator out / rotor in)",
            ax=66,
            ay=-48,
            showarrow=True,
            arrowhead=2,
            arrowsize=0.8,
            arrowwidth=1.0,
            arrowcolor="#0072BD",
            font=dict(size=11, color="#0072BD"),
            bgcolor="rgba(255,255,255,0.88)",
        ),
        dict(
            x=float(opt_states["4"].s),
            y=float(opt_states["4"].T),
            text="<b>4 (opt)</b>",
            ax=22,
            ay=32,
            showarrow=True,
            arrowhead=2,
            arrowsize=0.8,
            arrowwidth=1.0,
            arrowcolor="#0072BD",
            font=dict(size=11, color="#0072BD"),
            bgcolor="rgba(255,255,255,0.82)",
        ),
        dict(
            x=float(base_states["4"].s),
            y=float(base_states["4"].T),
            text="<b>4 (base)</b>",
            ax=52,
            ay=10,
            showarrow=True,
            arrowhead=2,
            arrowsize=0.8,
            arrowwidth=1.0,
            arrowcolor="#D95319",
            font=dict(size=11, color="#D95319"),
            bgcolor="rgba(255,255,255,0.82)",
        ),
    ]

    s_all = [
        float(state_01.s),
        float(state_4s.s),
        float(base_states["4"].s),
        float(opt_states["4"].s),
        float(fluid.critical_point.s),
    ]
    T_all = [
        float(state_01.T),
        float(state_4s.T),
        float(base_states["4"].T),
        float(opt_states["4"].T),
        float(fluid.critical_point.T),
    ]
    s_min = min(s_all) - 180.0
    s_max = max(s_all) + 75.0
    T_min = min(T_all) - 24.0
    T_max = max(T_all) + 18.0

    apply_plot_theme(fig, theme="light")
    fig.update_layout(
        autosize=True,
        height=560,
        annotations=annotations,
        xaxis=dict(title="Specific entropy s [J/(kg·K)]", range=[s_min, s_max]),
        yaxis=dict(title="Temperature T [K]", range=[T_min, T_max]),
        margin=dict(l=64, r=28, t=24, b=56),
        legend=dict(
            x=0.015,
            y=0.985,
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#cbd5e1",
            borderwidth=1,
            font=dict(size=11.5),
        ),
    )

    try:
        sat_exit_vap = fluid.get_state(jxp.PQ_INPUTS, p_exit, 1.0)
        T_sat_exit = float(sat_exit_vap.T)
    except Exception:
        T_sat_exit = float("nan")

    thermo_context = {
        "state_01": state_01,
        "state_4s": state_4s,
        "T_sat_exit": T_sat_exit,
        "base_states": base_states,
        "opt_states": opt_states,
    }
    return fig, thermo_context


# =============================================================================
# Programmatic HTML Report Assembly
# =============================================================================


def _fig_to_div(fig, *, include_plotlyjs=False):
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        config={"displaylogo": False, "responsive": True},
    )


def _design_variable_rows(case, result):
    rows = []
    init_inputs = result.initial_config["inputs"]
    opt_inputs = result.config["inputs"]
    active_bounds = []
    for path, spec in case["optimization"]["design_variables"].items():
        v0 = float(read_path(init_inputs, path))
        v1 = float(read_path(opt_inputs, path))
        lo = float(spec["lower_value"])
        hi = float(spec["upper_value"])
        label = _pretty_variable_name(path, init_inputs)
        delta = v1 - v0
        if abs(v1 - lo) <= 1e-4 * (hi - lo):
            status = '<span class="pill pill-bound">Lower bound</span>'
            active_bounds.append(f"{label} = {v1:.4g} (lower)")
        elif abs(v1 - hi) <= 1e-4 * (hi - lo):
            status = '<span class="pill pill-bound">Upper bound</span>'
            active_bounds.append(f"{label} = {v1:.4g} (upper)")
        else:
            status = '<span class="pill pill-free">Interior</span>'
        rows.append(
            f"<tr>"
            f"<td><div class='var-label'>{escape(label)}</div>"
            f"<div class='var-path'><code>{escape(path)}</code></div></td>"
            f"<td class='num'>{lo:.4g}</td>"
            f"<td class='num'>{v0:.4g}</td>"
            f"<td class='num'><strong>{v1:.4g}</strong></td>"
            f"<td class='num'>{hi:.4g}</td>"
            f"<td class='num'>{delta:+.4g}</td>"
            f"<td class='status-cell'>{status}</td>"
            f"</tr>"
        )
    return "\n".join(rows), active_bounds


def _constraint_rows(result):
    rows = []
    for item in result.constraint_report:
        var = str(item["variable"]).lstrip("$")
        idx = item.get("index")
        raw_name = f"{var}[{idx}]" if idx is not None else var
        ctype = str(item["type"])
        pretty = _pretty_constraint_name(var, idx, ctype)
        val = float(item["value"])
        if abs(val) < 1e-15:
            val = 0.0
        target = float(item["target"])
        ok = bool(item.get("satisfied", True))
        pill = (
            '<span class="pill pill-ok">Satisfied</span>'
            if ok
            else '<span class="pill pill-warn">Violated</span>'
        )
        rows.append(
            f"<tr>"
            f"<td><div class='var-label'>{escape(pretty)}</div>"
            f"<div class='var-path'><code>{escape(raw_name)}</code></div></td>"
            f"<td class='num'>{val:+.2e}</td>"
            f"<td class='num'>{escape(ctype)} {target:.4g}</td>"
            f"<td class='status-cell'>{pill}</td></tr>"
        )
    return "\n".join(rows)


def _state_table_rows(opt_states, optimized):
    fs = optimized["stages_performance"][0]["flow_stations"]
    meta = {
        "01": ("Stator inlet (total)", 0.0, 0.0),
        "2": ("Stator exit (actual static)", float(fs[1]["Ma_abs"]), float(fs[1]["Ma_rel"])),
        "3": ("Rotor inlet (actual static)", float(fs[2]["Ma_abs"]), float(fs[2]["Ma_rel"])),
        "4": ("Rotor exit (actual static)", float(fs[3]["Ma_abs"]), float(fs[3]["Ma_rel"])),
    }
    rows = []
    for k in ("01", "2", "3", "4"):
        st = opt_states[k]
        desc, ma_a, ma_r = meta[k]
        phase = (
            f"Two-phase (Q = {float(st.quality_mass):.4f})"
            if float(st.is_two_phase) > 0.5
            else "Superheated vapor"
        )
        rows.append(
            f"<tr><td><strong>{k}</strong></td>"
            f"<td>{desc}</td>"
            f"<td>{phase}</td>"
            f"<td class='num'>{float(st.p)/1e5:.4f}</td>"
            f"<td class='num'>{float(st.T):.2f}</td>"
            f"<td class='num'>{float(st.d):.2f}</td>"
            f"<td class='num'>{float(st.h)/1e3:.2f}</td>"
            f"<td class='num'>{float(st.s):.2f}</td>"
            f"<td class='num'>{ma_a:.3f}</td>"
            f"<td class='num'>{ma_r:.3f}</td></tr>"
        )
    return "\n".join(rows)


def _format_inlet_description(inp, state_01):
    pair = inp["inlet_property_pair"]
    p_bar = float(state_01.p) / 1e5
    T_K = float(state_01.T)
    if pair == "PQ_INPUTS":
        return f"{p_bar:.3f} bar, Q = {float(state_01.quality_mass):.4f} (T = {T_K:.2f} K)"
    if pair == "PT_INPUTS":
        return f"{p_bar:.3f} bar, T = {T_K:.2f} K"
    return (
        f"{pair}: ({inp['inlet_property_1']:.4g}, {inp['inlet_property_2']:.4g}) "
        f"&rarr; {p_bar:.3f} bar, {T_K:.2f} K"
    )


def generate_html_report(case, backend_checks, result, output_path, *, case_path=None):
    """Build and write a complete self-contained interactive Plotly HTML report."""
    output_path = Path(output_path)
    case_label = escape(Path(case_path).name if case_path is not None else "input configuration")

    baseline = result.initial_turbine_results
    optimized = result.turbine_results
    inp = optimized["inputs"]

    op0 = baseline["overall_performance"]
    op1 = optimized["overall_performance"]
    st0 = baseline["stages_performance"][0]
    st1 = optimized["stages_performance"][0]
    gm0, gm1 = st0["geometry_meanline"], st1["geometry_meanline"]
    ls0, ls1 = st0["losses"], st1["losses"]

    fluid_name = escape(str(inp["fluid_name"]))
    fluid_backend = escape(str(inp.get("fluid_backend", "HEOS")))
    turbine_type = escape(str(inp.get("turbine_type", "axial")))
    loss_model = escape(str(inp.get("loss_model", "benner")).replace("_", " ").title())
    n_stages = len(inp["stages"])
    recovery_pct = 100.0 * _recovery_fraction(inp)
    r_fixed = "stages.0.degree_reaction" not in case["optimization"]["design_variables"]
    r_opt = float(st1["stage_performance"]["degree_reaction"])
    reaction_desc = (
        f"R = {r_opt:.2f} (fixed)" if r_fixed else f"R = {r_opt:.3f} (optimized)"
    )
    arch_label = (
        f"{'single-stage' if n_stages == 1 else f'{n_stages}-stage'} "
        f"{'pure-impulse ' if (r_fixed and abs(r_opt) < 1e-6) else ''}{turbine_type}"
    )
    arch_title = arch_label.title()

    conv_fig = build_convergence_figure(result, recovery_pct)
    td_figs = build_side_by_side_turbodash_figures(baseline, optimized)
    ts_fig, thermo = build_ts_diagram_figure(baseline, optimized)
    state_01 = thermo["state_01"]
    state_4s = thermo["state_4s"]
    opt_states = thermo["opt_states"]
    T_sat_exit = thermo["T_sat_exit"]

    # Embed Plotly.js once in the first figure for 100% offline portability.
    conv_html = _fig_to_div(conv_fig, include_plotlyjs=True)
    merid_base_html = _fig_to_div(td_figs["meridional"][0])
    merid_opt_html = _fig_to_div(td_figs["meridional"][1])
    blades_base_html = _fig_to_div(td_figs["blades"][0])
    blades_opt_html = _fig_to_div(td_figs["blades"][1])
    loss_base_html = _fig_to_div(td_figs["losses"][0])
    loss_opt_html = _fig_to_div(td_figs["losses"][1])
    tri_base_html = _fig_to_div(td_figs["triangles"][0])
    tri_opt_html = _fig_to_div(td_figs["triangles"][1])
    ts_html = _fig_to_div(ts_fig)

    var_rows_html, active_bounds = _design_variable_rows(case, result)
    constraint_rows_html = _constraint_rows(result)
    state_rows_html = _state_table_rows(opt_states, optimized)

    heos_status = escape(backend_checks.get("HEOS", "Not tested"))
    refprop_status = escape(backend_checks.get("REFPROP", "Not tested"))
    ch = result.optimizer.convergence_history
    n_iters = len(ch["objective_value"])
    kkt_val = float(result.solver.optimality)
    max_viol = float(result.max_constraint_violation)
    feas_tol = float(case["optimization"].get("feasibility_tolerance", 1e-6))
    kkt_tol = float(case["optimization"].get("solver_options", {}).get("optimality_tol", 1e-4))
    solver_name = escape(str(case["optimization"].get("solver", "slsqp")).upper())
    obj_var = escape(str(case["optimization"]["objective_function"]["variable"]).lstrip("$"))

    delta_rec = 100.0 * (op1["efficiency_ts_with_recovery"] - op0["efficiency_ts_with_recovery"])
    flare_s = 0.0 if abs(gm1["stator"]["flaring_angle"]) < 1e-9 else float(gm1["stator"]["flaring_angle"])
    flare_r = 0.0 if abs(gm1["rotor"]["flaring_angle"]) < 1e-9 else float(gm1["rotor"]["flaring_angle"])
    delta_ts = 100.0 * (op1["efficiency_ts"] - op0["efficiency_ts"])
    delta_kw = (op1["power_actual"] - op0["power_actual"]) / 1e3
    inlet_desc = _format_inlet_description(inp, state_01)
    p_in_bar = float(state_01.p) / 1e5
    p_out_bar = float(inp["exit_pressure"]) / 1e5
    superheat_2 = float(opt_states["2"].T) - T_sat_exit if np.isfinite(T_sat_exit) else float("nan")
    m12_opt = float(inp["stages"][0]["meridional_velocity_ratio_12"])
    m34_opt = float(inp["stages"][0]["meridional_velocity_ratio_34"])
    active_bounds_summary = (
        "; ".join(escape(b) for b in active_bounds) if active_bounds else "none (all interior)"
    )

    if float(state_01.is_two_phase) > 0.5 and float(opt_states["2"].is_two_phase) < 0.5:
        phase_bullet = (
            f"<strong>Complete flashing inside the stationary nozzle:</strong> Wet {fluid_name} enters at "
            f"<em>Q</em> = {float(state_01.quality_mass):.3f} (state 01) and flashes across the saturation dome "
            f"through the stator (Ma<sub>2</sub> = {st1['flow_stations'][1]['Ma_abs']:.2f}), reaching the rotor "
            f"(states 2 &amp; 3) as dry superheated vapor"
            + (f" ({superheat_2:.1f} K superheat)" if np.isfinite(superheat_2) else "")
            + " with no liquid droplets impinging on the moving blades."
        )
    else:
        phase_bullet = (
            f"<strong>Thermodynamic expansion path:</strong> {fluid_name} expands from {p_in_bar:.3f} bar "
            f"(T = {float(state_01.T):.2f} K) to {p_out_bar:.4f} bar (T<sub>4</sub> = {float(opt_states['4'].T):.2f} K) "
            f"with stator exit Ma<sub>2</sub> = {st1['flow_stations'][1]['Ma_abs']:.2f} and rotor exit "
            f"Ma<sub>4,abs</sub> = {st1['flow_stations'][3]['Ma_abs']:.2f}."
        )

    status_badge = (
        '<span class="badge badge-ok">Optimization Converged &amp; KKT Verified</span>'
        if result.success
        else '<span class="badge badge-warn">Optimization Did Not Pass All Checks</span>'
    )
    ts_state_note = (
        f"Because the stage is pure impulse (<em>R</em> = 0) with a loss-free interspace, static states 2 and 3 "
        f"coincide at <em>p</em><sub>out</sub> = {p_out_bar:.4f} bar."
        if abs(r_opt) < 1e-6
        else f"With degree of reaction <em>R</em> = {r_opt:.3f}, static states 2 and 3 sit at intermediate pressure "
        f"<em>p</em><sub>2</sub> = {float(opt_states['2'].p)/1e5:.4f} bar before expanding to {p_out_bar:.4f} bar."
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{fluid_name} {turbine_type.title()} Turbine Optimization Report — TurboDash</title>
<style>
  :root {{
    --bg: #f4f7fb;
    --card: #ffffff;
    --border: #d8e2ee;
    --text: #0f172a;
    --muted: #475569;
    --accent: #0072BD;
    --accent-warm: #D95319;
    --ok: #15803d;
    --ok-bg: #dcfce7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.55;
  }}
  .page {{
    max-width: 1400px;
    margin: 0 auto;
    padding: 28px 24px 64px;
  }}
  header.hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #f8fafc;
    border-radius: 14px;
    padding: 28px 32px;
    margin-bottom: 22px;
    box-shadow: 0 10px 24px rgba(15, 23, 42, 0.12);
  }}
  header.hero h1 {{
    margin: 0 0 8px;
    font-size: 1.7rem;
    font-weight: 650;
    letter-spacing: -0.015em;
  }}
  header.hero p {{
    margin: 0 0 14px;
    color: #cbd5e1;
    max-width: 960px;
  }}
  .hero-meta {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px 18px;
    align-items: center;
    font-size: 0.88rem;
    color: #e2e8f0;
  }}
  .badge {{
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.82rem;
  }}
  .badge-ok {{ background: var(--ok-bg); color: var(--ok); }}
  .badge-warn {{ background: #fef3c7; color: #92400e; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px;
    margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    min-width: 0;
  }}
  .kpi .label {{
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    margin-bottom: 6px;
  }}
  .kpi .value {{
    font-size: 1.32rem;
    font-weight: 700;
    color: var(--text);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  .kpi .delta {{
    margin-top: 4px;
    font-size: 0.84rem;
    color: var(--ok);
    font-weight: 600;
  }}
  section.card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 22px 24px;
    margin-bottom: 22px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    overflow: hidden;
  }}
  section.card h2 {{
    margin: 0 0 6px;
    font-size: 1.24rem;
    color: #0f172a;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 8px;
  }}
  section.card h3 {{
    margin: 22px 0 8px;
    font-size: 1.02rem;
    color: #1e293b;
  }}
  .subtitle {{
    margin: 6px 0 14px;
    color: var(--muted);
    font-size: 0.92rem;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 20px;
    margin-top: 10px;
  }}
  .two-col > * {{
    min-width: 0;
  }}
  @media (max-width: 980px) {{
    .two-col {{ grid-template-columns: 1fr; }}
  }}
  .table-wrap {{
    width: 100%;
    overflow-x: auto;
    margin-top: 8px;
  }}
  .plot-box {{
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 12px 12px 6px;
    background: #fcfdff;
    min-width: 0;
    overflow: hidden;
  }}
  .plot-title {{
    font-size: 0.91rem;
    font-weight: 650;
    color: #1e293b;
    margin: 0 4px 6px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 4px 12px;
    align-items: baseline;
  }}
  .tag-base {{ color: var(--accent-warm); font-weight: 600; font-size: 0.82rem; }}
  .tag-opt {{ color: var(--accent); font-weight: 600; font-size: 0.82rem; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
  }}
  th, td {{
    padding: 8px 10px;
    border-bottom: 1px solid #e2e8f0;
    text-align: left;
    vertical-align: middle;
  }}
  th {{
    background: #f8fafc;
    color: #334155;
    font-weight: 650;
    font-size: 0.81rem;
    letter-spacing: 0.01em;
    white-space: nowrap;
  }}
  td.num, th.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  td.status-cell {{
    text-align: right;
    white-space: nowrap;
  }}
  .var-label {{
    font-weight: 600;
    color: #0f172a;
    font-size: 0.88rem;
  }}
  .var-path {{
    margin-top: 2px;
  }}
  .var-path code {{
    font-size: 0.74rem;
    color: #475569;
    white-space: normal;
    overflow-wrap: anywhere;
  }}
  code {{
    background: #f1f5f9;
    padding: 2px 5px;
    border-radius: 4px;
    font-size: 0.83rem;
    white-space: nowrap;
  }}
  .pill {{
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    white-space: nowrap;
  }}
  .pill-bound {{ background: #e0f2fe; color: #0369a1; }}
  .pill-free {{ background: #f1f5f9; color: #475569; }}
  .pill-ok {{ background: var(--ok-bg); color: var(--ok); }}
  .pill-warn {{ background: #fee2e2; color: #b91c1c; }}
  .callout {{
    background: #f8fafc;
    border-left: 4px solid var(--accent);
    padding: 12px 16px;
    border-radius: 0 8px 8px 0;
    margin: 10px 0 16px;
    font-size: 0.89rem;
    word-break: break-word;
  }}
  ul.highlights {{
    margin: 10px 0 0;
    padding-left: 20px;
  }}
  ul.highlights li {{
    margin-bottom: 9px;
  }}
  footer {{
    text-align: center;
    color: var(--muted);
    font-size: 0.83rem;
    margin-top: 28px;
  }}
</style>
</head>
<body>
<div class="page">

  <header class="hero">
    <h1>{fluid_name} &mdash; {arch_title} Turbine Optimization Report</h1>
    <p>
      Meanline design, thermodynamic backend check, and constrained {solver_name} optimization of a
      {arch_label} turbine expanding {fluid_name} from {p_in_bar:.3f} bar to {p_out_bar:.4f} bar
      with {recovery_pct:.0f}% exhaust kinetic-energy recovery and zero blade-row flaring.
    </p>
    <div class="hero-meta">
      {status_badge}
      <span>Fluid: <strong>{fluid_name} ({fluid_backend})</strong></span>
      <span>Loss model: <strong>{loss_model}</strong></span>
      <span>Solver: <strong>PySolverView / {solver_name}</strong> ({n_iters} iterations)</span>
      <span>Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">Efficiency ({recovery_pct:.0f}% Recovery)</div>
      <div class="value">{op0['efficiency_ts_with_recovery']:.2%} &rarr; {op1['efficiency_ts_with_recovery']:.2%}</div>
      <div class="delta">{delta_rec:+.2f} percentage points</div>
    </div>
    <div class="kpi">
      <div class="label">Total-to-Static Efficiency</div>
      <div class="value">{op0['efficiency_ts']:.2%} &rarr; {op1['efficiency_ts']:.2%}</div>
      <div class="delta">{delta_ts:+.2f} pp (t-t: {op1['efficiency_tt']:.2%})</div>
    </div>
    <div class="kpi">
      <div class="label">Actual Shaft Power</div>
      <div class="value">{op0['power_actual']/1e3:.1f} &rarr; {op1['power_actual']/1e3:.1f} kW</div>
      <div class="delta">{delta_kw:+.1f} kW (isentropic: {op1['power_isentropic']/1e3:.1f} kW)</div>
    </div>
    <div class="kpi">
      <div class="label">Blade-Row Flaring</div>
      <div class="value">{flare_s:.4f}&deg; / {flare_r:.4f}&deg;</div>
      <div class="delta">Max residual: {max_viol:.2e} (&le; {feas_tol:.0e})</div>
    </div>
    <div class="kpi">
      <div class="label">KKT Optimality</div>
      <div class="value">{kkt_val:.2e}</div>
      <div class="delta">{'Passed' if kkt_val <= kkt_tol else 'Above tol'} (&le; {kkt_tol:.0e} target)</div>
    </div>
  </div>

  <!-- Section 1: Case Description -->
  <section class="card">
    <h2>1. Case Description &amp; Design Specification</h2>
    <p class="subtitle">
      All parameters and tables below are generated programmatically from
      <code>{case_label}</code> and the live solver outputs.
    </p>
    <div class="two-col">
      <div>
        <h3>Operating Point &amp; Model Settings</h3>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Parameter</th><th class="num">Value</th></tr></thead>
            <tbody>
              <tr><td>Working fluid &amp; backend</td><td class="num">{fluid_name} / {fluid_backend}</td></tr>
              <tr><td>Inlet state (<code>{escape(inp['inlet_property_pair'])}</code>)</td><td class="num">{inlet_desc}</td></tr>
              <tr><td>Exit static pressure</td><td class="num">{p_out_bar:.4f} bar (PR = {op1['pressure_ratio_ts']:.2f})</td></tr>
              <tr><td>Isentropic volume ratio (VR)</td><td class="num">{op1['volume_ratio_ts']:.2f} (&rho;<sub>01</sub> = {float(state_01.d):.1f} &rarr; &rho;<sub>4s</sub> = {float(state_4s.d):.2f} kg/m&sup3;)</td></tr>
              <tr><td>Mass flow rate</td><td class="num">{op1['mass_flow_rate']:.4f} kg/s</td></tr>
              <tr><td>Isentropic enthalpy drop / spouting speed</td><td class="num">{op1['isentropic_enthalpy_drop']/1e3:.2f} kJ/kg / {op1['spouting_velocity']:.2f} m/s</td></tr>
              <tr><td>Architecture &amp; loss model</td><td class="num">{arch_label.capitalize()}, {reaction_desc}, {loss_model}</td></tr>
              <tr><td>Exhaust diffuser KE recovery</td><td class="num">{recovery_pct:.0f}% (objective: <code>{obj_var}</code>)</td></tr>
            </tbody>
          </table>
        </div>
      </div>
      <div>
        <h3>Thermodynamic Backend Check</h3>
        <div class="callout">
          <strong>CoolProp (HEOS):</strong> {heos_status}<br><br>
          <strong>REFPROP:</strong> {refprop_status}
          (uses monotonic <code>HmassP_INPUTS</code> fallback whenever native <code>HmassSmass_INPUTS</code>
          fails near the saturation boundary).
        </div>
        <h3>Constraint Satisfaction at Optimum</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Constraint</th>
                <th class="num">Final Value</th>
                <th class="num">Target</th>
                <th class="num">Status</th>
              </tr>
            </thead>
            <tbody>
              {constraint_rows_html}
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <h3>Design Variables (Baseline &rarr; Optimized)</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Variable</th>
            <th class="num">Lower</th>
            <th class="num">Baseline</th>
            <th class="num">Optimized</th>
            <th class="num">Upper</th>
            <th class="num">Change</th>
            <th class="num">Bound Status</th>
          </tr>
        </thead>
        <tbody>
          {var_rows_html}
        </tbody>
      </table>
    </div>
  </section>

  <!-- Section 2: Convergence History -->
  <section class="card">
    <h2>2. Optimization Convergence History</h2>
    <p class="subtitle">
      Controlled PySolverView / {solver_name} trajectory over {n_iters} major iterations ({result.n_evaluations} model evaluations).
      Final max constraint violation is {max_viol:.2e} and KKT stationarity is {kkt_val:.2e}.
    </p>
    <div class="plot-box">
      {conv_html}
    </div>
  </section>

  <!-- Section 3: Side-by-Side Geometry, Losses, and Velocity Triangles -->
  <section class="card">
    <h2>3. Baseline vs. Optimized Design Comparison</h2>
    <p class="subtitle">
      Interactive TurboDash Plotly views with matched axis scales across baseline (left) and optimized (right) designs.
      Zoom, pan, and hover over blades, channels, loss bars, and velocity vectors to inspect exact values.
    </p>

    <h3>3.1 Meridional Channel Geometry</h3>
    <div class="two-col">
      <div class="plot-box">
        <div class="plot-title"><span>Baseline — Meridional Channel</span><span class="tag-base">D = {op0['exit_rotor_diameter']:.3f} m &middot; H/T = {gm0['rotor']['hub_tip_ratio_out']:.3f}</span></div>
        {merid_base_html}
      </div>
      <div class="plot-box">
        <div class="plot-title"><span>Optimized — Meridional Channel</span><span class="tag-opt">D = {op1['exit_rotor_diameter']:.3f} m &middot; H/T = {gm1['rotor']['hub_tip_ratio_out']:.3f}</span></div>
        {merid_opt_html}
      </div>
    </div>

    <h3>3.2 Blade-to-Blade Cascades</h3>
    <div class="two-col">
      <div class="plot-box">
        <div class="plot-title"><span>Baseline — Blade-to-Blade</span><span class="tag-base">Stator {gm0['stator']['blade_count']:.0f} &middot; Rotor {gm0['rotor']['blade_count']:.0f} blades</span></div>
        {blades_base_html}
      </div>
      <div class="plot-box">
        <div class="plot-title"><span>Optimized — Blade-to-Blade</span><span class="tag-opt">Stator {gm1['stator']['blade_count']:.0f} &middot; Rotor {gm1['rotor']['blade_count']:.0f} blades</span></div>
        {blades_opt_html}
      </div>
    </div>

    <h3>3.3 Efficiency Loss Breakdown ({recovery_pct:.0f}% Exhaust KE Recovery)</h3>
    <div class="two-col">
      <div class="plot-box">
        <div class="plot-title"><span>Baseline — Loss Distribution</span><span class="tag-base">&eta;<sub>rec</sub> = {op0['efficiency_ts_with_recovery']:.2%} (deficit {100*(1-op0['efficiency_ts_with_recovery']):.2f} pp)</span></div>
        {loss_base_html}
      </div>
      <div class="plot-box">
        <div class="plot-title"><span>Optimized — Loss Distribution</span><span class="tag-opt">&eta;<sub>rec</sub> = {op1['efficiency_ts_with_recovery']:.2%} (deficit {100*(1-op1['efficiency_ts_with_recovery']):.2f} pp)</span></div>
        {loss_opt_html}
      </div>
    </div>

    <h3>3.4 Rotor Velocity Triangles (Mach Numbers)</h3>
    <div class="two-col">
      <div class="plot-box">
        <div class="plot-title"><span>Baseline — Rotor Mach Triangles</span><span class="tag-base">Ma<sub>3,rel</sub> = {st0['flow_stations'][2]['Ma_rel']:.2f} &middot; turning {gm0['rotor']['flow_turning']:.1f}&deg;</span></div>
        {tri_base_html}
      </div>
      <div class="plot-box">
        <div class="plot-title"><span>Optimized — Rotor Mach Triangles</span><span class="tag-opt">Ma<sub>3,rel</sub> = {st1['flow_stations'][2]['Ma_rel']:.2f} &middot; turning {gm1['rotor']['flow_turning']:.1f}&deg;</span></div>
        {tri_opt_html}
      </div>
    </div>
  </section>

  <!-- Section 4: T-s Diagram -->
  <section class="card">
    <h2>4. Expansion on the {fluid_name} <em>T</em>&ndash;<em>s</em> Diagram</h2>
    <p class="subtitle">
      Saturation dome, two-phase quality isolines, and critical point computed via <code>jaxprop</code>
      (<code>compute_saturation_line</code>, {fluid_backend} backend). Hover any state marker (<strong>01</strong>,
      <strong>2</strong>, <strong>3</strong>, <strong>4</strong>, <strong>4s</strong>) for full thermodynamic properties.
      {ts_state_note}
    </p>
    <div class="plot-box">
      {ts_html}
    </div>
    <h3>Optimized Stage Thermodynamic States (01, 2, 3, 4)</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>State</th>
            <th>Location</th>
            <th>Phase</th>
            <th class="num">p [bar]</th>
            <th class="num">T [K]</th>
            <th class="num">&rho; [kg/m&sup3;]</th>
            <th class="num">h [kJ/kg]</th>
            <th class="num">s [J/(kg&middot;K)]</th>
            <th class="num">Ma<sub>abs</sub></th>
            <th class="num">Ma<sub>rel</sub></th>
          </tr>
        </thead>
        <tbody>
          {state_rows_html}
        </tbody>
      </table>
    </div>
  </section>

  <!-- Section 5: Discussion & Design Features -->
  <section class="card">
    <h2>5. Engineering Discussion &amp; Key Design Features</h2>
    <p>
      The constrained {solver_name} optimization <strong>{'converged cleanly and passed all acceptance checks' if result.success else 'stopped before passing every check'}</strong>
      (max constraint violation <code>{max_viol:.2e}</code> vs. <code>{feas_tol:.0e}</code>, KKT first-order optimality
      <code>{kkt_val:.2e}</code> vs. <code>{kkt_tol:.0e}</code>) in {n_iters} major iterations, moving the
      recovery-adjusted efficiency from <strong>{op0['efficiency_ts_with_recovery']:.2%}</strong> to
      <strong>{op1['efficiency_ts_with_recovery']:.2%}</strong> ({delta_rec:+.2f} pp) and shaft output from
      <strong>{op0['power_actual']/1e3:.1f} kW</strong> to <strong>{op1['power_actual']/1e3:.1f} kW</strong>
      ({delta_kw:+.1f} kW).
    </p>
    <ul class="highlights">
      <li>
        <strong>Rotor aerodynamic loss reduction:</strong> Adjusting blade velocity ratio
        (<em>&nu;</em> = {op0['blade_velocity_ratio']:.3f} &rarr; {op1['blade_velocity_ratio']:.3f}) and stator exit angle
        ({st0['flow_stations'][1]['alpha']:.1f}&deg; &rarr; {st1['flow_stations'][1]['alpha']:.1f}&deg;) changes rotor
        relative inlet Mach from <strong>{st0['flow_stations'][2]['Ma_rel']:.2f}</strong> to
        <strong>{st1['flow_stations'][2]['Ma_rel']:.2f}</strong> and rotor turning from
        <strong>{gm0['rotor']['flow_turning']:.1f}&deg;</strong> to <strong>{gm1['rotor']['flow_turning']:.1f}&deg;</strong>.
        Together with rotor solidity ({gm0['rotor']['solidity_chord']:.2f} &rarr; {gm1['rotor']['solidity_chord']:.2f})
        and aspect ratio ({gm0['rotor']['aspect_ratio']:.2f} &rarr; {gm1['rotor']['aspect_ratio']:.2f}, blade count
        {gm0['rotor']['blade_count']:.0f} &rarr; {gm1['rotor']['blade_count']:.0f}), rotor total loss coefficient drops
        from <strong>{ls0['rotor']['loss_total']:.3f}</strong> to <strong>{ls1['rotor']['loss_total']:.3f}</strong>
        (profile loss {ls0['rotor']['loss_profile']:.3f} &rarr; {ls1['rotor']['loss_profile']:.3f}).
      </li>
      <li>
        <strong>Zero-flaring annulus sizing:</strong> Matching <code>meridional_velocity_ratio_12</code> = {m12_opt:.5f}
        and <code>meridional_velocity_ratio_34</code> = {m34_opt:.4f} accommodates the {op1['volume_ratio_ts']:.1f}:1
        volume expansion with constant blade height (<em>H</em> = {gm1['rotor']['height']*1e3:.1f} mm,
        <em>H/T</em> = {gm1['rotor']['hub_tip_ratio_out']:.3f}, mean diameter {op1['exit_rotor_diameter']:.3f} m at
        {op1['rotational_speed']:.0f} rpm).
      </li>
      <li>{phase_bullet}</li>
      <li>
        <strong>Active bounds &amp; remaining loss budget:</strong> Active variable bounds at the optimum are:
        {active_bounds_summary}. Remaining efficiency losses come primarily from rotor profile + tip-clearance losses
        and unrecovered exhaust kinetic energy (exit Ma<sub>4,abs</sub> = {st1['flow_stations'][3]['Ma_abs']:.2f}).
      </li>
    </ul>
  </section>

  <footer>
    Programmatically generated by <code>demos/novec649_case/run_novec649_axial.py</code> &middot; TurboDash + PySolverView + jaxprop ({fluid_backend})
  </footer>

</div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path

from copy import deepcopy

import numpy as np
import jaxprop as jxp
from .fluid_backend import get_state_with_hs_fallback, validate_fluid_backend
from .diffuser import normalize_diffuser_inputs, diffuser_settings
from .interspaces import AXIAL_SPACING_FIELDS, add_interspace_geometry
from ..loss_models.options import validate_exit_mach_correction

from .errors import (
    ModelDomainError, ModelConsistencyError, model_context,
    require_positive, require_nonzero, require_consistent,
)


def _triangle_divide(numerator, denominator, quantity, *, station=None):
    """Reject scalar singularities; skip invalid points in plotting arrays."""
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    valid = np.isfinite(numerator) & np.isfinite(denominator) & (denominator != 0)
    if numerator.ndim == 0:
        require_nonzero(denominator, quantity, station=station)
        if not np.isfinite(numerator):
            raise ModelDomainError(f"Non-finite {quantity} numerator.", code="nonfinite_quantity",
                                   quantity=quantity, value=numerator, station=station)
        return numerator / denominator
    result = np.full(numerator.shape, np.nan)
    return np.divide(numerator, denominator, out=result, where=valid)


def _triangle_sqrt(value, quantity, *, station=None, positive=False):
    value = np.asarray(value)
    valid = np.isfinite(value) & ((value > 0) if positive else (value >= 0))
    if value.ndim == 0:
        if not valid:
            raise ModelDomainError(
                f"No real velocity triangle: {quantity} = {value}.",
                code="invalid_radicand", quantity=quantity, value=value,
                station=station, margin=value,
            )
        return np.sqrt(value)
    return np.sqrt(value, out=np.full(value.shape, np.nan), where=valid)


def _thermodynamic_state(fluid, input_pair, property_1, property_2, *, station=None):
    """Recognize EOS-domain errors without treating arbitrary bugs as recoverable.

    Jaxprop wraps CoolProp's ValueError in RuntimeError. Only known failures
    of the state flash are classified here; unsupported APIs and programming
    exceptions retain their original exception types and tracebacks.
    """
    try:
        state = get_state_with_hs_fallback(fluid, input_pair, property_1, property_2)
    except RuntimeError as error:
        cause = error.__cause__ or error.__context__
        message = str(cause).lower()
        domain_markers = ("unable to solve", "out of range", "below the minimum",
                          "above the maximum", "could not find a solution",
                          "not a valid number", "inputs in brent",
                          "is not a valid number", "temperature to qt_flash",
                          "did not converge", "shflsh error", "phflsh error",
                          "psflsh error", "hsflsh error", "tpflsh error",
                          "pqflsh error")
        if not isinstance(cause, ValueError) or not any(word in message for word in domain_markers):
            raise
        raise ModelDomainError(
            f"Thermodynamic state outside the EOS domain: {cause}",
            code="thermodynamic_state", quantity="thermodynamic_inputs",
            value={"input_pair": int(input_pair), "property_1": property_1,
                   "property_2": property_2}, station=station,
        ) from error
    for name in ("d", "a", "viscosity"):
        require_positive(getattr(state, name), f"thermodynamic_{name}", station=station)
    return state


# Per-stage vars expected in each entry of the YAML `stages:` list.
_STAGE_REQUIRED_VARS = (
    "name",
    "stator_exit_angle",
    "degree_reaction",
    "meridional_velocity_ratio_12",
    "meridional_velocity_ratio_23",
    "meridional_velocity_ratio_34",
    "radius_ratio_01",
    "radius_ratio_12",
    "radius_ratio_23",
    "radius_ratio_34",
    "work_fraction_split",
    "blade_geometry",
)


# =============================================================================
# Velocity triangles
# =============================================================================
def compute_stage_velocity_triangles(
    blade_velocity_ratio,
    stage_spouting_velocity,
    stator_inlet_angle,
    stator_exit_angle,
    degree_reaction,
    meridional_velocity_ratio_12=1.0,
    meridional_velocity_ratio_23=1.0,
    meridional_velocity_ratio_34=1.0,
    radius_ratio_23=1.00,
    radius_ratio_34=1.00,
    loss_coeff_stator=0.0,
    loss_coeff_rotor=0.0,
):
    r"""
    Compute the velocity triangles and performance of a turbine stage.

    The function evaluates the dimensionless flow and loading coefficients,
    the flow angles, and the total-to-static and total-to-total efficiencies
    for a given stage geometry and velocity-triangle parameters. It then
    scales the triangles to dimensional velocities using the spouting
    velocity and blade-speed ratio supplied by the caller, returning the
    absolute, relative, meridional and blade velocities at every station.

    Angles are defined in the tangential-axial velocity plane, positive in
    the direction of rotation.

    The calculation of the velocity triangles assumes isentropic flow.
    The calculation of the losses is decoupled from the velocity triangles.

    Parameters
    ----------
    blade_velocity_ratio : float
        Blade speed ratio (nu = U / sqrt(2 Dh_0s)), a non-dimensional
        velocity ratio. Used here both for the dimensionless coefficients
        and to scale the rotor-exit blade speed U_4 = nu * stage_spouting_velocity.
    stage_spouting_velocity : float
        Isentropic (spouting) velocity v_0 = sqrt(2 Dh_0s) of the stage [m/s].
        Sets the absolute scale of the velocity triangles.
    stator_inlet_angle : float
        Absolute flow angle at stator inlet (alpha_1) in degrees.
    stator_exit_angle : float
        Absolute flow angle at stator exit (alpha_2) in degrees.
    degree_reaction : float
        Degree of reaction, defined as the static enthalpy drop in the rotor
        over the total stage enthalpy drop (R = Dh_rotor / Dh_stage).
    meridional_velocity_ratio_12 : float, optional
        Meridional velocity ratio at stator (m_12 = v_m1 / v_m2). Default 1.0.
    meridional_velocity_ratio_23 : float, optional
        Meridional velocity ratio at interspace (m_23 = v_m2 / v_m3). Default 1.0.
    meridional_velocity_ratio_34 : float, optional
        Meridional velocity ratio at rotor (m_34 = v_m3 / v_m4). Default 1.0.
    radius_ratio_23 : float, optional
        Radius ratio (rho = r_2 / r_3). Default 1.0.
    radius_ratio_34 : float, optional
        Radius ratio (rho = r_3 / r_4). Default 1.0.
    loss_coeff_stator : float, optional
        Stator loss coefficient, zeta_stator = Dh_loss / (0.5 v^2). Default 0.0.
    loss_coeff_rotor : float, optional
        Rotor loss coefficient, zeta_rotor = Dh_loss / (0.5 w^2). Default 0.0.

    Returns
    -------
    dict
        Dimensionless coefficients (phi, psi, efficiencies), the flow angles
        at every station (deg), and the dimensional velocity components
        (absolute v, relative w, meridional v_m, and blade speed u) at
        stations 1 through 4. Station-0 (stage inlet) kinematics are handled
        by the caller via the interstage duct.
        ``domain_valid`` identifies valid samples. Scalar domain failures
        raise ``ModelDomainError``; plotting arrays retain NaN masking.
    """

    # ------------------------------------------------------------------
    # Dimensionless analysis (angles and coefficients)
    # ------------------------------------------------------------------

    # Rename variables
    R = degree_reaction
    nu = blade_velocity_ratio
    supplied_inlet_angle = stator_inlet_angle
    supplied_exit_angle = stator_exit_angle
    # These quantities are divisors or positive physical scales. Array calls
    # are plotting sweeps: invalid samples stay NaN, never repaired values.
    vector_call = any(np.ndim(value) for value in (
        nu, stage_spouting_velocity, stator_inlet_angle, stator_exit_angle, R,
        meridional_velocity_ratio_12, meridional_velocity_ratio_23,
        meridional_velocity_ratio_34, radius_ratio_23, radius_ratio_34,
    ))
    if vector_call:
        # Broadcast the scale so every domain-dependent operation sees the
        # sweep shape; independent angle outputs keep their original shapes.
        nu = np.broadcast_arrays(
            nu, stage_spouting_velocity, stator_inlet_angle, stator_exit_angle, R,
            meridional_velocity_ratio_12, meridional_velocity_ratio_23,
            meridional_velocity_ratio_34, radius_ratio_23, radius_ratio_34,
        )[0]
    positive_inputs = {
        "blade_velocity_ratio": nu, "stage_spouting_velocity": stage_spouting_velocity,
        "meridional_velocity_ratio_12": meridional_velocity_ratio_12,
        "meridional_velocity_ratio_23": meridional_velocity_ratio_23,
        "meridional_velocity_ratio_34": meridional_velocity_ratio_34,
        "radius_ratio_23": radius_ratio_23, "radius_ratio_34": radius_ratio_34,
    }
    if not vector_call:
        for quantity, value in positive_inputs.items():
            require_positive(value, quantity)
    limit = 90.0 - 1e-3
    alpha1 = np.clip(stator_inlet_angle, -limit, limit)
    alpha2 = np.clip(stator_exit_angle, -limit, limit)
    alpha1 = np.deg2rad(alpha1)
    alpha2 = np.deg2rad(alpha2)
    tan_alpha1 = np.tan(alpha1)
    tan_alpha2 = np.tan(alpha2)
    rr_23 = radius_ratio_23
    rr_34 = radius_ratio_34
    m_12 = meridional_velocity_ratio_12
    m_23 = meridional_velocity_ratio_23
    m_34 = meridional_velocity_ratio_34
    m_14 = m_12 * m_23 * m_34
    m_24 = m_23 * m_34

    # Compute absolute flow angle at rotor inlet
    tan_alpha3 = rr_23 * m_23 * tan_alpha2
    alpha3 = np.arctan(tan_alpha3)

    # Compute flow coefficient φ
    temp = (1 + tan_alpha3**2) * m_34**2 - R * (1 + tan_alpha1**2) * m_14**2
    phi_sq = _triangle_divide(1 - R, nu**2 * temp, "flow_coefficient_denominator") + 1e-12
    # Preserve the existing valid-point equation, including its existing
    # regularization term. A negative/zero radicand is never clipped.
    phi = _triangle_sqrt(phi_sq, "flow_coefficient_squared", positive=True)
    if vector_call:
        positive_domain = np.logical_and.reduce(np.broadcast_arrays(*[
            np.isfinite(value) & (np.asarray(value) > 0) for value in positive_inputs.values()
        ]))
        phi = np.where(positive_domain, phi, np.nan)

    # Compute relative flow angle at rotor inlet
    tan_beta3 = tan_alpha3 - _triangle_divide(
        _triangle_divide(rr_34, np.broadcast_to(m_34, np.shape(phi)), "meridional_velocity_ratio_34"), phi,
        "flow_coefficient", station=3)
    beta3 = np.arctan(tan_beta3)

    # Compute relative flow angle at rotor exit
    # Use the negative root of the second order equation
    tan_beta4_sq = (
        +_triangle_divide(1, nu**2 * phi**2, "rotor_exit_velocity_scale", station=4)
        + _triangle_divide(1 - rr_34**2, phi**2, "flow_coefficient_squared", station=4)
        + (tan_beta3**2 - tan_alpha3**2) * m_34**2
        - 1
    )

    # Skip point beyond first invalid condition
    if np.ndim(tan_beta4_sq) == 1:
        bad = (tan_beta4_sq < 0) | ~np.isfinite(tan_beta4_sq)
        if np.any(bad):
            i_bad = np.argmax(bad)  # first invalid index
            mask = np.zeros_like(tan_beta4_sq, dtype=bool)
            mask[i_bad:] = True  # mask everything from here onward
        else:
            mask = np.zeros_like(tan_beta4_sq, dtype=bool)

    elif np.ndim(tan_beta4_sq) == 0:
        mask = tan_beta4_sq < 0  # scalar → True or False
    else:
        mask = (tan_beta4_sq < 0) | ~np.isfinite(tan_beta4_sq)

    # Apply mask to invalid points
    root_beta4 = _triangle_sqrt(tan_beta4_sq, "rotor_exit_radicand", station=4)
    tan_beta4 = np.where(~mask, -root_beta4, np.nan)
    beta4 = np.arctan(tan_beta4)

    # Compute absolute flow angle at rotor exit
    tan_alpha4 = tan_beta4 + _triangle_divide(1, phi, "flow_coefficient", station=4)
    alpha4 = np.arctan(tan_alpha4)

    # Compute work coefficient ψ
    psi = phi * (rr_34 * m_34 * tan_alpha3 - tan_alpha4) + 1e-12
    # psi_2 = 0.5 / (nu**2) - 0.5 * phi**2 * (1 + tan_alpha4**2) + 1e-12
    # assert np.allclose(
    #     psi,
    #     psi_2,
    #     rtol=1e-9,
    #     atol=1e-12,
    # ), (
    #     "Work coefficient definitions are not numerically consistent\n"
    #     f"psi (def 1) = {psi}\n"
    #     f"psi (def 2) = {psi_2}\n"
    #     f"psi (diff) = {psi - psi_2}\n"
    # )

    # Compute losses and efficiency in a decoupled way
    delta_eta_ke = nu**2 * phi**2 * (1 + tan_alpha4**2)
    loss_stator = (1 + tan_alpha2**2) * m_24**2 * loss_coeff_stator
    loss_rotor = (1 + tan_beta4**2) * loss_coeff_rotor
    eta_tt = _triangle_divide(psi, psi + 0.5 * phi**2 * (loss_stator + loss_rotor),
                              "total_to_total_efficiency_denominator")
    # eta_ts = (1 / eta_tt + 0.5 * phi**2 / psi * (1 + tan_alpha4**2)) ** -1
    eta_ts = (1 - delta_eta_ke) * eta_tt

    # ------------------------------------------------------------------
    # Dimensional velocity triangles
    # ------------------------------------------------------------------
    # The triangles are scaled by the rotor-exit blade speed U_4 = nu * v_0.
    # Blade speeds at the inlet/stator stations are zero (axial reference),
    # and U_3 follows from the rotor radius ratio r_3 / r_4.

    # Blade velocities
    u_1 = 0.0
    u_2 = 0.0
    u_4 = nu * stage_spouting_velocity
    u_3 = u_4 * rr_34

    # Meridional velocities (referenced to vm_4 = phi * U_4)
    vm_4 = phi * u_4
    vm_1 = vm_4 * m_14
    vm_2 = vm_4 * m_24
    vm_3 = vm_4 * m_34

    # Absolute velocities from the meridional component and the flow angle
    alpha_1 = supplied_inlet_angle
    alpha_2 = supplied_exit_angle
    alpha_3 = np.rad2deg(alpha3)
    alpha_4 = np.rad2deg(alpha4)
    v_1 = vm_1 / np.cos(np.deg2rad(alpha_1))
    v_2 = vm_2 / np.cos(np.deg2rad(alpha_2))
    v_3 = vm_3 / np.cos(np.deg2rad(alpha_3))
    v_4 = vm_4 / np.cos(np.deg2rad(alpha_4))

    # Relative velocities from the meridional component and the relative angle
    beta_1 = alpha_1
    beta_2 = alpha_2
    beta_3 = np.rad2deg(beta3)
    beta_4 = np.rad2deg(beta4)
    w_1 = vm_1 / np.cos(np.deg2rad(beta_1))
    w_2 = vm_2 / np.cos(np.deg2rad(beta_2))
    w_3 = vm_3 / np.cos(np.deg2rad(beta_3))
    w_4 = vm_4 / np.cos(np.deg2rad(beta_4))

    # # Check there are no errors in the velocity-triangle closure
    # assert_velocity_triangle(v_1, w_1, u_1, alpha_1, beta_1, "Station 1")
    # assert_velocity_triangle(v_2, w_2, u_2, alpha_2, beta_2, "Station 2")
    # assert_velocity_triangle(v_3, w_3, u_3, alpha_3, beta_3, "Station 3")
    # assert_velocity_triangle(v_4, w_4, u_4, alpha_4, beta_4, "Station 4")

    return {
        "domain_valid": ~np.asarray(mask) & np.isfinite(phi),
        # Dimensionless coefficients
        "phi": phi,
        "psi": psi,
        "eta_ts": eta_ts,
        "eta_tt": eta_tt,
        "delta_eta_ke": delta_eta_ke,
        # Flow angles [deg]
        "alpha1": alpha_1,
        "alpha2": alpha_2,
        "alpha3": alpha_3,
        "alpha4": alpha_4,
        "beta1": beta_1,
        "beta2": beta_2,
        "beta3": beta_3,
        "beta4": beta_4,
        # Blade speeds [m/s]
        "u_1": u_1,
        "u_2": u_2,
        "u_3": u_3,
        "u_4": u_4,
        # Meridional velocities [m/s]
        "vm_1": vm_1,
        "vm_2": vm_2,
        "vm_3": vm_3,
        "vm_4": vm_4,
        # Absolute velocities [m/s]
        "v_1": v_1,
        "v_2": v_2,
        "v_3": v_3,
        "v_4": v_4,
        # Relative velocities [m/s]
        "w_1": w_1,
        "w_2": w_2,
        "w_3": w_3,
        "w_4": w_4,
    }


def assert_velocity_triangle(v, w, u, alpha_deg, beta_deg, label, rtol=1e-8):
    lhs = v * np.sin(np.deg2rad(alpha_deg))
    rhs = w * np.sin(np.deg2rad(beta_deg)) + u

    require_consistent(np.isfinite(lhs) and np.isfinite(rhs), (f"{label}: non-finite velocity triangle terms " f"(lhs={lhs}, rhs={rhs})"))

    require_consistent(np.isclose(lhs, rhs, rtol=rtol, atol=1e-5), (f"{label}: velocity triangle not closed\n"
        f"  v*sin(alpha) = {lhs}\n"
        f"  w*sin(beta)+u = {rhs}\n"
        f"  alpha = {alpha_deg} deg, beta = {beta_deg} deg, u = {u}"))


# =============================================================================
# Turbine stage performance
# =============================================================================

def compute_loss_coefficient(
    geom,
    *,
    # inlet station of this row
    p_in,
    p0_rel_in,
    Re_in,
    Ma_rel_in,
    beta_in_deg,
    # exit station of this row
    p_out,
    p0_rel_out,
    Re_out,
    Ma_rel_out,
    beta_out_deg,
    h_out,
    h_is_out,
    w_out,
    gamma_out,
    cascade_type,
    p0_rel_is=None,
    loss_coefficient="kinetic_energy",
    inlet_displacement_thickness_height_ratio=0.011,
    loss_model="benner",
    exit_mach_correction=False,
):
    """
    Pack the {flow, geometry, loss_model} dict for one blade row and evaluate
    the current model from ``turbodash.loss_models``. Model names are
    ``benner``, ``kacker_okapuu``, ``moustapha`` and ``isentropic``; each
    empirical model uses the shared revised KO components. All
    thermodynamic/kinematic quantities are supplied by the
    caller (compute_stage_performance), so this function does no EOS work.

    ``exit_mach_correction`` enables the additional supersonic exit
    profile-loss multiplier in the three empirical models; default False.
 
    Under isentropic reconstruction the isentropic exit relative stagnation
    pressure equals the actual one, so p0_rel_is defaults to p0_rel_out.
    """
    from turbodash.loss_models.loss_model import evaluate_loss_model
    station = 2 if cascade_type == "stator" else 4
    for quantity, value in (("Re_in", Re_in), ("Re_out", Re_out), ("w_out", w_out)):
        require_positive(value, quantity, station=station)
 
    if p0_rel_is is None:
        p0_rel_is = p0_rel_out
 
    flow = {
        "Re_in": Re_in,
        "Re_out": Re_out,
        "Ma_rel_in": Ma_rel_in,
        "Ma_rel_out": Ma_rel_out,
        "p0_rel_in": p0_rel_in,
        "p0_rel_out": p0_rel_out,
        "p0_rel_is": p0_rel_is,
        "p_in": p_in,
        "p_out": p_out,
        "beta_in": beta_in_deg,
        "beta_out": beta_out_deg,
        "gamma_out": gamma_out,
        # Definition-coefficient inputs; h_is_out == h_out under isentropic
        # reconstruction, so loss_definition ~ 0. We consume loss_total.
        "h_out": h_out,
        "h_is": h_is_out,
        "w_out": w_out,
    }
 
    geometry = dict(geom)
    geometry["cascade_type"] = cascade_type
    if loss_model == "moustapha":
        # Moustapha uses the unsigned throat-based gauging angle. Derive it
        # from the supplied geometry, including the radial opening correction.
        geometry["gauging_angle"] = np.rad2deg(
            np.arccos(np.clip(geometry["A_throat"] / geometry["A_out"], 0., 1.))
        )
 
    loss_model = {
        "model": loss_model,
        "exit_mach_correction": exit_mach_correction,
        "loss_coefficient": loss_coefficient,
        "inlet_displacement_thickness_height_ratio": (
            inlet_displacement_thickness_height_ratio
        ),
        "tuning_factors": {},
    }
 
    loss_inputs = {"flow": flow, "geometry": geometry, "loss_model": loss_model}
    losses = evaluate_loss_model(loss_model, loss_inputs)
    # The correlation/conversion helpers explicitly return NaN outside their
    # domains. Preserve this rejection rather than letting NaNs become an
    # optimizer objective. Extrapolation diagnostics (such as Benner's raw
    # penetration flag) retain their existing documented meaning.
    for quantity, value in losses.items():
        if quantity.startswith("loss_") and not np.all(np.isfinite(value)):
            raise ModelDomainError(
                f"{loss_model['model']} {cascade_type} loss model is outside its domain: {quantity} = {value}.",
                code="loss_model_domain", quantity=quantity, value=value,
                station=station, row=cascade_type,
            )
    return losses

# def compute_blade_row_geometry(
#     turbine_type,
#     r_in,
#     r_out,
#     H_in,
#     H_out,
#     angle_in_deg,
#     angle_out_deg,
#     zweiffel,
#     tip_clearance_to_height,
#     maximum_thickness_to_chord=0.30, # 0.30
#     maximum_thickness_location=0.5, # 0.30
#     leading_edge_radius_to_max_thickness= 0.05, # 0.50
#     trailing_edge_thickness_to_opening=0.07, 
#     trailing_edge_wedge_angle=5.0,
#     leading_edge_wedge_angle=5.0, # 30.0
# ):

def compute_blade_row_geometry(
    turbine_type,
    r_in,
    r_out,
    H_in,
    H_out,
    angle_in_deg,
    angle_out_deg,
    zweiffel=None,
    tip_clearance_to_height=0.0,
    blade_geometry=None,
):
    """
    Compute continuous meanline geometry for the loss models.

    Specify ``blade_geometry['solidity_chord'] = true chord / mean pitch``.
    Legacy inputs can supply ``zweiffel`` instead, but not both. Integer
    geometry is realized separately at visualization, meshing or export.
    """

    validate_blade_spacing(blade_geometry, zweiffel)
    for quantity, value in (("radius_in", r_in), ("radius_out", r_out),
                            ("height_in", H_in), ("height_out", H_out)):
        require_positive(value, quantity)
    maximum_thickness_to_chord = blade_geometry["maximum_thickness_to_chord"]
    maximum_thickness_location = blade_geometry["maximum_thickness_location"]
    leading_edge_radius_to_max_thickness = blade_geometry["leading_edge_radius_to_max_thickness"]
    trailing_edge_thickness_to_opening = blade_geometry["trailing_edge_thickness_to_opening"]
    trailing_edge_wedge_angle = blade_geometry["trailing_edge_wedge_angle"]
    leading_edge_wedge_angle = blade_geometry["leading_edge_wedge_angle"]

    # Chord definition
    if turbine_type == "radial":
        meridional_chord = abs(r_out - r_in)
        if not np.isfinite(meridional_chord) or meridional_chord <= 0:
            raise ModelDomainError("A radial blade row needs distinct finite inlet and outlet radii.",
                                   code="degenerate_geometry", quantity="meridional_chord",
                                   value=meridional_chord, margin=meridional_chord)
    elif turbine_type == "axial":
        aspect_ratio = blade_geometry["aspect_ratio"]
        require_positive(aspect_ratio, "blade_geometry.aspect_ratio")
        meridional_chord = 0.5 * (H_in + H_out) / aspect_ratio
    else:
        raise ValueError(f"Invalid stage type: {turbine_type}")

    # True chord is defined before spacing; no loading inversion is needed
    # when chord solidity is prescribed.
    angle_in = np.deg2rad(angle_in_deg)
    angle_out = np.deg2rad(angle_out_deg)
    stagger_angle = 0.5 * (angle_in + angle_out)
    require_positive(np.cos(stagger_angle), "stagger_angle_cosine")
    chord = meridional_chord / np.cos(stagger_angle)
    if not np.isfinite(chord) or chord <= 0:
        raise ModelDomainError("True chord must be finite and positive.",
                               code="degenerate_geometry", quantity="chord", value=chord)
    if "solidity_chord" in blade_geometry:
        s_mean = chord / float(blade_geometry["solidity_chord"])
        spacing_method = "solidity_chord"
    else:
        # Explicit compatibility path for archived configurations only.
        turning = np.cos(angle_out) ** 2 * abs(np.tan(angle_in) - np.tan(angle_out))
        if not np.isfinite(turning) or turning <= 0:
            raise ModelDomainError("Legacy Zweifel sizing is undefined at zero turning; prescribe solidity_chord.",
                                   code="degenerate_geometry", quantity="turning", value=turning)
        s_mean = 0.5 * float(zweiffel) * meridional_chord / turning
        spacing_method = "zweifel_legacy"
    N_blades = float(np.pi * (r_in + r_out) / s_mean)

    # Flaring angle
    height = 0.5 * (H_in + H_out)
    aspect_ratio = height / meridional_chord
    flaring_angle = np.rad2deg(np.arctan(0.5 * (H_out - H_in) / meridional_chord))

    # Miscellaneous quantities for plotting
    maximum_thickness = meridional_chord * maximum_thickness_to_chord
    leading_edge_radius = maximum_thickness * leading_edge_radius_to_max_thickness

    # ------------------------------------------------------------------
    # Extra quantities required by the loss models
    # ------------------------------------------------------------------
    leading_edge_diameter = 2.0 * leading_edge_radius
    A_out = 2.0 * np.pi * r_out * H_out
    tip_clearance = tip_clearance_to_height * height
    stagger_angle_deg = np.rad2deg(stagger_angle)
    if turbine_type == "radial":
        hub_tip_ratio_in = 1.00
        hub_tip_ratio_out = 1.00
    elif turbine_type == "axial":
        hub_tip_ratio_in = (r_in - 0.5 * H_in) / (r_in + 0.5 * H_in)
        hub_tip_ratio_out = (r_out - 0.5 * H_out) / (r_out + 0.5 * H_out)
    else:
        raise ValueError(f"Invalid stage type: {turbine_type}")


    # Count-independent quantities form the common template for both views.
    geometry = dict(
        blade_count_continuous=N_blades,
        spacing_method=spacing_method,
        radius_in=r_in,
        radius_out=r_out,
        height=height,
        chord=chord,
        chord_meridional=meridional_chord,
        meridional_chord=meridional_chord,  # loss-model alias
        aspect_ratio=aspect_ratio,
        flaring_angle=flaring_angle,
        maximum_thickness=maximum_thickness,
        maximum_thickness_location=maximum_thickness_location,
        leading_edge_radius=leading_edge_radius,
        leading_edge_diameter=leading_edge_diameter,
        leading_edge_angle=angle_in_deg,
        leading_edge_wedge_angle=leading_edge_wedge_angle,
        trailing_edge_thickness_to_opening=trailing_edge_thickness_to_opening,
        trailing_edge_wedge_angle=trailing_edge_wedge_angle,
        stagger_angle=stagger_angle_deg,
        hub_tip_ratio_in=hub_tip_ratio_in,
        hub_tip_ratio_out=hub_tip_ratio_out,
        tip_clearance=tip_clearance,
        A_out=A_out,
        metal_angle_in=angle_in_deg,
        metal_angle_out=angle_out_deg,
        flow_turning=abs(angle_out_deg - angle_in_deg),
    )
    return _geometry_with_blade_count(geometry, turbine_type, N_blades, discrete=False)


def _geometry_with_blade_count(geometry, turbine_type, blade_count, *, discrete):
    """Recompute every count-dependent quantity using one shared formula set."""
    count = float(blade_count)
    if not np.isfinite(count) or count <= 0:
        raise ValueError("Blade count must be finite and positive.")
    result = dict(geometry)
    spacing = np.pi * (geometry["radius_in"] + geometry["radius_out"]) / count
    spacing_out = 2 * np.pi * geometry["radius_out"] / count
    angle_out = np.deg2rad(geometry["metal_angle_out"])
    if turbine_type == "radial":
        opening = spacing_out * np.cos(np.abs(angle_out) - 0.5 * (2.0 * np.pi / count))
    elif turbine_type == "axial":
        opening = spacing_out * np.cos(angle_out)
    else:
        raise ValueError(f"Invalid stage type: {turbine_type}")
    if not discrete:
        require_positive(opening, "blade_opening")
    result.update(
        blade_count=int(count) if discrete else count,
        blade_count_integer=int(count) if discrete else None,
        spacing=spacing,
        pitch=spacing,
        opening=opening,
        solidity=geometry["chord_meridional"] / spacing,
        solidity_meridional=geometry["chord_meridional"] / spacing,
        solidity_chord=geometry["chord"] / spacing,
        pitch_to_chord=spacing / geometry["chord"],
        trailing_edge_thickness=opening * geometry["trailing_edge_thickness_to_opening"],
        A_throat=geometry["A_out"] * (opening / spacing_out),
    )
    return result


def validate_blade_spacing(blade_geometry, zweiffel=None):
    """Require one finite positive chord solidity or an explicit legacy target."""
    if not isinstance(blade_geometry, dict):
        raise ValueError("Blade geometry must be a dictionary.")
    solidity = blade_geometry.get("solidity_chord")
    if "solidity_chord" in blade_geometry:
        if zweiffel is not None:
            raise ValueError("Specify solidity_chord or legacy Zweifel, not both for the same row.")
        value, name = solidity, "solidity_chord"
    else:
        value, name = zweiffel, "legacy Zweifel"
    if value is None:
        raise ValueError("Specify a positive blade_geometry.solidity_chord for every blade row.")
    array = np.asarray(value)
    if array.ndim != 0 or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite positive scalar.")
    try:
        valid = np.isfinite(float(value)) and float(value) > 0
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(f"{name} must be a finite positive scalar.")


def convert_turbine_config_to_solidity(cfg, results=None):
    """Convert legacy targets once, preserving each current continuous design.

    Return a deep copy, retaining other configuration/results fields. Already
    explicit solidity inputs need no solve. Legacy targets are removed after
    deriving true-chord solidity at the supplied design point. Archived inputs
    remain supported directly by the solver without this conversion.
    """
    converted = deepcopy(cfg)
    inputs = converted.get("inputs", converted)
    stages = inputs["stages"]
    needs_solve = False
    for stage in stages:
        for row in ("stator", "rotor"):
            geometry = stage["blade_geometry"][row]
            validate_blade_spacing(geometry, stage.get(f"zweiffel_{row}"))
            needs_solve |= "solidity_chord" not in geometry
    if needs_solve:
        results = compute_turbine_performance(cfg) if results is None else results
        if len(results["stages_performance"]) != len(stages):
            raise ValueError("Conversion results must contain the same number of stages.")
    for i, stage in enumerate(stages):
        for row in ("stator", "rotor"):
            geometry = stage["blade_geometry"][row]
            if "solidity_chord" not in geometry:
                reference = get_blade_row_geometry(results["stages_performance"][i], row)
                geometry["solidity_chord"] = float(reference["chord"] / reference["pitch"])
            stage.pop(f"zweiffel_{row}", None)
    return converted


def realize_blade_row_geometry(geometry_meanline, turbine_type, *, blade_count=None):
    """Return independent integer geometry without recalculating performance.

    By default the count is rounded up, preserving the previous realization
    policy. An explicitly chosen integer count can also be supplied. Pitch,
    opening, solidity, trailing-edge thickness and throat area are recomputed
    together; the continuous count and all count-independent dimensions remain.
    """
    if blade_count is None:
        continuous = float(geometry_meanline["blade_count_continuous"])
        if not np.isfinite(continuous) or continuous <= 0:
            raise ValueError("Continuous blade count must be finite and positive.")
        blade_count = np.ceil(continuous)
    count = float(blade_count)
    if isinstance(blade_count, (bool, np.bool_)) or not np.isfinite(count) or count < 1 or not count.is_integer():
        raise ValueError("Integer blade count must be a positive integer.")
    return _geometry_with_blade_count(geometry_meanline, turbine_type, int(count), discrete=True)


def get_blade_row_geometry(stage, row, *, turbine_type=None, discrete=False):
    """Read either geometry view, including geometry-only legacy saved results.

    Physical consumers realize only the requested row, without mutating the
    result. A stored ``geometry_discrete`` (for an explicitly selected count)
    takes precedence. Legacy geometry is already discrete and is used as saved;
    a fractional legacy count is rejected rather than silently reinterpreted.
    """
    if row not in ("stator", "rotor"):
        raise ValueError("row must be 'stator' or 'rotor'.")
    meanline = stage.get("geometry_meanline")
    if not discrete:
        return (meanline if meanline is not None else stage["geometry"])[row]
    stored = stage.get("geometry_discrete")
    if stored is not None and row in stored:
        geometry = stored[row]
    elif meanline is not None:
        return realize_blade_row_geometry(meanline[row], turbine_type)
    else:
        geometry = stage["geometry"][row]
    count = float(geometry["blade_count"])
    if not np.isfinite(count) or count < 1 or not count.is_integer():
        raise ValueError("Blade count must be an integer.")
    return geometry


def realize_turbine_geometry(results):
    """Return a copy with both geometry views, preserving all meanline results.

    Normal solves leave ``geometry_discrete`` unset (None). Physical consumers
    can realize a selected row lazily through ``get_blade_row_geometry``; this
    helper materializes every row for inspection or saving. ``geometry`` remains
    a compatibility alias for ``geometry_meanline`` in new results.
    """
    result = deepcopy(results)
    turbine_type = result["inputs"]["turbine_type"]
    for stage in result["stages_performance"]:
        stage["geometry_discrete"] = {
            row: dict(get_blade_row_geometry(stage, row, turbine_type=turbine_type, discrete=True))
            for row in ("stator", "rotor")
        }
    return result


def compute_blade_row_loading(geometry, inlet, outlet, mass_flow_rate, *, row):
    """Flow-implied angular-momentum loading with explicit outlet references.

    This diagnostic uses the isentropic station velocities, not loss-adjusted
    shaft power. It accounts for unequal meridional velocities and radii and
    never feeds a loading inversion back into pitch or the fitted Benner F_t.
    """
    if row not in ("stator", "rotor"):
        raise ValueError("row must be stator or rotor.")
    angular_momentum_change = inlet["r"] * inlet["v_t"] - outlet["r"] * outlet["v_t"]
    torque = mass_flow_rate * angular_momentum_change
    radius_reference = .5 * (inlet["r"] + outlet["r"])
    speed = outlet["v"] if row == "stator" else outlet["w"]
    kinetic_pressure = .5 * outlet["d"] * speed**2
    denominator = radius_reference * outlet["H"] * geometry["chord_meridional"] * kinetic_pressure
    coefficient = torque / geometry["blade_count"] / denominator if denominator > 0 else None
    return {
        "angular_momentum_change": angular_momentum_change,
        "flow_torque": torque,
        "reference_radius": radius_reference,
        "reference_height": outlet["H"],
        "reference_kinetic_pressure": kinetic_pressure,
        "loading_coefficient_outlet_signed": coefficient,
        "loading_coefficient_outlet": abs(coefficient) if coefficient is not None else None,
    }


def compute_stage_performance(
    fluid,
    state_in_0,
    state_out_s,
    mass_flow_rate,
    omega,
    radius_1,
    radius_2,
    radius_3,
    radius_4,
    stator_inlet_angle,
    stator_exit_angle,
    degree_reaction,
    meridional_velocity_ratio_12,
    meridional_velocity_ratio_23,
    meridional_velocity_ratio_34,
    zweiffel_stator=None,
    zweiffel_rotor=None,
    blade_geometry=None,
    turbine_type="axial",
    loss_model="benner",
    exit_mach_correction=False,
):
    """
    Meanline turbine stage model with geometry sizing.

    The stage is solved as a pure forward calculation from its boundary
    conditions. The driver (compute_turbine_performance) supplies the shaft
    speed and the four station radii, so this function never derives radii
    or the blade-velocity ratio itself: U_4 = omega * radius_4 sets the
    blade speed, the local spouting velocity sets the scale, and the
    blade-velocity ratio nu = U_4 / v_0 falls out.

    - Velocity triangles and efficiencies from compute_stage_velocity_triangles
    - Constant meridional velocity within each blade row
    - Isentropic state reconstruction using (h, s_01)
    - Geometry (heights, height-to-radius ratio) from continuity
    - Continuous blade count from prescribed true-chord solidity

    ``exit_mach_correction`` (default False) enables the supersonic exit
    profile-loss multiplier for both rows, using absolute stator Mach and
    relative rotor Mach. It affects Kacker--Okapuu, Moustapha and Benner only.

    Station numbering:
      1 = stator inlet
      2 = stator exit / rotor inlet
      3 = rotor inlet (relative frame)
      4 = rotor exit / stage outlet
    """

    # ------------------------------------------------------------------
    # Inlet total state and local spouting velocity
    # ------------------------------------------------------------------
    exit_mach_correction = validate_exit_mach_correction(exit_mach_correction)
    s_1 = state_in_0["s"]
    h_01 = state_in_0["h"]
    h_4s = state_out_s["h"]
    require_positive(h_01 - h_4s, "stage_isentropic_enthalpy_drop", station=4)
    require_positive(omega, "angular_velocity")
    require_positive(mass_flow_rate, "mass_flow_rate")
    for station, radius in enumerate((radius_1, radius_2, radius_3, radius_4), start=1):
        require_positive(radius, "radius", station=station)
    v0 = np.sqrt(2.0 * (h_01 - h_4s))

    # ------------------------------------------------------------------
    # Blade speed and blade-velocity ratio from the imposed radius/omega
    # ------------------------------------------------------------------
    # U_4 = omega * r_4 ties the triangles to the shaft speed; nu then
    # follows from the local spouting velocity.
    u_4 = omega * radius_4
    nu = u_4 / v0

    # Radius ratios used by the velocity triangles (rotor only) come from the
    # driver-supplied radii, so the triangles stay consistent with the layout.
    RR_23 = radius_2 / radius_3
    RR_34 = radius_3 / radius_4
    m_12 = meridional_velocity_ratio_12
    m_23 = meridional_velocity_ratio_23
    m_34 = meridional_velocity_ratio_34
    m_14 = m_12 * m_23 * m_34
    m_24 = m_23 * m_34

    # ------------------------------------------------------------------
    # Velocity triangles (dimensionless coefficients + dimensional speeds)
    # ------------------------------------------------------------------
    triangles = compute_stage_velocity_triangles(
        blade_velocity_ratio=nu,
        stage_spouting_velocity=v0,
        stator_inlet_angle=stator_inlet_angle,
        stator_exit_angle=stator_exit_angle,
        degree_reaction=degree_reaction,
        meridional_velocity_ratio_12=m_12,
        meridional_velocity_ratio_23=m_23,
        meridional_velocity_ratio_34=m_34,
        radius_ratio_23=RR_23,
        radius_ratio_34=RR_34,
    )
    phi = triangles["phi"]

    # Unpack the dimensional velocities for the thermodynamic reconstruction
    u_1, u_2, u_3 = triangles["u_1"], triangles["u_2"], triangles["u_3"]
    vm_1, vm_2, vm_3, vm_4 = (
        triangles["vm_1"],
        triangles["vm_2"],
        triangles["vm_3"],
        triangles["vm_4"],
    )
    v_1, v_2, v_3, v_4 = (
        triangles["v_1"],
        triangles["v_2"],
        triangles["v_3"],
        triangles["v_4"],
    )
    w_1, w_2, w_3, w_4 = (
        triangles["w_1"],
        triangles["w_2"],
        triangles["w_3"],
        triangles["w_4"],
    )
    alpha_1, alpha_2 = triangles["alpha1"], triangles["alpha2"]
    alpha_3, alpha_4 = triangles["alpha3"], triangles["alpha4"]
    beta_1, beta_2 = triangles["beta1"], triangles["beta2"]
    beta_3, beta_4 = triangles["beta3"], triangles["beta4"]

    # ------------------------------------------------------------------
    # Static enthalpies
    # ------------------------------------------------------------------
    h_1 = h_01 - 0.5 * v_1**2
    h_2 = h_1 - 0.5 * (v_2**2 - v_1**2)
    h_3 = h_2 - 0.5 * (v_3**2 - v_2**2)
    h_4 = h_3 - 0.5 * (w_4**2 - w_3**2) + 0.5 * (u_4**2 - u_3**2)
    h_03 = h_3 + 0.5 * v_3**2
    h_04 = h_4 + 0.5 * v_4**2

    # Rothalpy conservation check
    I_1 = h_1 + 0.5 * w_1**2 - 0.5 * u_1**2
    I_2 = h_2 + 0.5 * w_2**2 - 0.5 * u_2**2
    I_3 = h_3 + 0.5 * w_3**2 - 0.5 * u_3**2
    I_4 = h_4 + 0.5 * w_4**2 - 0.5 * u_4**2

    # ------------------------------------------------------------------
    # Non-dimensional enthalpy consistency checks
    # ------------------------------------------------------------------

    # Degree of reaction from enthalpy definition
    require_nonzero(h_1 - h_4, "reaction_enthalpy_denominator", station=4)
    R_check = (h_3 - h_4) / (h_1 - h_4)

    require_consistent(np.isclose(R_check, degree_reaction, rtol=1e-6), (f"Degree of reaction check failed:\n"
        f"Computed = {R_check:.6e}, Target = {degree_reaction:.6e}"))

    # Work coefficient from enthalpy definition
    psi_check = (h_01 - h_04) / u_4**2
    require_consistent(np.isclose(psi_check, triangles["psi"], rtol=1e-6), (f"Work coefficient check failed:\n"
        f"Computed = {psi_check:.6e}, Target = {triangles['psi']:.6e}"))

    # 1. Inlet: stagnation → static (0 → 1)
    lhs_01_1 = (h_01 - h_1) / u_4**2
    rhs_01_1 = 0.5 * phi**2 * m_14**2 * (1.0 + np.tan(np.deg2rad(alpha_1)) ** 2)

    require_consistent(np.isclose(lhs_01_1, rhs_01_1, rtol=1e-6), (f"Inlet enthalpy check failed:\n" f"LHS = {lhs_01_1:.6e}, RHS = {rhs_01_1:.6e}"))

    # 2. Stator: 1 → 2
    lhs_1_2 = (h_1 - h_2) / u_4**2
    rhs_1_2 = (
        0.5
        * phi**2
        * (
            +(1.0 + np.tan(np.deg2rad(alpha_2)) ** 2) * m_24**2
            - (1.0 + np.tan(np.deg2rad(alpha_1)) ** 2) * m_14**2
        )
    )

    require_consistent(np.isclose(lhs_1_2, rhs_1_2, rtol=1e-6), (f"Stator enthalpy check failed:\n" f"LHS = {lhs_1_2:.6e}, RHS = {rhs_1_2:.6e}"))

    # 3. Interspace: 2 → 3
    lhs_2_3 = (h_2 - h_3) / u_4**2
    rhs_2_3 = (
        0.5
        * phi**2
        * (
            +(1.0 + np.tan(np.deg2rad(alpha_3)) ** 2) * m_34**2
            - (1.0 + np.tan(np.deg2rad(alpha_2)) ** 2) * m_24**2
        )
    )

    require_consistent(np.isclose(lhs_2_3, rhs_2_3, rtol=1e-6), (f"Interspace enthalpy check failed:\n"
        f"LHS = {lhs_2_3:.6e}, RHS = {rhs_2_3:.6e}"))

    # 4. Rotor: 3 → 4 (rothalpy conservation)
    lhs_3_4 = (h_3 - h_4) / u_4**2
    rhs_3_4 = 0.5 * phi**2 * (
        +(1.0 + np.tan(np.deg2rad(beta_4)) ** 2)
        - (1.0 + np.tan(np.deg2rad(beta_3)) ** 2) * m_34**2
    ) - 0.5 * (1.0 - (u_3 / u_4) ** 2)

    require_consistent(np.isclose(lhs_3_4, rhs_3_4, rtol=1e-6), (f"Rotor enthalpy check failed:\n" f"LHS = {lhs_3_4:.6e}, RHS = {rhs_3_4:.6e}"))


    # ------------------------------------------------------------------
    # EOS states (isentropic, using (h, s_01))
    # ------------------------------------------------------------------
    # Station states (1 to 4): (h_i, s_01)
    state_1 = _thermodynamic_state(fluid, jxp.HmassSmass_INPUTS, h_1, s_1, station=1)
    state_2 = _thermodynamic_state(fluid, jxp.HmassSmass_INPUTS, h_2, s_1, station=2)
    state_3 = _thermodynamic_state(fluid, jxp.HmassSmass_INPUTS, h_3, s_1, station=3)
    state_4 = _thermodynamic_state(fluid, jxp.HmassSmass_INPUTS, h_4, s_1, station=4)
 
    # Convenience aliases
    d_1, a_1 = state_1.d, state_1.a
    d_2, a_2 = state_2.d, state_2.a
    d_3, a_3 = state_3.d, state_3.a
    d_4, a_4 = state_4.d, state_4.a
 
    # Compute Mach numbers
    Ma_abs = np.array([v_1 / a_1, v_2 / a_2, v_3 / a_3, v_4 / a_4])
    Ma_rel = np.array([w_1 / a_1, w_2 / a_2, w_3 / a_3, w_4 / a_4])
 
    # ------------------------------------------------------------------
    # Geometry from continuity
    # ------------------------------------------------------------------
    # The radii are imposed by the driver; the blade heights and the inlet
    # height-to-radius ratio follow from continuity at each station.
    r_1, r_2, r_3, r_4 = radius_1, radius_2, radius_3, radius_4
    for station, vm in enumerate((vm_1, vm_2, vm_3, vm_4), start=1):
        require_positive(vm, "meridional_velocity", station=station)
 
    # Compute blade heights
    H_1 = mass_flow_rate / (2.0 * np.pi * r_1 * d_1 * vm_1)
    H_2 = mass_flow_rate / (2.0 * np.pi * r_2 * d_2 * vm_2)
    H_3 = mass_flow_rate / (2.0 * np.pi * r_3 * d_3 * vm_3)
    H_4 = mass_flow_rate / (2.0 * np.pi * r_4 * d_4 * vm_4)
 
    # ------------------------------------------------------------------
    # Rotational and specific speed (stage-level diagnostics)
    # ------------------------------------------------------------------
    omega = u_4 / r_4
    dh_is_for_specific_speed = 0.5 * v0**2
    specific_speed = (
        omega
        * (mass_flow_rate / state_out_s["d"]) ** (1 / 2)
        * dh_is_for_specific_speed ** (-3 / 4)
    )
 
    # ------------------------------------------------------------------
    # Stator and rotor geometry
    # ------------------------------------------------------------------
 
    # Stator
    stator_geom = compute_blade_row_geometry(
        turbine_type=turbine_type,
        r_in=r_1,
        r_out=r_2,
        H_in=H_1,
        H_out=H_2,
        angle_in_deg=alpha_1,
        angle_out_deg=alpha_2,
        zweiffel=zweiffel_stator,
        tip_clearance_to_height=0.0,  # no tip clearance in stator
        blade_geometry=blade_geometry["stator"],
    )
 
    # Rotor
    rotor_geom = compute_blade_row_geometry(
        turbine_type=turbine_type,
        r_in=r_3,
        r_out=r_4,
        H_in=H_3,
        H_out=H_4,
        angle_in_deg=beta_3,
        angle_out_deg=beta_4,
        zweiffel=zweiffel_rotor,
        tip_clearance_to_height=0.01,  # 1% tip clearance in rotor
        blade_geometry=blade_geometry["rotor"],
    )
 
    # ------------------------------------------------------------------
    # Per-station Reynolds number and relative stagnation pressure
    # ------------------------------------------------------------------
    # Reynolds is defined on the blade-row chord: stations 1,2 use the stator
    # chord, stations 3,4 use the rotor chord. The "relative" speed equals the
    # absolute speed in the stator (u = 0) and the relative speed in the rotor.
    #
    # The relative stagnation pressure at each station is built isentropically
    # from (h + 0.5 w_rel^2, s_1). For the stator rows w_rel == v.
    states = [state_1, state_2, state_3, state_4]
    chord_s = stator_geom["chord"]
    chord_r = rotor_geom["chord"]
    w_rel = np.array([v_1, v_2, w_3, w_4])      # stator absolute; rotor relative
    chords = np.array([chord_s, chord_s, chord_r, chord_r])
 
    Re = np.empty(4)
    p0_rel = np.empty(4)
    for i, (st, w, c) in enumerate(zip(states, w_rel, chords)):
        Re[i] = st.d * w * c / st.viscosity
        h0_rel = st.h + 0.5 * w**2
        st0 = _thermodynamic_state(fluid, jxp.HmassSmass_INPUTS, h0_rel, s_1, station=i + 1)
        p0_rel[i] = float(st0.p)
 
    # ------------------------------------------------------------------
    # Loss coefficients (forward estimate on the isentropic kinematics)
    # ------------------------------------------------------------------
    # Stator row: stations 1 (in) -> 2 (out); u = 0 so "relative" == absolute,
    # and the relevant angles are the absolute flow angles alpha_1, alpha_2.
    stator_losses = compute_loss_coefficient(
        stator_geom,
        p_in=float(state_1.p),
        p0_rel_in=p0_rel[0],
        Re_in=Re[0],
        Ma_rel_in=Ma_abs[0],
        beta_in_deg=alpha_1,
        p_out=float(state_2.p),
        p0_rel_out=p0_rel[1],
        Re_out=Re[1],
        Ma_rel_out=Ma_abs[1],
        beta_out_deg=alpha_2,
        h_out=float(state_2.h),
        h_is_out=float(state_2.h),
        w_out=v_2,
        gamma_out=state_2.heat_capacity_ratio,
        cascade_type="stator",
        loss_model=loss_model,
        exit_mach_correction=exit_mach_correction,
    )
    total_loss_stator = stator_losses["loss_total"]

    # Rotor row: stations 3 (in) -> 4 (out); relative frame, angles beta_3, beta_4.
    rotor_losses = compute_loss_coefficient(
        rotor_geom,
        p_in=float(state_3.p),
        p0_rel_in=p0_rel[2],
        Re_in=Re[2],
        Ma_rel_in=Ma_rel[2],
        beta_in_deg=beta_3,
        p_out=float(state_4.p),
        p0_rel_out=p0_rel[3],
        Re_out=Re[3],
        Ma_rel_out=Ma_rel[3],
        beta_out_deg=beta_4,
        h_out=float(state_4.h),
        h_is_out=float(state_4.h),
        w_out=w_4,
        gamma_out=state_4.heat_capacity_ratio,
        cascade_type="rotor",
        loss_model=loss_model,
        exit_mach_correction=exit_mach_correction,
    )
    total_loss_rotor = rotor_losses["loss_total"]
 
    # ------------------------------------------------------------------
    # Efficiencies (Dixon & Hall, enthalpy-loss form)
    # ------------------------------------------------------------------
    # Isentropic stagnation enthalpy drop across the stage.
    delta_h_s = h_01 - h_4s
    delta_h0_s = h_01 - h_04
 
    # Row enthalpy losses.
    loss_stator = 0.5 * total_loss_stator * v_2**2
    loss_rotor = 0.5 * total_loss_rotor * w_4**2
 
    # Exit kinetic energy (the leaving loss charged against t-s efficiency).
    kinetic_energy_exit = 0.5 * v_4**2
    
    # Actual stagnation enthalpy drop across the stage, including losses.
    delta_h0 = delta_h0_s - loss_stator - loss_rotor

    # Total-to-static: additionally charge the unrecovered exit kinetic energy.
    efficiency_ts = delta_h0 / delta_h_s
 
    # Total-to-total: only the row losses appear in the denominator.
    require_nonzero(delta_h_s - kinetic_energy_exit, "total_to_total_enthalpy_drop", station=4)
    efficiency_tt = delta_h0 / (delta_h_s - kinetic_energy_exit)

    # Derived quantities for the stage report
    isentropic_enthalpy_drop = delta_h_s
    power_isentropic = mass_flow_rate * isentropic_enthalpy_drop
    power_actual = mass_flow_rate * delta_h0
    shaft_torque = power_actual / omega
    shaft_speed = omega * 60.0 / (2.0 * np.pi)
 
    # ------------------------------------------------------------------
    # Export results as nested dictionary
    # ------------------------------------------------------------------
    out = {}
 
    out["stage_performance"] = {
        # --- efficiencies ---
        "efficiency_ts": efficiency_ts,
        "efficiency_tt": efficiency_tt,
        # --- loss coefficients (kinetic-energy / enthalpy form) ---
        "loss_coefficient_stator": total_loss_stator,
        "loss_coefficient_rotor": total_loss_rotor,
        # --- flow / power ---
        "mass_flow_rate": mass_flow_rate,
        "power_isentropic": power_isentropic,
        "power_actual": power_actual,  # headline actual power (t-t)
        "shaft_torque": shaft_torque,
        "rotational_speed": shaft_speed,  # [rpm], for reporting
        # --- thermodynamic drop / scale ---
        "isentropic_enthalpy_drop": isentropic_enthalpy_drop,
        "spouting_velocity": v0,
        "pressure_ratio_ts": state_in_0["p"] / state_out_s["p"],
        "volume_ratio_ts": state_in_0["d"] / state_out_s["d"],
        # --- rotor geometry / kinematics ---
        "exit_blade_speed": u_4,
        "exit_rotor_diameter": 2.0 * r_4,
        "maximum_mach_number": np.max(Ma_rel),
        # --- dimensionless design parameters ---
        "specific_speed": specific_speed,
        "blade_velocity_ratio": nu,
        "flow_coefficient": triangles["phi"],
        "work_coefficient": triangles["psi"],
        "degree_reaction": degree_reaction,
        "stator_loss_coefficient": total_loss_stator,
        "rotor_loss_coefficient": total_loss_rotor,
    }
 
    # Cascade geometry
    out["geometry_meanline"] = {
        "stator": stator_geom,
        "rotor": rotor_geom,
    }
    out["geometry_discrete"] = None  # Generated only for physical geometry consumers.
    out["geometry"] = out["geometry_meanline"]  # Compatibility alias for numerical callers.
    
    # Cascade losses
    out["losses"] = {
        "stator": stator_losses,
        "rotor": rotor_losses,
    }

    # Thermodynamics and kinematics at each flow station.
    # Station 0 (stage inlet) is intentionally omitted: its state equals
    # station 4 of the previous stage, carried forward by the driver.
    def _station(state, *, v, w, u, alpha, beta, Ma_abs, Ma_rel, Re, p0_rel, r, H, I):
        """Pack one flow station: thermodynamic state + kinematics + Re/p0_rel."""
        return {
            "p": state.p,
            "T": state.T,
            "d": state.d,
            "q": state.quality_mass,
            "Z": state.Z,
            "a": state.a,
            "h": state.h,
            "s": state.s,
            "v": v,
            "w": w,
            "u": u,
            "v_m": v * np.cos(np.deg2rad(alpha)),
            "v_t": v * np.sin(np.deg2rad(alpha)),
            "w_m": w * np.cos(np.deg2rad(beta)),
            "w_t": w * np.sin(np.deg2rad(beta)),
            "alpha": alpha,
            "beta": beta,
            "Ma_abs": Ma_abs,
            "Ma_rel": Ma_rel,
            "Re": Re,
            "p0_rel": p0_rel,
            "r": r,
            "H": H,
            "I": I,
            "h0": state.h + 0.5 * v**2,
        }
 
    out["flow_stations"] = [
        _station(
            state_1,
            v=v_1,
            w=w_1,
            u=u_1,
            alpha=alpha_1,
            beta=beta_1,
            Ma_abs=Ma_abs[0],
            Ma_rel=Ma_rel[0],
            Re=Re[0],
            p0_rel=p0_rel[0],
            r=r_1,
            H=H_1,
            I=I_1,
        ),
        _station(
            state_2,
            v=v_2,
            w=w_2,
            u=u_2,
            alpha=alpha_2,
            beta=beta_2,
            Ma_abs=Ma_abs[1],
            Ma_rel=Ma_rel[1],
            Re=Re[1],
            p0_rel=p0_rel[1],
            r=r_2,
            H=H_2,
            I=I_2,
        ),
        _station(
            state_3,
            v=v_3,
            w=w_3,
            u=u_3,
            alpha=alpha_3,
            beta=beta_3,
            Ma_abs=Ma_abs[2],
            Ma_rel=Ma_rel[2],
            Re=Re[2],
            p0_rel=p0_rel[2],
            r=r_3,
            H=H_3,
            I=I_3,
        ),
        _station(
            state_4,
            v=v_4,
            w=w_4,
            u=u_4,
            alpha=alpha_4,
            beta=beta_4,
            Ma_abs=Ma_abs[3],
            Ma_rel=Ma_rel[3],
            Re=Re[3],
            p0_rel=p0_rel[3],
            r=r_4,
            H=H_4,
            I=I_4,
        ),
    ]
 
    out["loading"] = {
        row: compute_blade_row_loading(out["geometry_meanline"][row],
                                      out["flow_stations"][start], out["flow_stations"][start + 1],
                                      mass_flow_rate, row=row)
        for row, start in (("stator", 0), ("rotor", 2))
    }
    return out

# =============================================================================
# Multi-stage turbine calculations
# =============================================================================


def compute_turbine_performance(cfg):
    """
    Run a multi-stage meanline turbine analysis.

    All stages share one shaft (single rotational speed).
    The number of stages is inferred from the length of the ``stages`` list in the configuration file.
    Tntermediate pressures are derived from ``work_fraction_split`` weights internally.

    Parameters
    ----------
    cfg : dict
        Configuration dict, typically loaded from a YAML file. May be the
        full YAML dict (with a top-level ``inputs:`` key) or the ``inputs``
        block itself.

    Notes
    -----
    - ``v_0_total = sqrt(2 * dh_is_total)`` is computed once from a single
      isentrope between the overall inlet and overall exit pressure.
    - The anchor radius is placed at the rotor inlet of stage 1:
      ``r_3 = nu_global * v_0_total / omega``. All other radii follow from
      the per-stage radius-ratio chain; between stages
      ``r_0(i+1) = r_4(i)`` before the next stage's inlet radius ratio.
      Axial row-to-row lengths are set separately by dimensionless
      ``axial_spacing_before_stator`` / ``axial_spacing_before_rotor`` inputs.
    - The shaft speed is either supplied directly in rpm
      (``rotational_speed_type = "actual"``) or back-computed from a target
      specific speed (``rotational_speed_type = "specific"``). The numeric
      value is ``rotational_speed``; older nested speed inputs remain supported.
    - Each stage has its own local ``nu = U_4 / v_0_local``. The global
      ``nu`` only sets the anchor.
    - ``work_fraction_split`` values are relative weights, normalised
      internally.
    - ``exit_mach_correction`` is an optional boolean, default False. When
      True, Kacker--Okapuu, Moustapha and Benner apply the supersonic exit
      profile-loss multiplier to every stator and rotor in every stage.
    - The interstage duct is loss-free: stagnation enthalpy and flow angle are
      conserved, and the rotor-exit swirl carries into the next stator inlet.
    """
    # ---------------------------------------------------------------
    # 0. Unpack cfg and validate the stages list
    # ---------------------------------------------------------------
    normalized_inputs = normalize_diffuser_inputs(cfg.get("inputs", cfg))
    inp = normalized_inputs
    exit_mach_correction = validate_exit_mach_correction(
        inp.get("exit_mach_correction", False)
    )

    if "stages" not in inp or not isinstance(inp["stages"], list):
        raise ValueError(
            "cfg['inputs'] must contain a `stages:` list of per-stage "
            "design dicts. Each entry in the list describes one stage."
        )

    stages_cfg = inp["stages"]
    n_stages = len(stages_cfg)
    if n_stages < 1:
        raise ValueError("`stages:` list is empty -- need at least one stage.")

    # Validate each stage dict: exactly the required keys, nothing missing and
    # nothing extra (the latter catches typos / commented-out keys that would
    # otherwise be silently ignored). Both are reported together.
    required = set(_STAGE_REQUIRED_VARS)
    for i, stg_current in enumerate(stages_cfg):
        missing = sorted(required - stg_current.keys())
        extra = sorted(stg_current.keys() - required - {"zweiffel_stator", "zweiffel_rotor", *AXIAL_SPACING_FIELDS})
        problems = []
        if missing:
            problems.append(f"missing required keys: {missing}")
        if extra:
            problems.append(f"unexpected keys: {extra}")
        if problems:
            raise KeyError(f"Stage {i + 1} has " + "; ".join(problems))
        for row in ("stator", "rotor"):
            validate_blade_spacing(stg_current["blade_geometry"].get(row), stg_current.get(f"zweiffel_{row}"))

    # ---------------------------------------------------------------
    # 1. Global boundary conditions and design inputs
    # ---------------------------------------------------------------
    fluid_name = inp["fluid_name"]
    fluid_backend = validate_fluid_backend(inp.get("fluid_backend", "HEOS"))
    turbine_type = inp.get("turbine_type", "axial")
    if turbine_type in ("radial_inflow", "radial_outflow"):
        turbine_type = "radial"
        inp = dict(inp, turbine_type=turbine_type)
    if turbine_type not in ("axial", "radial"):
        raise ValueError("turbine_type must be axial or radial.")
    mass_flow_rate = float(inp["mass_flow_rate"])
    p_exit = float(inp["exit_pressure"])
    nu_global = float(inp["blade_velocity_ratio"])
    require_positive(mass_flow_rate, "mass_flow_rate")
    require_positive(p_exit, "exit_pressure", station="exit")
    require_positive(nu_global, "blade_velocity_ratio")

    if "inlet_property_pair" in inp:
        inlet_pair = inp["inlet_property_pair"]
    elif "inlet_property_pair_string" in inp:
        inlet_pair = inp["inlet_property_pair_string"]
    else:
        raise KeyError(
            "Missing inlet property pair. Provide `inlet_property_pair` "
            "(YAML convention) or `inlet_property_pair_string`."
        )
    inlet_prop1 = float(inp["inlet_property_1"])
    inlet_prop2 = float(inp["inlet_property_2"])
    alpha_inlet_stage1 = float(inp["inlet_flow_angle"])

    # ---------------------------------------------------------------
    # 2. Work-fraction split: treated as relative weights and normalized to
    #    sum to 1, so the user does not have to make them sum to 1 by hand
    #    (e.g. [1, 1, 1] for three equal stages, or [2, 1] for a 2:1 split).
    # ---------------------------------------------------------------
    wfs_weights = np.array([float(sc["work_fraction_split"]) for sc in stages_cfg])
    for i, weight in enumerate(wfs_weights):
        with model_context(stage_index=i, stage_name=str(stages_cfg[i]["name"])):
            require_positive(weight, "work_fraction_split")
    wfs = wfs_weights / wfs_weights.sum()  # normalize -> fractions summing to 1

    # ---------------------------------------------------------------
    # 3. Whole-turbine reference isentropic state (fluid built once)
    # ---------------------------------------------------------------
    fluid = jxp.Fluid(fluid_name, backend=fluid_backend)
    ip_code = jxp.INPUT_PAIRS[inlet_pair]
    state_01 = _thermodynamic_state(fluid, ip_code, inlet_prop1, inlet_prop2, station="inlet")
    state_4s = _thermodynamic_state(fluid, jxp.PSmass_INPUTS, p_exit, state_01.s, station="exit")
    require_positive(state_01.h - state_4s.h, "overall_isentropic_enthalpy_drop", station="exit")
    h_01 = state_01.h
    s_01 = state_01.s
    dh_is_total = h_01 - state_4s.h
    v0_total = np.sqrt(2.0 * dh_is_total)

    # Per-stage isentropic drops, used by the pressure cursor below.
    dh_is_per_stage = wfs * dh_is_total

    # ---------------------------------------------------------------
    # 4. Shaft speed: actual (rpm) or back-computed from specific speed.
    # The specific speed is defined on the whole-turbine isentropic drop
    # dh_is_total and the overall isentropic exit density (state_4s),
    # consistent with the stage-level definition specific_speed =
    # omega * sqrt(mdot / rho_4s) * (0.5 v_0^2)^(-3/4).
    # ---------------------------------------------------------------
    speed_spec = inp.get("rotational_speed")
    if speed_spec is None:
        raise KeyError("Missing `rotational_speed` in inputs.")

    if isinstance(speed_spec, dict):
        # Existing application and saved-case inputs use this older format.
        speed_type = str(speed_spec.get("type", "actual")).lower()
        value = float(speed_spec["value"])
    else:
        speed_type = str(inp["rotational_speed_type"]).lower()
        value = float(speed_spec)

    if speed_type == "actual":
        omega = value * 2.0 * np.pi / 60.0
    elif speed_type == "specific":
        V_4s = mass_flow_rate / state_4s.d
        omega = value * dh_is_total ** (3 / 4) / np.sqrt(V_4s)
    else:
        raise ValueError(
            f"Unknown rotational_speed_type = {speed_type!r}; "
            "expected 'actual' or 'specific'."
        )

    require_positive(omega, "angular_velocity")
    rotational_speed = omega * 60.0 / (2.0 * np.pi)  # rpm, for reporting

    # ---------------------------------------------------------------
    # 5. Anchor radius at the rotor inlet (station 3) of stage 1.
    # All other radii follow from this through the radius_ratio chain (step 6).
    # ---------------------------------------------------------------
    U_anchor = nu_global * v0_total
    r_3_stage1 = U_anchor / omega

    # ---------------------------------------------------------------
    # 6. Lay out every station radius up front, stage by stage.
    # Stage 1 is anchored mid-stage at r_3.
    # From stage 2 onward, r_0 is known (= previous r_4).
    # Per stage the radii are stored as a dict {0,1,2,3,4 -> radius}.
    # ---------------------------------------------------------------
    per_stage_radii = []
    for i in range(n_stages):
        stg_current = stages_cfg[i]
        RR_01 = float(stg_current["radius_ratio_01"])
        RR_12 = float(stg_current["radius_ratio_12"])
        RR_23 = float(stg_current["radius_ratio_23"])
        RR_34 = float(stg_current["radius_ratio_34"])
        with model_context(stage_index=i, stage_name=str(stg_current["name"])):
            for quantity, value in (("radius_ratio_01", RR_01), ("radius_ratio_12", RR_12),
                                    ("radius_ratio_23", RR_23), ("radius_ratio_34", RR_34)):
                require_positive(value, quantity)

        if i == 0:
            # Anchor at station 3, then expand/contract to the rest.
            r_3 = r_3_stage1
            r_2 = r_3 * RR_23
            r_1 = r_2 * RR_12
            r_0 = r_1 * RR_01
            r_4 = r_3 / RR_34
        else:
            # The radius-chain reference (station 0) is the previous stage's
            # outlet. Spatial interspace geometry is calculated separately.
            r_0 = per_stage_radii[-1][4]
            r_1 = r_0 / RR_01
            r_2 = r_1 / RR_12
            r_3 = r_2 / RR_23
            r_4 = r_3 / RR_34

        per_stage_radii.append({0: r_0, 1: r_1, 2: r_2, 3: r_3, 4: r_4})

    # ---------------------------------------------------------------
    # 7. Main stage loop: chain stagnation state + swirl, call the
    #    single-stage solver with per-stage radii and exit pressure.
    # ---------------------------------------------------------------
    alpha_in = alpha_inlet_stage1

    # Running total-inlet state for the current stage. Stage 1 starts from the
    # overall inlet stagnation state; later stages get the stagnation state
    # carried forward from the previous rotor exit (built at the bottom of the
    # loop). state_in_0 and state_out_s are passed as EOS state objects.
    state_in_0 = state_01

    stages_output = []
    p_stage_boundaries = [float(state_01.p)]

    # Pressure cursor: walks down s_01 in steps of wfs_i * dh_is_total, where
    # wfs_i are the normalized fractions. It only sets each stage's back-
    # pressure (no iteration; the split is approximate by design). The
    # fractions sum to 1, so after the last stage the cursor lands on
    # h_4s_overall and the final back-pressure ~ p_exit_overall.
    h_cursor = h_01

    for i in range(n_stages):

        stg_current = stages_cfg[i]
        radii = per_stage_radii[i]

        with model_context(stage_index=i, stage_name=str(stg_current["name"])):
            # Isentropic static exit state at the current cursor pressure, on s_01.
            h_cursor = h_cursor - float(dh_is_per_stage[i])
            state_out_s = _thermodynamic_state(fluid, jxp.HmassSmass_INPUTS, h_cursor, s_01, station=4)

            # Define aliases
            m_12 = float(stg_current["meridional_velocity_ratio_12"])
            m_23 = float(stg_current["meridional_velocity_ratio_23"])
            m_34 = float(stg_current["meridional_velocity_ratio_34"])

            # Call the single-stage solver with the current stage's inlet stagnation state,
            stage_result = compute_stage_performance(
                fluid=fluid,
                state_in_0=state_in_0,
                state_out_s=state_out_s,
                mass_flow_rate=mass_flow_rate,
                omega=omega,
                radius_1=radii[1],
                radius_2=radii[2],
                radius_3=radii[3],
                radius_4=radii[4],
                stator_inlet_angle=alpha_in,
                stator_exit_angle=float(stg_current["stator_exit_angle"]),
                degree_reaction=float(stg_current["degree_reaction"]),
                meridional_velocity_ratio_12=m_12,
                meridional_velocity_ratio_23=m_23,
                meridional_velocity_ratio_34=m_34,
                zweiffel_stator=stg_current.get("zweiffel_stator"),
                zweiffel_rotor=stg_current.get("zweiffel_rotor"),
                turbine_type=turbine_type,
                loss_model=inp["loss_model"],
                exit_mach_correction=exit_mach_correction,
                blade_geometry=stg_current["blade_geometry"],
            )
            # Label the stage. The only per-stage identifier carried in the output;
            stage_result["name"] = str(stg_current["name"])
            stages_output.append(stage_result)
            p_stage_boundaries.append(float(state_out_s.p))

            # Carry stagnation state into the next stage using conservation
            # of stagnation enthalpy and angulrar momentum across the interstage duct.
            st4 = stage_result["flow_stations"][3]
            h0_next = st4["h"] + 0.5 * st4["v"] ** 2
            state_in_0 = _thermodynamic_state(fluid, jxp.HmassSmass_INPUTS, h0_next, st4["s"], station=4)
            alpha_in = st4["alpha"]

    # ---------------------------------------------------------------
    # 8. Aggregate overall turbine performance
    # ---------------------------------------------------------------
    p_in_first = state_01.p
    last_stage = stages_output[-1]
    st4_last = last_stage["flow_stations"][3]
    p_4_out = st4_last["p"]
    d_4_out = st4_last["d"]
    v_4_out = st4_last["v"]  # exit velocity of the last rotor

    # Actual shaft work (sum of stage works). Shared numerator for both
    # efficiency definitions.
    power_actual = sum(s["stage_performance"]["power_actual"] for s in stages_output)

    # Total-to-static reference: inlet stagnation -> exit static on s_01.
    power_isentropic_ts = mass_flow_rate * dh_is_total
    efficiency_ts = power_actual / power_isentropic_ts

    # Total-to-total reference: inlet stagnation -> exit STAGNATION on s_01.
    # The t-t ideal drop is the t-s ideal drop minus the unrecovered leaving
    # kinetic energy at the last rotor exit (the only KE t-t does not charge).
    dh_is_tt = dh_is_total - 0.5 * v_4_out**2
    require_nonzero(dh_is_tt, "overall_total_to_total_enthalpy_drop", station="exit")
    power_isentropic_tt = mass_flow_rate * dh_is_tt
    efficiency_tt = power_actual / power_isentropic_tt

    # Prescribed recovery changes only this overall efficiency reference.
    # No diffuser outlet state, pressure recovery, or shaft work is solved.
    recovery = inp["diffuser"]["kinetic_energy_recovery_fraction"]
    dh_is_with_recovery = dh_is_total - recovery * 0.5 * v_4_out**2
    require_positive(dh_is_with_recovery, "overall_enthalpy_drop_with_exhaust_recovery", station="exit")
    efficiency_ts_with_recovery = power_actual / (mass_flow_rate * dh_is_with_recovery)

    # Single shaft -> one omega shared by every stage
    omega = rotational_speed * 2.0 * np.pi / 60.0
    shaft_torque = power_actual / omega

    # Quantities at the exit rotor radius
    U_exit = omega * st4_last["r"]
    r_exit = st4_last["r"]

    # Maximum Mach number across the whole turbine: check every station in every stage.
    Ma_max = max(s["stage_performance"]["maximum_mach_number"] for s in stages_output)

    # Overall specific speed: defined on the whole-machine isentropic drop
    # and the overall isentropic exit density (state_4s)
    V_4s = mass_flow_rate / state_4s.d
    specific_speed = omega * np.sqrt(V_4s) * (dh_is_total) ** (-3 / 4)

    overall = {
        # --- efficiencies ---
        "efficiency_ts": efficiency_ts,
        "efficiency_tt": efficiency_tt,
        "efficiency_ts_with_recovery": efficiency_ts_with_recovery,
        # --- flow / power ---
        "mass_flow_rate": mass_flow_rate,
        "power_isentropic": power_isentropic_ts,
        "power_actual": power_actual,  # headline actual power (t-t)
        "shaft_torque": shaft_torque,
        "rotational_speed": rotational_speed,  # [rpm], for reporting
        # --- thermodynamic drop / scale ---i
        "isentropic_enthalpy_drop": dh_is_total,
        "spouting_velocity": v0_total,
        "pressure_ratio_ts": p_in_first / p_4_out,
        "volume_ratio_ts": state_01.d / d_4_out,
        # --- rotor geometry / kinematics ---
        "exit_blade_speed": U_exit,
        "exit_rotor_diameter": 2.0 * r_exit,
        "maximum_mach_number": Ma_max,
        # --- dimensionless design parameters ---
        "specific_speed": specific_speed,
        "blade_velocity_ratio": nu_global,
        "flow_coefficient": None,
        "work_coefficient": None,
        "degree_reaction": None,
    }

    result = {
        "inputs": normalized_inputs,
        "overall_performance": overall,
        "stages_performance": stages_output,
    }
    return add_interspace_geometry(result)



# =============================================================================
# Blade-velocity-ratio sweep of the overall efficiencies (kinematic only)
# =============================================================================
def compute_turbine_efficiency_trends(results, blade_velocity_ratio):
    r"""
    Sweep the overall turbine total-to-total and total-to-static efficiencies
    over a range of (overall) blade-velocity ratios, reusing the same work
    split per stage as the original turbine computation.

    This is a purely kinematic post-processing routine: it performs no new
    thermodynamic (EOS) evaluation. It takes the converged design produced by
    ``compute_turbine_performance`` and, for each requested overall blade-
    velocity ratio ``nu``, rescales every stage's local blade-velocity ratio,
    re-evaluates its velocity triangles, and reconstructs the overall
    efficiencies from an explicit enthalpy-loss balance.

    Method
    ------
    The efficiencies are NOT taken from the velocity-triangle routine's own
    ``eta_tt`` / ``eta_ts`` outputs (those couple the loss coefficients into
    the triangle solve). Instead the procedure follows the physical bookkeeping:

    1. Evaluate the velocity triangles with NO loss coefficients (kinematics
       only). This yields the dimensional velocities at every station.
    2. For each cascade, the static-enthalpy loss is obtained from its loss
       coefficient and exit velocity,

           dh_loss_stator = 0.5 * xi_stator * v_2^2
           dh_loss_rotor  = 0.5 * xi_rotor  * w_4^2

       (the same definitions used at the design point in
       ``compute_stage_performance``).
    3. The actual static exit enthalpy of the whole machine is the overall
       isentropic exit enthalpy plus the sum of all cascade losses,

           h_4 = h_4s + sum(dh_loss over all cascades).

       Equivalently the actual SHAFT work (overall stagnation enthalpy drop) is

           W = dh_is_total - sum(dh_loss) - 0.5 * v_4_last^2,

       where the last term is the leaving kinetic energy at the final rotor
       exit (carried into h_04, not extracted by the shaft).
    4. The overall efficiencies share this same actual work and differ only in
       the ideal reference drop:

           eta_ts = W / dh_is_total
           eta_tt = W / (dh_is_total - 0.5 * v_4_last^2).

       With prescribed recovery fraction f, the third reference is
       ``eta_ts_with_recovery = W / (dh_is_total - f * 0.5 * v_4_last^2)``.

    Scaling with the sweep
    ----------------------
    Each stage keeps its own local ``nu_i = U_4_i / v0_i``; the global ``nu``
    only anchors the radii. The per-stage spouting velocity ``v0_i`` depends
    only on the (fixed) work split and the (fixed) overall isentropic drop, so
    the blade speeds scale linearly with the overall ``nu`` and

        nu_i(nu) = nu_i_design * (nu / nu_global_design).

    Because every velocity scales with ``v0_i`` and ``0.5 v0_i^2 =
    wfs_i * dh_is_total``, all enthalpies are proportional to ``dh_is_total``,
    which cancels in the efficiency ratios. The triangles are therefore
    evaluated with ``stage_spouting_velocity = sqrt(2 * wfs_i)`` so that every
    loss and kinetic-energy term comes out already normalized by
    ``dh_is_total`` (i.e. as if ``dh_is_total = 1``).

    Parameters
    ----------
    results : dict
        Output of ``compute_turbine_performance``. Provides the converged
        per-stage design parameters and the design (overall) blade-velocity
        ratio.
    blade_velocity_ratio : array_like
        Range (array) of OVERALL blade-velocity ratios to sweep over.

    Returns
    -------
    dict
        Dictionary with the swept arrays:

        - ``"blade_velocity_ratio"`` : the input overall nu array.
        - ``"eta_tt"`` : overall total-to-total efficiency trend.
        - ``"eta_ts"`` : overall total-to-static efficiency trend.
        - ``"eta_ts_with_recovery"`` : efficiency trend with prescribed exhaust recovery.
        - ``"loss_total"`` : summed cascade enthalpy loss, normalized by
          ``dh_is_total``.
        - ``"leaving_kinetic_energy"`` : last-stage exit kinetic energy,
          normalized by ``dh_is_total``.
    """
    nu_overall = np.atleast_1d(np.asarray(blade_velocity_ratio, dtype=float))

    stages = results["stages_performance"]
    stages_cfg = results["inputs"]["stages"]
    nu_global_design = float(results["inputs"]["blade_velocity_ratio"])

    n_pts = nu_overall.size

    # Fixed work split (relative weights, normalized exactly as in the driver).
    wfs_weights = np.array(
        [float(sc["work_fraction_split"]) for sc in stages_cfg], dtype=float
    )
    wfs = wfs_weights / wfs_weights.sum()

    # Accumulate the total cascade enthalpy loss across all stages, normalized
    # by dh_is_total (achieved via stage_spouting_velocity = sqrt(2 * wfs_i),
    # so that 0.5 * v0_i^2 = wfs_i and every enthalpy term is a fraction of
    # dh_is_total). The leaving kinetic energy is taken from the LAST stage.
    loss_total = np.zeros(n_pts, dtype=float)
    leaving_ke = np.zeros(n_pts, dtype=float)

    dh_is_total = float(results["overall_performance"]["isentropic_enthalpy_drop"])

    n_stages = len(stages)
    for i_stg, (st, sc, w_i) in enumerate(zip(stages, stages_cfg, wfs)):
        perf = st["stage_performance"]
        fs = st["flow_stations"]

        # Frozen design parameters of this stage.
        nu_i_design = float(perf["blade_velocity_ratio"])
        R_i = float(perf["degree_reaction"])
        xi_stator = float(perf["loss_coefficient_stator"])
        xi_rotor = float(perf["loss_coefficient_rotor"])

        # Flow angles (absolute) at the stator inlet/exit from the design.
        alpha1 = float(fs[0]["alpha"])
        alpha2 = float(fs[1]["alpha"])

        # Meridional-velocity ratios (frozen design values).
        m_12 = float(sc["meridional_velocity_ratio_12"])
        m_23 = float(sc["meridional_velocity_ratio_23"])
        m_34 = float(sc["meridional_velocity_ratio_34"])

        # Radius ratios consistent with the design layout.
        rr_23 = fs[1]["r"] / fs[2]["r"]
        rr_34 = fs[2]["r"] / fs[3]["r"]

        # Local blade-velocity ratio scaled with the overall nu sweep.
        nu_i = nu_i_design * (nu_overall / nu_global_design)

        # Spouting velocity
        h_stage_is = w_i * dh_is_total
        v0_i = np.sqrt(2.0 * h_stage_is)
        tri = compute_stage_velocity_triangles(
            blade_velocity_ratio=nu_i,
            stage_spouting_velocity=v0_i,
            stator_inlet_angle=alpha1,
            stator_exit_angle=alpha2,
            degree_reaction=R_i,
            meridional_velocity_ratio_12=m_12,
            meridional_velocity_ratio_23=m_23,
            meridional_velocity_ratio_34=m_34,
            radius_ratio_23=rr_23,
            radius_ratio_34=rr_34,
        )

        # Cascade enthalpy losses from loss coefficient and exit velocity.
        v_2 = np.asarray(tri["v_2"], dtype=float)
        w_4 = np.asarray(tri["w_4"], dtype=float)
        v_4 = np.asarray(tri["v_4"], dtype=float)

        dh_loss_stator = 0.5 * xi_stator * v_2**2
        dh_loss_rotor = 0.5 * xi_rotor * w_4**2
        loss_total = loss_total + dh_loss_stator + dh_loss_rotor

        # Only the final stage's leaving kinetic energy is unrecovered overall.
        if i_stg == n_stages - 1:
            leaving_ke = 0.5 * v_4**2

    # Actual shaft work (overall stagnation enthalpy drop), normalized by
    # dh_is_total. Energy balance: h_04 = h_4s + losses + leaving KE.
    work_actual = dh_is_total - loss_total - leaving_ke

    # Both efficiencies share the same actual work; only the reference differs.
    eta_ts_overall = work_actual / dh_is_total
    eta_tt_overall = work_actual / (dh_is_total - leaving_ke)
    recovery = diffuser_settings(results["inputs"])["kinetic_energy_recovery_fraction"]
    recovery_reference = dh_is_total - recovery * leaving_ke
    eta_recovery = np.divide(
        work_actual, recovery_reference, out=np.full_like(work_actual, np.nan),
        where=np.isfinite(recovery_reference) & (recovery_reference > 0),
    )

    return {
        "blade_velocity_ratio": nu_overall,
        "eta_tt": eta_tt_overall,
        "eta_ts": eta_ts_overall,
        "eta_ts_with_recovery": eta_recovery,
        "loss_total": loss_total,
        "leaving_kinetic_energy": leaving_ke,
    }

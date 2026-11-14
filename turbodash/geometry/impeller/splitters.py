"""Shortened blade families with inherited downstream camber.

Splitter length is an exact fraction of each main section's meridional
arclength. Thickness is rebuilt from its inherited law on the shorter chord;
the camber is the unchanged downstream main camber, rotated half a pitch.
"""

from copy import deepcopy

import numpy as np
from scipy.optimize import brentq

from .geometry import ImpellerGeometry, _SectionInterpolator, _build_section
from .angles import metal_angle
from .rake import prepare_section_camber


class SplitterSectionMap:
    """A translated conformal origin on the existing main stream surface."""

    def __init__(self, parent, fraction):
        self.parent, self.v = parent, parent.v
        self.main_physical_start_m = (1 - fraction) * parent.length_m
        self.main_u_start = (
            0.0
            if fraction == 1
            else brentq(
                lambda value: parent.physical_distance(value)
                - self.main_physical_start_m,
                0.0,
                1.0,
                xtol=1e-14,
            )
        )
        self.main_prime_start = float(parent.prime(self.main_u_start))
        self._extent = 1 - self.main_u_start
        self.length_m = fraction * parent.length_m
        self.prime_length = parent.prime_length - self.main_prime_start
        self.channel_u_bounds = tuple(
            (value - self.main_u_start) / self._extent
            for value in parent.channel_u_bounds
        )
        self.channel_prime_bounds = tuple(
            value - self.main_prime_start for value in parent.channel_prime_bounds
        )

    def point(self, u):
        return self.parent.point(self.main_u_start + self._extent * np.asarray(u))

    def derivative(self, u):
        return (
            self.parent.derivative(self.main_u_start + self._extent * np.asarray(u))
            * self._extent
        )

    def physical_distance(self, u):
        return (
            self.parent.physical_distance(
                self.main_u_start + self._extent * np.asarray(u)
            )
            - self.main_physical_start_m
        )

    def prime(self, u):
        return (
            self.parent.prime(self.main_u_start + self._extent * np.asarray(u))
            - self.main_prime_start
        )

    def u_from_prime(self, q):
        q = np.asarray(q, dtype=float)
        values = (
            self.parent.u_from_prime(q + self.main_prime_start) - self.main_u_start
        ) / self._extent
        return np.where(q == 0, 0.0, np.where(q == self.prime_length, 1.0, values))

    def from_prime(self, q):
        return self.point(self.u_from_prime(q))


class SplitterMap:
    """Per-span exact arclength truncation; no new wall quadrature tables."""

    def __init__(self, parent, fraction):
        self.parent, self.fraction = parent, fraction
        self.channel = parent.channel
        self.integration_points = parent.integration_points
        self._sections = {}

    def section(self, v):
        value = float(v)
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Span location must be a finite number from zero to one.")
        if value not in self._sections:
            self._sections[value] = SplitterSectionMap(
                self.parent.section(value), self.fraction
            )
        return self._sections[value]

    def point(self, u, v):
        u, v = np.broadcast_arrays(
            np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        )
        result = np.empty(u.shape + (2,))
        for span in np.unique(v):
            mask = v == span
            result[mask] = self.section(span).point(u[mask])
        return result


class RestrictedCamber:
    """Evaluate the parent's angle and azimuth at translated conformal points."""

    def __init__(self, parent, phase):
        self.parent, self.phase = parent, phase

    def prepare(self, section_map, control, integration_points, *, rake=None):
        source = self.parent._section_interpolator(control["v"])
        parent = prepare_section_camber(
            section_map.parent, source, integration_points,
            rake=self.parent.rake_control,
        )
        return _PreparedRestrictedCamber(section_map, parent, self.phase)

    def __call__(self, section_map, control, u, integration_points, *, rake=None):
        return self.prepare(section_map, control, integration_points, rake=rake)(u)


class _PreparedRestrictedCamber:
    """One translated query domain over a prepared authoritative main camber."""

    def __init__(self, section_map, parent, phase):
        self.section_map, self.parent, self.phase = section_map, parent, phase

    def _main_values(self, u):
        section_map = self.section_map
        values = (
            section_map.main_prime_start + section_map.prime_length * np.asarray(u)
        ) / section_map.parent.prime_length
        return values

    def points(self, u):
        beta, theta = self.parent.points(self._main_values(u))
        return beta, theta + self.phase

    def angle(self, u):
        return self.parent.angle(self._main_values(u))

    def __call__(self, u):
        section_map = self.section_map
        values = self._main_values(u)
        # Rake anchoring needs the actual main trailing point even if an
        # arbitrary display grid ends elsewhere or includes cut continuations.
        augmented = np.r_[values, 1.0]
        beta, theta, details = self.parent(augmented)
        beta, theta = beta[:-1], theta[:-1] + self.phase
        details = dict(details)
        details.update(
            law="main_downstream_restriction",
            main_prime_start=section_map.main_prime_start,
            main_physical_start_m=section_map.main_physical_start_m,
            splitter_phase_deg=float(np.rad2deg(self.phase)),
            actual_le_azimuth_deg=float(np.rad2deg(theta[0])),
            actual_te_azimuth_deg=float(np.rad2deg(theta[-1])),
        )
        if details["target_te_azimuth_deg"] is not None:
            details["target_te_azimuth_deg"] += float(np.rad2deg(self.phase))
        return beta, theta, details


class SplitterControls:
    """Reuse main controls, resolving normalized thickness on its own length."""

    def __init__(self, parent, mapping, camber):
        self.parent, self.mapping, self.camber = parent, mapping, camber
        config = deepcopy(parent.config)
        # Only the thickness part of this interpolation is retained. Main
        # inlet-radius interpolation belongs to the original leading edge.
        config["inlet_interpolation"] = "angle_span"
        self.thickness = _SectionInterpolator(config, mapping)

    def __call__(self, v):
        control = self.parent._section_interpolator(v)
        control["thickness"] = self.thickness(v)["thickness"]
        section_map = self.mapping.section(v)
        # Only the angle endpoints are needed for thickness metrics. Preparing
        # and placing an entire parent integral here would repeat the work
        # performed once by _build_section immediately afterwards.
        values = (
            section_map.main_prime_start
            + section_map.prime_length * np.array([0.0, 1.0])
        ) / section_map.parent.prime_length
        beta = metal_angle(values, control["camberline"])
        control["camberline"]["inlet_metal_angle_deg"] = float(np.rad2deg(beta[0]))
        control["camberline"]["outlet_metal_angle_deg"] = float(np.rad2deg(beta[-1]))
        return control


def build_splitter(parent):
    """Build the one reusable splitter family, already shifted half a pitch."""
    fraction = parent.config["construction"]["splitter_length_fraction"]
    mapping = SplitterMap(parent.mapping, fraction)
    camber = RestrictedCamber(parent, np.pi / parent.blade_count)
    interpolate = SplitterControls(parent, mapping, camber)
    sections = [
        _build_section(
            mapping,
            interpolate(float(span)),
            parent.u,
            parent.config["numerics"]["integration_points"],
            camber_evaluator=camber,
        )
        for span in parent.v
    ]
    diagnostics = dict(
        family="splitter",
        splitter_length_fraction=fraction,
        angular_offset_deg=180 / parent.blade_count,
        sections=[section.diagnostics for section in sections],
        maximum_relative_thickness_error=max(
            section.diagnostics["maximum_relative_thickness_error"]
            for section in sections
        ),
    )
    return ImpellerGeometry(
        parent.config,
        parent.fingerprint,
        parent.channel,
        mapping,
        parent.u,
        parent.v,
        sections,
        np.stack([section.plus for section in sections]),
        np.stack([section.minus for section in sections]),
        np.stack([section.camber for section in sections]),
        parent.blade_count,
        diagnostics,
        _section_interpolator=interpolate,
        _camber_evaluator=camber,
    )

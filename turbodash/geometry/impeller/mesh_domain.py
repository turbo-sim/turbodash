"""Physical downstream interspace and vaneless diffuser for impeller meshes.

The blade's own stream-surface map stays unchanged. Only its downstream
tangent extension is replaced, after the full channel outlet. Every span
ends at the same radius; chord length never sets a downstream cap location.
"""

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import PchipInterpolator

from .geometry import _build_section


def _smoothstep(x):
    t = np.clip(x, 0.0, 1.0)
    return t**3 * (10.0 + t * (-15.0 + 6.0 * t))


def _smoothstep_derivative(x):
    t = np.clip(x, 0.0, 1.0)
    return 30.0 * t**2 * (1.0 - t) ** 2


class DownstreamDomain:
    """Common radial interfaces, with a smooth shroud-side pinch by default."""

    def __init__(self, geometry, options):
        self.geometry = geometry
        self.options = options
        self.radius = float(geometry.config["dimensions"]["outlet_radius"])
        self.interspace = options["interspace_length_mm"] / 1000.0
        self.diffuser = options["diffuser_length_mm"] / 1000.0
        self.pinch_ratio = options["pinch_ratio"]
        self.pinch_side = options.get("pinch_side", "shroud")
        self.interspace_radius = self.radius + self.interspace
        self.outlet_radius = self.interspace_radius + self.diffuser
        ends = geometry.channel.point(1.0, np.array([0.0, 1.0]))
        slopes = geometry.channel.derivatives(1.0, np.array([0.0, 1.0]))[0]
        if np.any(slopes[:, 1] <= 1e-10 * np.linalg.norm(slopes, axis=1)):
            raise ValueError(
                "A radial downstream interspace requires an outward radial channel outlet tangent."
            )
        self.z_ends = ends[:, 0]
        self.slopes = slopes[:, 0] / slopes[:, 1]
        if not np.allclose(ends[:, 1], self.radius, atol=1e-10, rtol=0):
            raise ValueError(
                "Hub and shroud must share the original channel outlet radius."
            )
        # Rounded trailing-edge sides can extend slightly past nominal R2.
        # Keep that region on the original tangent so pinching does not move
        # the blade. Resolve the rounded source sides on the same dense chord
        # grid used by the CAD adapter, including extra intermediate spans.
        observed = (
            max(
                np.linalg.norm(geometry.plus[..., :2], axis=-1).max(),
                np.linalg.norm(geometry.minus[..., :2], axis=-1).max(),
            )
            - self.radius
        )
        if self.pinch_ratio < 1.0:
            u = np.unique(
                np.r_[
                    geometry.u,
                    0.5
                    * (1 - np.cos(np.linspace(0, np.pi, options["profile_points"]))),
                ]
            )
            for eta in np.unique(np.r_[geometry.v, np.linspace(0, 1, 33)]):
                section = _build_section(
                    geometry.mapping,
                    geometry._section_interpolator(float(eta)),
                    u,
                    geometry.config["numerics"]["integration_points"],
                    rake=geometry.rake_control,
                )
                prime = max(
                    section.plus_chart[:, 0].max(), section.minus_chart[:, 0].max()
                )
                observed = max(
                    observed, float(section.mapping.from_prime(prime)[1]) - self.radius
                )
        # Ten micrometres covers the sampled CAD/polyline transfer tolerance
        # of the normal prototype without consuming a significant interspace.
        self.clearance = max(0.0, float(observed)) + 1e-5
        if self.pinch_ratio < 1.0 and self.interspace <= self.clearance:
            raise ValueError(
                "The interspace must exceed the rounded trailing-edge clearance before applying a pinch."
            )
        self.clearance = min(self.clearance, self.interspace)
        self._sections = {}

    def section(self, eta):
        eta = float(eta)
        if eta not in self._sections:
            self._sections[eta] = DownstreamSection(self, eta)
        return self._sections[eta]

    def offset(self, eta):
        """Axial displacement due to pinch; the selected fixed wall is exact."""
        gap = self.z_ends[1] - self.z_ends[0]
        if self.pinch_side == "hub":
            return (1.0 - eta) * (1.0 - self.pinch_ratio) * gap
        if self.pinch_side == "symmetric":
            return (0.5 - eta) * (1.0 - self.pinch_ratio) * gap
        return -eta * (1.0 - self.pinch_ratio) * gap

    def interfaces(self):
        result = []
        for name, radius in (
            ("Impeller outlet", self.radius),
            ("Interspace exit", self.interspace_radius),
            ("Diffuser outlet", self.outlet_radius),
        ):
            points = [
                [float(self.section(v).z(radius) * 1000), radius * 1000]
                for v in (0.0, 1.0)
            ]
            result.append({"name": name, "radius_mm": radius * 1000, "points": points})
        return result


class DownstreamSection:
    """Original section before R2, appended physical radial domain afterwards."""

    def __init__(self, domain, eta):
        self.domain, self.v = domain, eta
        self.base = domain.geometry.mapping.section(eta)
        self.prime_length, self.length_m = self.base.prime_length, self.base.length_m
        self.channel_u_bounds = self.base.channel_u_bounds
        self.channel_prime_bounds = self.base.channel_prime_bounds
        self.u0 = self.channel_u_bounds[1]
        self.q0 = self.channel_prime_bounds[1]
        self.m0 = float(self.base.physical_distance(self.u0))
        endpoint = self.base.point(self.u0)
        derivative = self.base.derivative(self.u0)
        self.r0, self.z0 = float(endpoint[1]), float(endpoint[0])
        self.dr_du = float(derivative[1])
        self.slope = float(derivative[0] / derivative[1])
        self.metric = np.hypot(1.0, self.slope)
        self.offset = domain.offset(eta)
        self.rc = self.r0 + domain.clearance
        self.r1 = domain.interspace_radius
        self.qc = self.q0 + self.metric * np.log(self.rc / self.r0)
        self.mc = self.m0 + self.metric * (self.rc - self.r0)
        self.active_pinch = self.offset != 0 and self.r1 > self.rc
        if self.active_pinch:
            radius = np.linspace(self.rc, self.r1, 2001)
            metric = np.hypot(1.0, self.dz_dr(radius))
            distance = self.mc + cumulative_simpson(metric, x=radius, initial=0.0)
            prime = self.qc + cumulative_simpson(metric / radius, x=radius, initial=0.0)
            self._prime = PchipInterpolator(radius, prime, extrapolate=False)
            self._physical = PchipInterpolator(radius, distance, extrapolate=False)
            self._inverse = PchipInterpolator(prime, radius, extrapolate=False)
            self.q1, self.m1 = float(prime[-1]), float(distance[-1])
        else:
            self.q1 = self.q0 + self.metric * np.log(self.r1 / self.r0)
            self.m1 = self.m0 + self.metric * (self.r1 - self.r0)
        self.outlet_prime = float(self.prime_at_radius(domain.outlet_radius))

    def z(self, radius):
        radius = np.asarray(radius, dtype=float)
        result = self.z0 + self.slope * (radius - self.r0)
        if self.offset != 0 and self.r1 > self.rc:
            result = result + self.offset * _smoothstep(
                (radius - self.rc) / (self.r1 - self.rc)
            )
        return result

    def dz_dr(self, radius):
        radius = np.asarray(radius, dtype=float)
        result = np.full(radius.shape, self.slope)
        if self.offset != 0 and self.r1 > self.rc:
            result += (
                self.offset
                / (self.r1 - self.rc)
                * _smoothstep_derivative((radius - self.rc) / (self.r1 - self.rc))
            )
        return result

    def prime_at_radius(self, radius):
        r = np.asarray(radius, dtype=float)
        result = self.q0 + self.metric * np.log(r / self.r0)
        if self.active_pinch:
            middle = (r > self.rc) & (r < self.r1)
            result = np.where(middle, self._prime(np.clip(r, self.rc, self.r1)), result)
            result = np.where(
                r >= self.r1, self.q1 + self.metric * np.log(r / self.r1), result
            )
        return result

    def _radius_from_prime(self, prime):
        q = np.asarray(prime, dtype=float)
        result = self.r0 * np.exp((q - self.q0) / self.metric)
        if self.active_pinch:
            middle = (q > self.qc) & (q < self.q1)
            result = np.where(
                middle, self._inverse(np.clip(q, self.qc, self.q1)), result
            )
            result = np.where(
                q >= self.q1, self.r1 * np.exp((q - self.q1) / self.metric), result
            )
        return result

    def point(self, u):
        u = np.asarray(u, dtype=float)
        result = self.base.point(np.minimum(u, self.u0))
        radius = self.r0 + (u - self.u0) * self.dr_du
        downstream = np.stack((self.z(radius), radius), axis=-1)
        return np.where((u > self.u0)[..., None], downstream, result)

    def derivative(self, u):
        u = np.asarray(u, dtype=float)
        result = self.base.derivative(np.minimum(u, self.u0))
        radius = self.r0 + (u - self.u0) * self.dr_du
        downstream = np.stack(
            (self.dz_dr(radius) * self.dr_du, np.full(u.shape, self.dr_du)), axis=-1
        )
        return np.where((u > self.u0)[..., None], downstream, result)

    def prime(self, u):
        u = np.asarray(u, dtype=float)
        radius = self.r0 + np.maximum(u - self.u0, 0) * self.dr_du
        return np.where(
            u > self.u0,
            self.prime_at_radius(radius),
            self.base.prime(np.minimum(u, self.u0)),
        )

    def u_from_prime(self, prime):
        q = np.asarray(prime, dtype=float)
        radius = self._radius_from_prime(np.maximum(q, self.q0))
        return np.where(
            q > self.q0,
            self.u0 + (radius - self.r0) / self.dr_du,
            self.base.u_from_prime(np.minimum(q, self.q0)),
        )

    def from_prime(self, prime):
        return self.point(self.u_from_prime(prime))

    def physical_distance(self, u):
        u = np.asarray(u, dtype=float)
        radius = self.r0 + np.maximum(u - self.u0, 0) * self.dr_du
        distance = self.m0 + self.metric * (radius - self.r0)
        if self.active_pinch:
            middle = (radius > self.rc) & (radius < self.r1)
            distance = np.where(
                middle, self._physical(np.clip(radius, self.rc, self.r1)), distance
            )
            distance = np.where(
                radius >= self.r1, self.m1 + self.metric * (radius - self.r1), distance
            )
        return np.where(
            u > self.u0, distance, self.base.physical_distance(np.minimum(u, self.u0))
        )

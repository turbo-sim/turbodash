"""Native passage geometry utilities independent of application state."""
from math import ceil, isfinite, pi
import numpy as np
from turbodash.meshing.kernel.geometry import passage_2d as planar
from turbodash.meshing.kernel.geometry.meridional_channel import MeridionalChannel, geometry_from_machine

def native_passage(config, solution, *, template=None):
    """Extract pitch and meridional chord in the solver's own length units."""
    if "rotor_design" in config:
        pitch = float(solution["pitch"])
        chord = float(np.ptp(solution["blade"]["x"]))
    else:
        if not solution.get("converged"):
            raise ValueError("A converged stator solution is required for natural blade sizing.")
        if template is None:
            from turbodash.meshing.kernel.geometry.stator_blade import parametrize_stator
            wall = solution["wall_final"]
            template = parametrize_stator(wall["x"], wall["y"], **config["blade_geometry"])
        pitch = float(template["pitch"])
        chord = float(np.ptp(planar.blade_contour(template)[:, 1]))
    if not all(isfinite(x) and x > 0 for x in (pitch, chord)):
        raise ValueError("Natural blade sizing requires a positive native pitch and chord.")
    return {"pitch": pitch, "chord": chord}

def sizing(config, native):
    """Size at midspan using the same conformal chord as the blade adapters."""
    ratio = native["pitch"] / native["chord"]
    dimensions = config["meridional_channel"]
    if dimensions["type"] == "linear":
        return {"native": native, "pitch_chord": ratio,
                "natural_pitch_mm": ratio * dimensions["meridional_chord"],
                "natural_num_blades": None, "suggested_num_blades": None}
    mapping = MeridionalChannel(geometry_from_machine(dimensions))
    count = 2 * pi / (ratio * mapping.prime_chord(.5))
    return {"native": native, "pitch_chord": ratio,
            "natural_pitch_mm": ratio * mapping.reference_chord,
            "natural_num_blades": count, "suggested_num_blades": max(2, ceil(count))}

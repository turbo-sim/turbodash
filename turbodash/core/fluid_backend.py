"""Thermodynamic property backends selectable from YAML and the apps.

``fluid_backend`` is optional in the YAML ``inputs`` block; when omitted the
CoolProp Helmholtz-energy backend ``HEOS`` is used. ``REFPROP`` requires a
local REFPROP installation visible to CoolProp and is needed for fluids such as
Novec 649 whose HEOS model is unavailable or unreliable.
"""

DEFAULT_FLUID_BACKEND = "HEOS"

FLUID_BACKENDS = {
    "HEOS": "CoolProp HEOS (default)",
    "REFPROP": "REFPROP (requires local installation)",
}


def validate_fluid_backend(value):
    """Return a backend name, defaulting ``None``/blank to ``HEOS``."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_FLUID_BACKEND
    if not isinstance(value, str):
        raise ValueError("fluid_backend must be a string such as 'HEOS' or 'REFPROP'.")
    value = value.strip()
    upper = value.upper()
    return upper if upper in FLUID_BACKENDS else value


def fluid_backend_options():
    """Dash dropdown options for the supported backends."""
    return [{"label": label, "value": key} for key, label in FLUID_BACKENDS.items()]

"""Native TurboDash geometry and meshing kernel.

The numerical source is maintained here. Importing this package does not load
Gmsh, VTK, thermodynamic libraries, or a method-of-characteristics solver.
"""
from importlib import import_module

__version__ = "1.2.2-port1"


def __getattr__(name):
    if name in ("mpl", "plotly"):
        module = import_module(f"{__name__}.visualization.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

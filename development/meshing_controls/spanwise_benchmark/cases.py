"""Frozen 2D inputs and two deliberately demanding spanwise geometries."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from turbodash.geometry.impeller.config import load_config,normalize_config
from turbodash.geometry.impeller.geometry import _SectionInterpolator,_build_section
from turbodash.geometry.impeller.mapping import StreamSurfaceMap
from turbodash.geometry.impeller.meshing import ImpellerMapping
from turbodash.geometry.impeller.splitter_meshing import SplitterMeshDesign
from turbodash.geometry.blade_parametrization.turbomoc_adapter import _modules
from turbodash.meshing.kernel.meshing.mesh_2d import calculate_inflation_profile


class AxialChannel:
    """Analytic cylinders: 60→120 mm chord, 250→550 mm radius and 15 mm sweep."""
    def point(self,u,v):
        u,v=np.broadcast_arrays(np.asarray(u),np.asarray(v))
        return np.stack((.015*v+(.060+.060*v)*u,.250+.300*v),axis=-1)
    def derivatives(self,u,v):
        u,v=np.broadcast_arrays(np.asarray(u),np.asarray(v))
        return (np.stack((.060+.060*v,np.zeros_like(u)),axis=-1),
                np.stack((.015+.060*u,np.full_like(u,.300)),axis=-1))


class SteamFamily:
    def __init__(self,config):
        self.config=config
        self.mapping=StreamSurfaceMap(AxialChannel(),integration_points=2001)
        self.channel=self.mapping.channel
        self.u=.5*(1-np.cos(np.linspace(0,np.pi,201)))
        self._section_interpolator=_SectionInterpolator(config,self.mapping)
        self.splitter=None
        self.blade_count=config["blade_count"]
    def sample_section(self,v,u):
        return _build_section(self.mapping,self._section_interpolator(float(v)),np.asarray(u),2001)


class AxialMapping(ImpellerMapping):
    def __init__(self,geometry):
        self.geometry=geometry
        self.downstream=SimpleNamespace(section=geometry.mapping.section)
        self.reference_radius=400.
        self.num_blades=geometry.blade_count
        self.pitch_angle=2*np.pi/self.num_blades
        self.pitch=self.reference_radius*self.pitch_angle
        self.reference_chord=90.
        self.orientation=1
    def outlet_prime(self,eta):
        return 1.75*self.prime_chord(eta)
    def domain_interfaces(self):
        return []


class SteamDesign(SplitterMeshDesign):
    def __init__(self):
        config=deepcopy(load_config(HERE/"inputs/impeller_splitter/source_case.yaml"))
        config["name"]="synthetic_steam_impulse_to_reaction"
        config["construction"]["splitters"]=False
        config["blade_count"]=24
        config["inlet_interpolation"]="angle_span"
        for section,(inlet,outlet,scale) in zip(config["sections"],[(-65.,65.,1.),(-10.,70.,2.)]):
            section["camberline"].update(inlet_metal_angle_deg=inlet,outlet_metal_angle_deg=outlet)
            section["stacking_offset_deg"]=0.
            section["thickness"].update(maximum_thickness_m=.0072*scale,
                leading_edge_thickness_m=.0018*scale,trailing_edge_thickness_m=.0006*scale)
        self.geometry=SteamFamily(normalize_config(config))
        self.mapping=AxialMapping(self.geometry)
        self.meridional_channel=self.mapping
        self.options={"profile_points":601,"inlet_chords":.4}
        self._modules=_modules()
        self._passages={};self._mesh_id=None;self._deformation=None
        self.reference_span=.5
        reference=self.passage(.5)
        self.wall_blades=reference.wall_blades
        self.wall_names=tuple(reference.wall_blades)
        self.blade=self.wall_blades["main_blade"]
        self.curves=reference.curves
        self.placement=reference.placement
        self.collar_correspondence={}


def load_case(name):
    folder=HERE/"inputs"/name
    if name=="impeller_splitter":
        design=SplitterMeshDesign(load_config(folder/"source_case.yaml"))
    elif name=="steam_twist":
        design=SteamDesign()
    else:
        raise ValueError(name)
    report=json.loads((folder/"report.json").read_text(encoding="utf-8"))
    numerics=report["configuration"]
    with np.load(folder/"section.npz",allow_pickle=False) as saved:
        section={k:saved[k].copy() for k in ("xy","master","slave")}
        section["cells"]={int(k[6:]):saved[k].copy() for k in sorted(saved.files) if k.startswith("cells_")}
        section["boundaries"]={k[9:]:saved[k].copy() for k in saved.files if k.startswith("boundary_")}
    section.update(profile=calculate_inflation_profile(numerics["inflation_layers"]),
                   wall_names=list(report["inflation_by_wall"]))
    design.prepare_reference(section,numerics)
    return design,section,numerics,report


def prepare_steam():
    import gmsh
    from turbodash.meshing.controls import resolve_controls
    from turbodash.meshing.kernel.meshing.mesh_3d import generate_section
    from turbodash.meshing.kernel.meshing.mesh_2d import compute_mesh_report
    design=SteamDesign();passage=design.passage(.5)
    resolved=resolve_controls(design.blade,design.curves,target_size=90/16,
        first_height=90/1000,growth_ratio=1.2,wall_blades=design.wall_blades)
    numerics=resolved["numerics"]
    folder=HERE/"inputs/steam_twist";folder.mkdir(parents=True,exist_ok=True)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal",0)
        section=generate_section(design.blade,design.curves,numerics,wall_blades=design.wall_blades,
            progress=lambda label,fraction=None: print(label,flush=True))
        report=compute_mesh_report(section["surface_tag"],section["boundary_curve_tags"],
            inflation=numerics["inflation_layers"],wall_names=section["wall_names"])
        report.pop("cell_data",None)
        report["configuration"]=numerics
        arrays={k:section[k] for k in ("xy","master","slave")}
        arrays.update({"cells_"+str(k):v for k,v in section["cells"].items()})
        arrays.update({"boundary_"+k:v for k,v in section["boundaries"].items()})
        np.savez_compressed(folder/"section.npz",**arrays)
    finally:
        gmsh.finalize()
    from run_benchmark import write_json
    write_json(folder/"report.json",report)
    write_json(folder/"geometry.json",dict(label="Synthetic impulse-like hub to reaction-like tip",
        chord_hub_mm=60,chord_tip_mm=120,radius_hub_mm=250,radius_tip_mm=550,
        sweep_mm=15,hub_angles_deg=[-65,65],tip_angles_deg=[-10,70],blade_count=24,
        note="Geometric stress test; reaction is not an aerodynamic solution or a prescribed reaction coefficient."))
    print("Steam reference",len(section["xy"]),"nodes",flush=True)


if __name__=="__main__":
    prepare_steam()

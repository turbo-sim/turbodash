"""Run the meridional-baseline, two-case deformation benchmark."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="2"
from pathlib import Path
from time import perf_counter
import argparse,json,gc,traceback,hashlib
import numpy as np
from cases import HERE,load_case
from methods import Extension,LABELS
from turbodash.meshing.meridional import MeridionalCorrespondence
from turbodash.meshing.kernel.geometry.meridional_channel import span_stations
from metrics import volume_neighbor_measurements


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def convert(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(value,indent=2,default=convert,allow_nan=False),encoding="utf-8")


def distribution(values):
    values=np.asarray(values)
    return {"min":float(values.min()),"p05":float(np.quantile(values,.05)),"median":float(np.median(values)),
            "p95":float(np.quantile(values,.95)),"p99":float(np.quantile(values,.99)),"max":float(values.max())}


def section_metrics(xy,xyz,section):
    skew=[];areas=[];invalid=0
    for kind,block in sorted(section["cells"].items()):
        if not len(block):continue
        p=xyz[:,block];q=xy[:,block]
        a=np.roll(p,-1,axis=2)-p;b=np.roll(p,1,axis=2)-p
        angle=np.degrees(np.arccos(np.clip(np.sum(a*b,axis=3)/
            (np.linalg.norm(a,axis=3)*np.linalg.norm(b,axis=3)),-1,1)))
        ideal=60 if kind==2 else 90
        skew.append(np.maximum((angle.max(2)-ideal)/(180-ideal),(ideal-angle.min(2))/ideal))
        areas.append(sum(np.linalg.norm(np.cross(p[:,:,j]-p[:,:,0],p[:,:,j+1]-p[:,:,0]),axis=-1)
                         for j in range(1,p.shape[2]-1))/2)
        edge=np.roll(q,-1,axis=2)-q;following=np.roll(edge,-1,axis=2)
        determinant=edge[...,0]*following[...,1]-edge[...,1]*following[...,0]
        invalid+=int((determinant<=0).sum())
    return np.concatenate(skew,axis=1),np.concatenate(areas,axis=1),invalid


def pack_blocks(values,section,slabs):
    """Native Hex8/Prism6 block order → slab-major triangles then quads."""
    nt=len(section["cells"].get(2,[]));nq=len(section["cells"].get(3,[]))
    packed=np.empty((slabs,nt+nq));offset=slabs*nq
    packed[:,nt:]=values[:offset].reshape(slabs,nq)
    if nt:packed[:,:nt]=values[offset:].reshape(slabs,nt)
    return packed


def measure_volume(xyz,section,design):
    import gmsh
    from turbodash.meshing.kernel.meshing import mesh_3d as kernel
    from turbodash.meshing.kernel.meshing.quality import analyze_volume
    started=perf_counter();gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal",0)
        kernel.assemble_volume(section,xyz,design.mapping)
        points,blocks,tags,periodic=kernel.collect_volume_arrays()
        report,values=analyze_volume(points,blocks,tags,**periodic)
        determinant=np.concatenate([gmsh.model.mesh.getElementQualities(tags[k],"minDetJac") for k in blocks])
        condition=np.concatenate([gmsh.model.mesh.getElementQualities(tags[k],"minSICN") for k in blocks])
        invalid=(~np.isfinite(determinant))|(determinant<=0)|(~np.isfinite(condition))|(condition<=0)
        slabs=len(xyz)-1
        packed={k:pack_blocks(v,section,slabs) for k,v in values.items()}
        packed["minimum_determinant"]=pack_blocks(determinant,section,slabs)
        packed["signed_inverse_condition"]=pack_blocks(condition,section,slabs)
        native_volume=np.concatenate([gmsh.model.mesh.getElementQualities(tags[k],"volume") for k in blocks])
        packed["volume_mm3"]=pack_blocks(native_volume,section,slabs)
        neighbors=volume_neighbor_measurements(section,packed["volume_mm3"])
        packed["neighbor_volume_ratio"]=neighbors.pop("cell_maximum_ratio")
        report["neighbor_expansion"]=neighbors
        return points.reshape(xyz.shape),packed,report,dict(invalid_volume_cells=int(invalid.sum()),
            valid_volume=bool(not invalid.any()),minimum_determinant=float(determinant.min()),
            minimum_signed_inverse_condition=float(condition.min()),measurement_seconds=perf_counter()-started)
    finally:gmsh.finalize()


def run_case(name,methods,repeats=3,layers=16):
    started=perf_counter();design,section,numerics,reference_report=load_case(name)
    loading=perf_counter()-started
    stations=span_stations({"span_layers":layers,"span_stretch":1.5})
    begin=perf_counter();correspondence=MeridionalCorrespondence(design,section,numerics)
    backgrounds,targets=correspondence.prepare(stations);preparation=perf_counter()-begin
    np.savez_compressed(HERE/"inputs"/name/"prepared_targets.npz",backgrounds=backgrounds,targets=targets,stations=stations)
    for method in methods:
        folder=HERE/"results"/name/method;folder.mkdir(parents=True,exist_ok=True)
        if (folder/"summary.json").exists():
            print(name,method,"retained existing result",flush=True);continue
        try:
            runs=[];first=None;max_error=0.
            for repeat in range(repeats):
                algorithm_start=perf_counter();operator=Extension(method,section,correspondence.collar,design.mapping.pitch)
                solve_begin=perf_counter();xy=operator.solve(backgrounds,targets);solve_time=perf_counter()-solve_begin
                runs.append(dict(setup_seconds=operator.info["setup_seconds"],solve_seconds=solve_time,
                                 total_seconds=perf_counter()-algorithm_start))
                if first is None:first=xy.copy()
                else:max_error=max(max_error,float(np.abs(xy-first).max()))
                info=operator.info.copy();fixed=operator.fixed.copy();del operator;gc.collect()
            if max_error>1e-8:raise RuntimeError("Repeated runs changed numerical coordinates.")
            np.testing.assert_array_equal(xy[:,fixed],targets[:,fixed])
            np.testing.assert_array_equal(xy[np.argmin(abs(stations-.5))],section["xy"])
            mapping_start=perf_counter();xyz=np.asarray([design.mapping.map_points(q,float(eta)) for q,eta in zip(xy,stations)])
            mapping_seconds=perf_counter()-mapping_start
            skew,area,invalid_chart=section_metrics(xy,xyz,section)
            xyz,volume,report,validity=measure_volume(xyz,section,design)
            times=[r["total_seconds"] for r in runs]
            summary=dict(case=name,method=method,label=LABELS[method],status="complete",**validity,
                reference_nodes=len(section["xy"]),reference_cells=skew.shape[1],stations=len(stations),
                volume_cells=volume["skewness"].size,invalid_chart_corners=invalid_chart,
                seconds_median=float(np.median(times)),seconds_min=float(min(times)),seconds_max=float(max(times)),
                setup_seconds_median=float(np.median([r["setup_seconds"] for r in runs])),
                solve_seconds_median=float(np.median([r["solve_seconds"] for r in runs])),
                geometry_loading_seconds=loading,common_preparation_seconds=preparation,xyz_mapping_seconds=mapping_seconds,
                repeats=repeats,repeat_max_coordinate_error_mm=max_error,
                skewness=distribution(volume["skewness"]),orthogonality=distribution(volume["orthogonality"]),
                aspect_ratio=distribution(volume["aspect_ratio"]),
                bad_skew_cells=int((volume["skewness"]>.9).sum()),bad_orth_cells=int((volume["orthogonality"]<.1).sum()),
                volume_ratio=report["neighbor_expansion"]["all_shared_and_periodic_faces"])
            arrays=dict(xy_sections=xy,xyz_sections=xyz,stations=stations,section_skewness=skew,section_area_mm2=area)
            arrays.update({"volume_"+k:v for k,v in volume.items()})
            np.savez_compressed(folder/"mesh.npz",**arrays)
            write_json(folder/"summary.json",summary);write_json(folder/"timings.json",runs)
            write_json(folder/"algorithm.json",info);write_json(folder/"volume.json",report)
            print(json.dumps(summary),flush=True)
        except Exception as error:
            write_json(folder/"summary.json",dict(case=name,method=method,label=LABELS[method],status="failed",
                error=str(error),traceback=traceback.format_exc()))
            print(name,method,"FAILED",error,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",action="append",choices=("steam_twist","impeller_splitter"))
    parser.add_argument("--method",action="append",choices=tuple(LABELS))
    parser.add_argument("--repeats",type=int,default=3)
    args=parser.parse_args()
    for name in args.case or ("steam_twist","impeller_splitter"):
        run_case(name,args.method or list(LABELS),args.repeats)

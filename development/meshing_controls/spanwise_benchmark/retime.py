"""Serial, five-repeat setup+solve timings without concurrent quality analysis."""
from run_benchmark import *
import platform
import scipy


if __name__=="__main__":
    for case in ("steam_twist","impeller_splitter"):
        design,section,numerics,_=load_case(case)
        correspondence=MeridionalCorrespondence(design,section,numerics)
        with np.load(HERE/"inputs"/case/"prepared_targets.npz",allow_pickle=False) as data:
            backgrounds,targets=data["backgrounds"],data["targets"]
        for method in LABELS:
            folder=HERE/"results"/case/method
            summary=json.loads((folder/"summary.json").read_text())
            if summary["status"]!="complete":continue
            with np.load(folder/"mesh.npz",allow_pickle=False) as data:saved=data["xy_sections"].copy()
            runs=[]
            for repeat in range(5):
                start=perf_counter();operator=Extension(method,section,correspondence.collar,design.mapping.pitch)
                begin=perf_counter();xy=operator.solve(backgrounds,targets);solve=perf_counter()-begin
                total=perf_counter()-start
                np.testing.assert_allclose(xy,saved,rtol=0,atol=1e-9)
                runs.append(dict(setup_seconds=operator.info["setup_seconds"],solve_seconds=solve,total_seconds=total))
                del operator;gc.collect()
            times=[r["total_seconds"] for r in runs]
            summary.update(seconds_median=float(np.median(times)),seconds_min=min(times),seconds_max=max(times),
                setup_seconds_median=float(np.median([r["setup_seconds"] for r in runs])),
                solve_seconds_median=float(np.median([r["solve_seconds"] for r in runs])),repeats=5,
                timing_protocol="Serial cases and methods; fresh operator per repeat; setup plus all17 residual solves; geometry, embedding, validation and I/O excluded")
            write_json(folder/"summary.json",summary);write_json(folder/"timings.json",runs)
            print(case,method,round(summary["seconds_median"],4),flush=True)
    write_json(HERE/"runtime.json",dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        platform=platform.platform(),processor=platform.processor(),logical_cpus=os.cpu_count(),threads=2,
        timing_repeats=5,timing_scope="Fresh setup and solve on prepared geometry; serial runs"))

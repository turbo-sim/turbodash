"""Small helpers for immutable old/new impeller equivalence and API timings."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from uuid import uuid4
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"
ARCHIVE_SHA256 = "5f9b6bc5389a0868cb80e80310a6d72b911c0467a638048b53947674ef9d2704"
REFERENCE_COMMIT = "9550c992bec74047adb6ac19bbfb4fb70e1e07d0"
REFERENCE_MANIFEST_SHA256 = "adeaf2372f72c556db549f93a319ed39ded302879bd4d1945a4977df78c100d0"
PASS1_ARCHIVE_SHA256 = "0319975635c838fdee8c22ce896113a454c59dfaebeb0fa71ed75b2b82756508"
PROBE_U = np.array([0.15, 0.43, 0.76])
PROBE_V = np.array([0.17, 0.53, 0.83])
FD_STEP = 0.001
TOLERANCES = {
    "coordinates": {"rtol": 2e-11, "atol": 2e-11, "units": "m"},
    "angles": {"rtol": 2e-11, "atol": 1e-10, "units": "rad"},
    "thickness": {"rtol": 2e-11, "atol": 1e-13, "units": "m"},
    "normals": {"rtol": 2e-7, "atol": 2e-7, "units": "dimensionless"},
    "curvature": {"rtol": 2e-5, "atol": 2e-4, "units": "H:1/m; K:1/m^2"},
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shared_hashes(relative_paths=None):
    """Hash the recorded dependencies, or inventory the package for a new capture.

    An immutable reference pins the files its archived source used. Optional
    modules added later are not dependencies of that archived implementation.
    """
    package = (ROOT / "turbodash/geometry/blade_parametrization").resolve()
    if relative_paths is None:
        paths = sorted(package.glob("*.py"))
    else:
        paths = sorted((ROOT / relative_path).resolve() for relative_path in relative_paths)
        if any(path.parent != package or path.suffix != ".py" for path in paths):
            raise AssertionError("Frozen shared dependency leaves the scalar package.")
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in paths}


@contextmanager
def workspace_temporary_directory(prefix):
    # tempfile's Windows mode-0700 ACLs can exclude the restricted tool token.
    # These are owned scratch directories inside the benchmark workspace.
    path = (HERE / ("." + prefix + "-" + uuid4().hex)).resolve()
    if path.parent != HERE.resolve():
        raise RuntimeError("Scratch path leaves benchmark workspace.")
    path.mkdir(mode=0o777)
    try:
        yield path
    finally:
        if path.parent != HERE.resolve():
            raise RuntimeError("Refusing scratch cleanup outside workspace.")
        shutil.rmtree(path)


@contextmanager
def archived_api(archive, expected_sha256, alias):
    """Load archived source beside current geometry under a private alias.

    No source is imported from the current impeller package. The relative
    imports of maintained blade scalar laws resolve to the unchanged shared
    package; their hashes are recorded and checked separately.
    """
    if sha256(archive) != expected_sha256:
        raise RuntimeError("Frozen impeller archive SHA256 mismatch.")
    import turbodash.geometry  # parent package for relative shared imports

    with workspace_temporary_directory("reference-runtime") as directory:
        base = Path(directory).resolve()
        with zipfile.ZipFile(archive) as z:
            for entry in z.infolist():
                target = (base / entry.filename).resolve()
                if base not in target.parents and target != base:
                    raise RuntimeError("Unexpected path in frozen archive.")
            z.extractall(base)
        package = base / "turbodash/geometry/impeller"
        spec = importlib.util.spec_from_file_location(alias, package / "__init__.py", submodule_search_locations=[str(package)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[alias] = module
        try:
            spec.loader.exec_module(module)
            yield module
        finally:
            for name in list(sys.modules):
                if name == alias or name.startswith(alias + "."):
                    del sys.modules[name]


@contextmanager
def frozen_api():
    with archived_api(REFERENCE / "impeller_source.zip", ARCHIVE_SHA256, "turbodash.geometry._impeller_reference") as api:
        yield api


@contextmanager
def pass1_api():
    with archived_api(REFERENCE / "impeller_speedup_pass1.zip", PASS1_ARCHIVE_SHA256, "turbodash.geometry._impeller_speedup_pass1") as api:
        yield api


def case_configs(api):
    base = api.load_config(ROOT / "development/impeller/examples/reversible_impeller_zero_rake.yaml")
    cases = {"default": deepcopy(base)}
    for name, rake in (("positive_rake", 12.0), ("negative_rake", -12.0)):
        config = deepcopy(base)
        config["rake"]["angle_deg"] = rake
        cases[name] = config
    config = deepcopy(base)
    config["rake"]["mode"] = "free"
    config["sections"][-1]["stacking_offset_deg"] = 3.0
    cases["free_stacking"] = config
    config = deepcopy(base)
    config["dimensions"]["outlet_width"] *= 1.06
    config["dimensions"]["axial_length"] *= 1.025
    config["hub"]["bow"], config["shroud"]["bow"] = 0.012, -0.008
    config["blade_edges"].update(leading_hub=0.02, leading_shroud=0.03, trailing_hub=0.98, trailing_shroud=0.97, leading_bow=0.008, trailing_bow=-0.004)
    cases["channel_footprint"] = config
    config = deepcopy(base)
    for section, inlet, outlet, location, fraction in zip(config["sections"], [-34.0, -52.0], [-30.0, -32.0], [0.33, 0.36], [0.08, 0.09]):
        section["camberline"].update(inlet_metal_angle_deg=inlet, outlet_metal_angle_deg=outlet, turning_location=0.47, turning_concentration=1.3)
        section["thickness"].update(maximum_thickness_location=location, leading_edge_fraction=fraction, trailing_edge_fraction=fraction)
    config["sections"][-1]["thickness"]["maximum_thickness_m"] *= 0.88
    cases["varied_sections"] = config
    config = deepcopy(base)
    middle = deepcopy(base["sections"][0])
    middle["v"] = 0.43
    middle["camberline"].update(inlet_metal_angle_deg=-43.0, outlet_metal_angle_deg=-31.0, turning_location=0.55)
    middle["thickness"]["maximum_thickness_m"] *= 0.94
    config["sections"].insert(1, middle)
    cases["multi_span"] = config
    config = deepcopy(base)
    config["control_point_displacements"] = {"hub": {3: [0.003, -0.002]}, "shroud": {2: [-0.002, 0.001]}}
    cases["wall_displacement"] = config
    config = deepcopy(base)
    config["numerics"].update(streamwise_points=81, spanwise_points=9, integration_points=1001)
    cases["alternate_numerics"] = config
    return cases


def _section_at(api, geometry, v, u, *, legacy_signature=None):
    kernel = sys.modules[api.__name__ + ".geometry"]
    control = kernel._interpolate_section(geometry.config, geometry.mapping, float(v))
    # The historical rake kernel uses theta[-1] for the true TE rotation.
    # Always include the physical endpoints, then select the requested points.
    anchored = np.r_[0.0, u, 1.0]
    if legacy_signature is None:
        legacy_signature = "blade_count" in inspect.signature(kernel._build_section).parameters
    args = [geometry.mapping, control, anchored, geometry.config["numerics"]["integration_points"]]
    if legacy_signature:
        args.extend([geometry.blade_count, False])  # frozen original/pass1 only
    section = kernel._build_section(*args, rake=geometry.rake_control)
    return SimpleNamespace(**{name: getattr(section, name)[1:-1] for name in (
        "plus", "minus", "camber", "beta", "theta", "target_thickness_m", "measured_thickness_m")})


def evaluated_arrays(api, geometry):
    result = {name: np.asarray(getattr(geometry, name)) for name in ("u", "v", "plus", "minus", "camber")}
    for name in ("beta", "theta", "target_thickness_m", "measured_thickness_m"):
        result["sections_" + name] = np.stack([getattr(s, name) for s in geometry.sections])
    uq = (PROBE_U[:, None] + FD_STEP * np.array([-1, 0, 1])).ravel()
    result["probe_u"], result["probe_v"] = PROBE_U.copy(), PROBE_V.copy()
    builder = sys.modules[api.__name__ + ".geometry"]._build_section
    legacy_signature = "blade_count" in inspect.signature(builder).parameters
    all_sections = [[_section_at(api, geometry, v + dv * FD_STEP, uq, legacy_signature=legacy_signature) for dv in (-1, 0, 1)] for v in PROBE_V]
    for name in ("plus", "minus", "camber"):
        # (v-centre, v-stencil, u-centre, u-stencil, xyz)
        p = np.array([[getattr(s, name).reshape(3, 3, 3) for s in row] for row in all_sections])
        centre = p[:, 1, :, 1]
        du = (p[:, 1, :, 2] - p[:, 1, :, 0]) / (2 * FD_STEP)
        dv = (p[:, 2, :, 1] - p[:, 0, :, 1]) / (2 * FD_STEP)
        duu = (p[:, 1, :, 2] - 2 * centre + p[:, 1, :, 0]) / FD_STEP**2
        dvv = (p[:, 2, :, 1] - 2 * centre + p[:, 0, :, 1]) / FD_STEP**2
        duv = (p[:, 2, :, 2] - p[:, 2, :, 0] - p[:, 0, :, 2] + p[:, 0, :, 0]) / (4 * FD_STEP**2)
        normal = np.cross(du, dv)
        normal /= np.linalg.norm(normal, axis=-1)[..., None]
        dot = lambda a, b: np.sum(a * b, axis=-1)
        e, f, g = dot(du, du), dot(du, dv), dot(dv, dv)
        l, m, n = dot(duu, normal), dot(duv, normal), dot(dvv, normal)
        det = e * g - f**2
        result["probe_" + name] = centre
        result["normal_" + name] = normal
        result["mean_curvature_" + name] = (e * n - 2 * f * m + g * l) / (2 * det)
        result["gaussian_curvature_" + name] = (l * n - m**2) / det
    for name in ("beta", "theta", "target_thickness_m", "measured_thickness_m"):
        result["probe_" + name] = np.array([getattr(row[1], name).reshape(3, 3)[:, 1] for row in all_sections])
    if not all(np.all(np.isfinite(a)) for a in result.values()):
        raise AssertionError("Non-finite reference/probe values.")
    return result


def array_group(key):
    if key in ("u", "v", "probe_u", "probe_v"):
        return "exact"
    if key.startswith("normal_"):
        return "normals"
    if "curvature_" in key:
        return "curvature"
    if key.endswith(("beta", "theta")):
        return "angles"
    if "thickness_m" in key:
        return "thickness"
    return "coordinates"


def compare_arrays(actual, reference):
    if set(actual) != set(reference):
        raise AssertionError("Reference array keys differ.")
    details = {}
    for key, wanted in reference.items():
        got = actual[key]
        if got.shape != wanted.shape:
            raise AssertionError(f"{key}: shape {got.shape} differs from frozen {wanted.shape}")
        group = array_group(key)
        if group == "exact":
            np.testing.assert_array_equal(got, wanted, err_msg=key)
        else:
            tolerance = TOLERANCES[group]
            np.testing.assert_allclose(got, wanted, rtol=tolerance["rtol"], atol=tolerance["atol"], err_msg=key)
        details[key] = {"group": group, "maximum_absolute_difference": float(np.max(np.abs(got-wanted))), "shape": list(got.shape)}
    return details


def load_manifest():
    path = REFERENCE / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError("Immutable reference missing; tests never regenerate it. Run the explicit capture command only when creating a new approved reference.")
    if sha256(path) != REFERENCE_MANIFEST_SHA256:
        raise AssertionError("Frozen reference manifest/configs changed.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["archive_sha256"] != ARCHIVE_SHA256 or sha256(REFERENCE / "impeller_source.zip") != ARCHIVE_SHA256:
        raise AssertionError("Frozen source archive changed.")
    if manifest["shared_dependencies"] != shared_hashes(manifest["shared_dependencies"]):
        raise AssertionError("Shared scalar dependencies changed since reference capture.")
    for item in manifest["cases"]:
        if sha256(REFERENCE / item["array_file"]) != item["array_sha256"]:
            raise AssertionError("Frozen array artifact changed: " + item["name"])
    return manifest


def verify_current(api):
    manifest = load_manifest()
    results = []
    for case in manifest["cases"]:
        variants = {}
        for mode in ("uncached", "cold_cache", "warm_cache"):
            if mode == "cold_cache":
                api.clear_geometry_cache()
            geometry = api.build_impeller(case["config"], use_cache=mode != "uncached")
            with np.load(REFERENCE / case["array_file"], allow_pickle=False) as frozen:
                variants[mode] = compare_arrays(evaluated_arrays(api, geometry), dict(frozen))
        results.append({"name": case["name"], "passed": True, "variants": variants})
    return results

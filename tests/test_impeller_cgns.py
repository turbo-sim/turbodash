"""The real impeller app worker delivers solver-oriented CGNS inside its ZIP."""

from io import BytesIO
import json
import tempfile
import time
from zipfile import ZipFile

import numpy as np
import pytest

from turbodash.apps.app_impeller.model import default_config
from turbodash.apps.shared import mesh_jobs
from turbodash.geometry.impeller.meshing import _configuration_for_design, build_design
from turbodash.meshing.kernel.io.cgns_adf import read_adf


@pytest.mark.parametrize("splitters", [False, True])
def test_cgns_defaults_cover_each_named_wall(splitters):
    config = default_config()
    config["construction"]["splitters"] = splitters
    if splitters:
        config["blade_count"] = (config["blade_count"] + 1) // 2
    design = build_design(config)
    settings = _configuration_for_design(design)[0]["mesh"]["cgns"]
    assert settings["enabled"]
    assert settings["filename"] == "impeller.cgns"
    assert settings["length_scale"] == 0.001
    walls = {"blade", "hub", "shroud"} | ({"splitter"} if splitters else set())
    assert all(settings["boundary_types"][name] == "BCWallViscous" for name in walls)


@pytest.mark.parametrize("splitters", [False, True], ids=["main", "main_and_splitter"])
def test_real_app_worker_cgns_archive(tmp_path, tmp_path_factory, monkeypatch, splitters):
    pytest.importorskip("gmsh")
    # The subprocess imports its own cache root from this private TEMP directory.
    # A short name leaves room for the cache's hash/atomic-staging filenames
    # under Windows' native path-length limit.
    private = tmp_path_factory.mktemp("cgns")
    monkeypatch.setenv("TEMP", str(private))
    monkeypatch.setenv("TMP", str(private))
    monkeypatch.setattr(tempfile, "tempdir", str(private))
    monkeypatch.setattr(mesh_jobs, "CACHE_ROOT", private / "turbodash_mesh_jobs")
    monkeypatch.setattr(mesh_jobs, "_PROCESSES", {})
    config = default_config()
    config["construction"]["splitters"] = splitters
    if splitters:
        config["blade_count"] = (config["blade_count"] + 1) // 2
    options = dict(
        target_size_mm=30.0,
        first_height_mm=0.24,
        span_layers=25,
        endwall_hub_first_height_mm=0.8,
        endwall_linked=True,
    )
    handle = mesh_jobs.start_impeller_job(config, options)
    try:
        deadline = time.monotonic() + 240
        while True:
            status = mesh_jobs.job_status(handle)
            if status["state"] != "running":
                break
            assert time.monotonic() < deadline, status
            time.sleep(0.25)
        folder = mesh_jobs.job_directory(handle)
        assert status["state"] == "complete", (
            status,
            (folder / "worker.log").read_text(encoding="utf-8"),
        )
        manifest = status["manifest"]
        assert manifest["paths"]["cgns"] == "impeller.cgns"
        assert manifest["export"]["file"] == "impeller.cgns"
        assert manifest["timings"]["cgns_export_s"] > 0
        assert manifest["timings"]["total_s"] >= manifest["timings"]["cgns_export_s"]
        assert status["fraction"] == 1

        # Validate the delivered bytes, not just the exporter return value.
        with ZipFile(BytesIO(mesh_jobs.mesh_archive(handle))) as archive:
            assert {"impeller.cgns", "cgns_export.json", "README.txt"} <= set(
                archive.namelist()
            )
            assert not {"request.json", "status.json", "worker.log"} & set(
                archive.namelist()
            )
            path = tmp_path / "downloaded.cgns"
            path.write_bytes(archive.read("impeller.cgns"))
            assert json.loads(archive.read("cgns_export.json")) == manifest["export"]
        base = read_adf(str(path)).get(label="CGNSBase_t")
        zone = base.get(label="Zone_t")
        np.testing.assert_array_equal(base.data, [3, 3])
        xyz = np.column_stack(
            [
                zone.get("GridCoordinates").get("Coordinate" + axis).data
                for axis in "XYZ"
            ]
        )
        with np.load(folder / "volume_data.npz") as native:
            np.testing.assert_allclose(xyz, native["xyz"] * 0.001, rtol=0, atol=1e-14)
            expected = np.concatenate(
                [
                    np.column_stack(
                        (
                            np.full(len(native[key]), {5: 17, 6: 14}[int(key[6:])]),
                            native[key] + 1,
                        )
                    ).ravel()
                    for key in native.files
                    if key.startswith("cells_")
                ]
            )
        np.testing.assert_array_equal(
            zone.get("fluid_domain").get("ElementConnectivity").data.ravel(), expected
        )
        units = base.get(label="DimensionalUnits_t").data
        assert b"".join(units[:, 1]).strip() == b"Meter"
        walls = {"blade", "hub", "shroud"} | ({"splitter"} if splitters else set())
        patches = zone.get(label="ZoneBC_t")
        assert {child.name for child in patches.children} == walls | {
            "inlet",
            "outlet",
            "periodic_left",
            "periodic_right",
        }
        for name in walls:
            assert patches.get(name).text == "BCWallViscous"
        for name, patch in manifest["export"]["boundaries"].items():
            bc = patches.get(name)
            assert bc.get("GridLocation").text == "FaceCenter"
            np.testing.assert_array_equal(
                bc.get("PointRange").data,
                [[patch["first_element"], patch["last_element"]]],
            )
        interfaces = zone.get("ZoneGridConnectivity")
        right = interfaces.get("right_to_left")
        left = interfaces.get("left_to_right")
        np.testing.assert_array_equal(
            right.get("PointList").data, left.get("PointListDonor").data
        )
        np.testing.assert_array_equal(
            left.get("PointList").data, right.get("PointListDonor").data
        )
        for interface in (right, left):
            periodic = interface.get("GridConnectivityProperty").get("Periodic")
            angle = periodic.get("RotationAngle").data
            assert abs(float(angle[2])) == pytest.approx(
                2 * np.pi / config["blade_count"], rel=1e-6
            )
            np.testing.assert_array_equal(periodic.get("Translation").data, [0, 0, 0])
            nodes = interface.get("PointList").data.ravel() - 1
            donors = interface.get("PointListDonor").data.ravel() - 1
            c, s = np.cos(float(angle[2])), np.sin(float(angle[2]))
            rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            np.testing.assert_allclose(
                xyz[nodes] @ rotation.T, xyz[donors], rtol=0, atol=3e-8
            )
        with ZipFile(
            BytesIO(mesh_jobs.mesh_archive(handle, reference_only=True))
        ) as archive:
            assert "impeller.cgns" not in archive.namelist()
    finally:
        process = mesh_jobs._PROCESSES.get(handle["id"])
        if process is not None:
            if process.poll() is None:
                mesh_jobs.cancel_job(handle)
            process.wait(timeout=10)

"""TurboGrid import geometry, splitter grouping and accepted-design downloads."""

import base64
from copy import deepcopy
from io import BytesIO, StringIO
from zipfile import ZipFile

import numpy as np
import pytest
import yaml

from turbodash.apps.app_impeller import model
from turbodash.geometry.impeller import build_impeller
from turbodash.io.turbogrid_impeller import build_impeller_turbogrid_files


def read_profiles(text):
    blades = {}
    for line in text.splitlines():
        if line.startswith("## "):
            profiles = blades.setdefault(line[3:], [])
        elif line.startswith("# "):
            profile = {"points": [], "le": [], "te": []}
            profiles.append(profile)
        elif line.strip():
            values = line.split()
            if len(values) == 4:
                profile[values[3]].append(len(profile["points"]))
            profile["points"].append([float(value) for value in values[:3]])
    return blades


@pytest.fixture(scope="module")
def config():
    source = model.default_config()
    source["numerics"].update(
        streamwise_points=41, spanwise_points=5, integration_points=501
    )
    source["rake"]["angle_deg"] = 8
    return source


@pytest.mark.parametrize("finish", ["rounded", "cut_off", "denton"])
@pytest.mark.parametrize("splitters", [False, True])
def test_export_matches_authoritative_geometry_with_units_and_two_blade_sets(
    config, finish, splitters
):
    source = deepcopy(config)
    source["construction"].update(splitters=splitters, splitter_length_fraction=0.7)
    for control in source["sections"]:
        control["thickness"] = (
            {
                "family": "denton",
                "maximum_thickness_m": 0.004,
                "leading_edge_thickness_m": 0.0005,
                "trailing_edge_thickness_m": 0.0003,
            }
            if finish == "denton"
            else {**control["thickness"], "trailing_edge_shape": finish}
        )
    before = deepcopy(source)
    geometry = build_impeller(source)
    files = build_impeller_turbogrid_files(geometry, span_sections=3)
    assert source == before
    settings = dict(
        line.split(": ", 1)
        for line in files["BladeGen.inf"].splitlines()
        if ": " in line
    )
    assert settings["Axis of Rotation"] == "X"
    assert settings["Geometry Units"] == "MM"
    assert int(settings["Number of Blade Sets"]) == source["blade_count"]
    assert int(settings["Number of Blades Per Set"]) == 1 + splitters
    assert settings["Blade 0 TE"] == (
        "CutOffEnd" if finish == "cut_off" else "EllipseEnd"
    )
    profiles = read_profiles(files[settings["Profile Data File"]])
    assert set(profiles) == ({"blade", "splitter"} if splitters else {"blade"})
    for name, sections in profiles.items():
        family = geometry if name == "blade" else geometry.splitter
        assert len(sections) == 3
        for eta, profile in zip((0.01, 0.5, 0.99), sections):
            section = family.section(eta)
            points = np.asarray(profile["points"])
            assert np.isfinite(points).all()
            assert profile["le"] == [0] and len(profile["te"]) == 1
            # Axial extrema are unsuitable for radial impellers. Compare with
            # the known source edges and verify the X-axis permutation instead.
            np.testing.assert_allclose(
                points[0], section.plus[0][[2, 0, 1]] * 1000, atol=1e-10
            )
            if finish != "cut_off":
                np.testing.assert_allclose(
                    points[profile["te"][0]],
                    section.plus[-1][[2, 0, 1]] * 1000,
                    atol=1e-10,
                )
            segments = np.linalg.norm(
                np.diff(np.vstack((points, points[:1])), axis=0), axis=1
            )
            assert segments.min() > 1e-6
    for name, eta in (("hub", 0), ("shroud", 1)):
        wall = np.loadtxt(StringIO(files[settings[f"{name.title()} Data File"]]))
        expected = geometry.channel.point(np.linspace(0, 1, 201), eta) * 1000
        np.testing.assert_allclose(wall[20:-20, :2], expected, atol=1e-10)
        assert np.all(wall[:, 2] == 0)
        assert np.linalg.norm(wall[0, :2] - expected[0]) >= 2
        assert np.linalg.norm(wall[-1, :2] - expected[-1]) >= 2
    metadata = yaml.safe_load(files["metadata.yaml"])
    assert metadata["source_fingerprint"] == geometry.fingerprint
    assert yaml.safe_load(files["source_impeller.yaml"]) == geometry.config


def test_app_export_returns_current_zip_and_rejects_changed_identity(config):
    geometry = model.validate_config(config)
    request = dict(
        config=geometry.config,
        revision=7,
        fingerprint=geometry.fingerprint,
        request_id=3,
    )
    packet = model.turbogrid_export_packet(request)
    assert packet["valid"] is True
    assert packet["request_id"] == 3 and packet["revision"] == 7
    assert packet["download"]["type"] == "application/zip"
    with ZipFile(BytesIO(base64.b64decode(packet["download"]["content"]))) as archive:
        assert {
            "BladeGen.inf",
            "hub.curve",
            "shroud.curve",
            "profile.curve",
            "metadata.yaml",
            "source_impeller.yaml",
            "README.txt",
        } == set(archive.namelist())
        assert (
            yaml.safe_load(archive.read("metadata.yaml"))["source_fingerprint"]
            == geometry.fingerprint
        )
    changed = deepcopy(request)
    changed["config"]["blade_count"] += 1
    failed = model.turbogrid_export_packet(changed)
    assert failed["valid"] is False
    assert failed["request_id"] == 3 and "changed" in failed["error"]

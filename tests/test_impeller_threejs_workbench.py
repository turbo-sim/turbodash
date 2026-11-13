"""Behavior of section-specific editing and Python meridional gestures."""

from copy import deepcopy
import numpy as np
from numpy.testing import assert_allclose
from turbodash.apps.app_impeller import angle_handles, model, wall_handles, walls


def test_selecting_shroud_angle_law_preserves_hub_and_source():
    source = model.default_config()
    before = deepcopy(source)
    changed = angle_handles.select_family(source, "quartic_bezier", "shroud")
    assert source == before
    assert changed["sections"][0] == source["sections"][0]
    assert changed["sections"][-1]["camberline"]["family"] == "quartic_bezier"


def test_wall_angular_pointer_mapping_runs_in_python_and_retains_length():
    config = model.default_config()
    handle = next(
        h
        for h in wall_handles.descriptors(config)["hub"]
        if h["kind"] == "tangent" and h["end"] == "inlet"
    )
    angle = 37.0
    length = config["hub"]["inlet_tangent_length_m"]
    direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    position = np.asarray(handle["pivot"]) + 1000 * length * direction
    changed = wall_handles.edit(config, "hub", handle["index"], position, mode="angle")
    assert_allclose(changed["hub"]["inlet_angle_deg"], angle, atol=1e-12)
    assert changed["hub"]["inlet_tangent_length_m"] == length


def test_accepted_meridional_packet_uses_python_curves_and_all_control_points():
    geometry = model.validate_config(model.default_config())
    packet = walls.overlay_data(geometry, geometry._app_disk, 4)
    assert packet["revision"] == 4
    for section in ("hub", "shroud"):
        samples = np.linspace(0, 1, 161)
        assert_allclose(
            packet["wall_curves"][section],
            1000 * getattr(geometry.channel, section).point(samples),
        )
        assert len(packet["wall_control_points"][section]) == 4
        assert len(packet["parameter_handles"][section]) == 4


def test_display_fill_preserves_concave_metal_area_and_accepts_folded_outlines():
    points = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], dtype=float)
    patch = walls._filled_patch(points)
    vertices, faces = np.asarray(patch["vertices"]), np.asarray(patch["faces"])
    triangles = vertices[faces]
    a, b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    area = 0.5 * np.sum(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))
    assert_allclose(area, 3.0)
    assert len(faces) == 4
    folded = walls._filled_patch([[0, 0], [1, 1], [0, 1], [1, 0]])
    assert len(folded["faces"]) > 0
    assert np.isfinite(folded["vertices"]).all()

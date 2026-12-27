"""Varied-scene regression for open worlds, parking lots, and dense previews."""

import math
import os
import sys
import time

import bpy
import numpy as np


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics import realtime, renderer


def _clear_objects():
    if realtime._state is not None:
        bpy.ops.blend_acoustics.stop()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def _configure():
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.sample_rate = "48000"
    settings.duration = 0.08
    settings.max_reflections = 0
    settings.max_reflection_paths = 32
    settings.max_transmission_bounces = 0
    settings.diffuse_reverb = True
    settings.air_absorption = False
    settings.normalize = False
    settings.realtime_loop = False
    settings.realtime_gpu = False
    settings.channel_layout = "STEREO"
    return settings


def _add_listener_and_speaker(speaker_position=(2.0, 0.0, 0.0)):
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = speaker_position
    bpy.context.view_layer.update()
    return listener, speaker


def _response(speaker, surfaces, bounds, settings, frame=None):
    if frame is None:
        frame = renderer._listener_frame(bpy.context.scene)
    return renderer._speaker_impulse_response(
        speaker,
        frame[0],
        frame[1],
        frame[2],
        frame[3],
        surfaces,
        bounds,
        settings,
        48000,
        4800,
        343.0,
        17,
        channels=2,
    )


def _assert_no_open_world_tail(speaker, surfaces, bounds, settings, frame=None):
    settings.diffuse_reverb = True
    with_tail = _response(speaker, surfaces, bounds, settings, frame)
    settings.diffuse_reverb = False
    without_tail = _response(speaker, surfaces, bounds, settings, frame)
    assert any(np.any(band) for band in without_tail)
    for band in range(3):
        assert np.all(np.isfinite(with_tail[band]))
        assert np.allclose(with_tail[band], without_tail[band]), (
            "an open/parking-lot scene acquired a diffuse tail"
        )


def _quad_surfaces(vertices, absorption=0.1):
    a, b, c, d = (np.asarray(vertex, dtype=np.float64) for vertex in vertices)
    surfaces = []
    for points in ((a, b, c), (a, c, d)):
        cross = np.cross(points[1] - points[0], points[2] - points[0])
        area = 0.5 * float(np.linalg.norm(cross))
        surfaces.append(
            renderer.Surface(
                np.asarray(points, dtype=np.float64),
                cross / np.linalg.norm(cross),
                area,
                np.array([absorption] * 3, dtype=np.float64),
                0.1,
                0.0,
            )
        )
    return surfaces


def _settle(state, timeout=20.0):
    deadline = time.monotonic() + timeout
    while (
        state._deferred_rebuild is not None
        or state._convolution_future is not None
        or state._pending_convolution is not None
    ):
        if time.monotonic() > deadline:
            raise AssertionError("varied-scene preview did not settle")
        state.update()
        time.sleep(0.003)
    state.update()
    time.sleep(0.08)
    state._update_convolution_fades()


def _check_open_world_and_head_response():
    _clear_objects()
    listener, speaker = _add_listener_and_speaker()
    settings = _configure()
    surfaces, bounds = renderer._scene_surfaces(bpy.context.scene, 128)
    assert not surfaces and bounds is None
    frame = renderer._listener_frame(bpy.context.scene)
    source = np.array(tuple(speaker.matrix_world.translation), dtype=np.float64)
    assert renderer._enclosure_factor(source, frame[0], surfaces, bounds) == 0.0

    # The analytic head model keeps a right source's far-ear delay longer and
    # its high-frequency far-ear gain lower, without hard-panning.
    gains, delays = renderer._spatial_channel_response(
        np.array([1.0, 0.0, 0.0]),
        frame[1],
        frame[2],
        frame[3],
        2,
        2,
        speed_of_sound=343.0,
    )
    assert delays[0] > delays[1] and gains[0] < gains[1]

    _assert_no_open_world_tail(speaker, surfaces, bounds, settings, frame)
    initial = _response(speaker, surfaces, bounds, settings, frame)
    listener.rotation_euler.z = 0.8
    bpy.context.view_layer.update()
    rotated_frame = renderer._listener_frame(bpy.context.scene)
    rotated = _response(speaker, surfaces, bounds, settings, rotated_frame)
    assert not all(np.allclose(a, b) for a, b in zip(initial, rotated)), (
        "fixed-location head rotation did not change the impulse response"
    )


def _check_parking_lot():
    _clear_objects()
    bpy.ops.mesh.primitive_plane_add(size=30.0, location=(0.0, 0.0, -1.0))
    ground = bpy.context.object
    ground.data.materials.append(bpy.data.materials.new("Parking Lot Ground"))
    for location, scale in (
        ((0.0, 5.0, 1.0), (5.0, 0.1, 2.0)),
        ((-5.0, 0.0, 1.0), (0.1, 5.0, 2.0)),
        ((5.0, 0.0, 1.0), (0.1, 5.0, 2.0)),
    ):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
        wall = bpy.context.object
        wall.scale = scale
        wall.data.materials.append(bpy.data.materials.new("Parking Lot Wall"))
    listener, speaker = _add_listener_and_speaker((2.0, 0.0, 0.0))
    settings = _configure()
    surfaces, bounds = renderer._scene_surfaces(bpy.context.scene, 256)
    assert surfaces
    frame = renderer._listener_frame(bpy.context.scene)
    source = np.array(tuple(speaker.matrix_world.translation), dtype=np.float64)
    assert renderer._enclosure_factor(source, frame[0], surfaces, bounds) == 0.0
    _assert_no_open_world_tail(speaker, surfaces, bounds, settings, frame)

    settings.diffuse_reverb = True
    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    _settle(state)
    assert state.active and not state.reverb_voices
    assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}


def _check_cross_hallway():
    _clear_objects()
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (-2.0, 3.0, 0.0)
    settings = _configure()
    surfaces = _quad_surfaces(
        [(0.0, 0.0, -2.0), (0.0, 4.0, -2.0),
         (0.0, 4.0, 2.0), (0.0, 0.0, 2.0)]
    )
    surfaces += _quad_surfaces(
        [(0.0, 0.0, -2.0), (4.0, 0.0, -2.0),
         (4.0, 0.0, 2.0), (0.0, 0.0, 2.0)]
    )
    surfaces += _quad_surfaces(
        [(0.0, 0.0, -2.0), (0.0, -4.0, -2.0),
         (0.0, -4.0, 2.0), (0.0, 0.0, 2.0)]
    )
    surfaces += _quad_surfaces(
        [(0.0, 0.0, -2.0), (-4.0, 0.0, -2.0),
         (-4.0, 0.0, 2.0), (0.0, 0.0, 2.0)]
    )
    bounds = (
        np.array([-4.0, -4.0, -2.0], dtype=np.float64),
        np.array([4.0, 4.0, 2.0], dtype=np.float64),
    )
    frame = (
        np.array([3.0, -2.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, -1.0], dtype=np.float64),
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
    )
    source = np.array(tuple(speaker.matrix_world.translation), dtype=np.float64)
    assert renderer._enclosure_factor(source, frame[0], surfaces, bounds) == 0.0
    _assert_no_open_world_tail(speaker, surfaces, bounds, settings, frame)


def _check_dense_preview():
    _clear_objects()
    bpy.ops.mesh.primitive_cube_add(size=12.0)
    room = bpy.context.object
    room.data.materials.append(bpy.data.materials.new("Dense Preview Room"))
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    speakers = []
    for x, y in ((-2.0, -2.0), (2.0, -2.0), (-2.0, 2.0), (2.0, 2.0)):
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker = bpy.context.object
        speaker.location = (x, y, 0.0)
        speakers.append(speaker)
    settings = _configure()
    settings.diffuse_reverb = False
    settings.max_reflections = 1
    settings.duration = 0.05
    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    _settle(state)
    assert state.active and len(state.voices) == len(speakers)
    direct_handles = [handle for _, handle in state.voices]
    listener.location = (0.3, -0.2, 0.1)
    speakers[0].location = (-1.5, -1.0, 0.2)
    state.update()
    _settle(state)
    assert state.active
    assert [handle for _, handle in state.voices] == direct_handles
    assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}


def main():
    blend_acoustics.register()
    try:
        _check_open_world_and_head_response()
        _check_parking_lot()
        _check_cross_hallway()
        _check_dense_preview()
        print("VARIED SCENE AND DENSE PREVIEW TEST PASSED")
    finally:
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

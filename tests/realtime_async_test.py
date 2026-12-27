"""Regressions for asynchronous preview snapshots and device fallback."""

import hashlib
import math
import os
import sys
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import bpy
import numpy as np


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics import realtime, renderer


def _clear_objects():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def _settle(state, timeout=30.0):
    """Drain both worker and deferred-rebuild states without blocking audio."""
    deadline = time.monotonic() + timeout
    while (
        state._deferred_rebuild is not None
        or state._convolution_future is not None
        or state._pending_convolution is not None
    ):
        if time.monotonic() > deadline:
            raise AssertionError("preview worker did not settle")
        state.update()
        time.sleep(0.003)
    state.update()
    time.sleep(0.12)
    state._update_convolution_fades()


def _active_records(state):
    return [
        record for record in state._convolution_records if not record["fading_out"]
    ]


def _check_async_generation():
    """A newer pending frame supersedes a completed worker result."""
    state = object.__new__(realtime.RealtimePreview)
    state.scene = SimpleNamespace(
        blend_acoustics=SimpleNamespace(acoustic_backend="IMAGE_SOURCE")
    )
    state.active = True
    state._convolution_executor = ThreadPoolExecutor(max_workers=1)
    state._convolution_future = None
    state._convolution_future_generation = -1
    state._convolution_generation = 0
    state._pending_convolution = None
    installed = []
    state._convolution_jobs = lambda frame: [{"frame": frame}]
    state._install_convolution = lambda prepared: installed.append(prepared)

    started = threading.Event()
    release = threading.Event()
    original_worker = realtime._convolution_worker

    def controlled_worker(jobs):
        frame = jobs[0]["frame"]
        if frame == "first":
            started.set()
            if not release.wait(5.0):
                raise RuntimeError("test did not release the first worker")
        if frame == "failure":
            raise RuntimeError("forced worker failure")
        return [{"pointer": frame}]

    realtime._convolution_worker = controlled_worker
    try:
        state._queue_convolution("first")
        assert started.wait(5.0), "the first worker did not start"
        state._queue_convolution("second")
        state._queue_convolution("third")
        assert state._pending_convolution == "third"
        release.set()

        first_future = state._convolution_future
        first_future.result(timeout=5.0)
        state._poll_convolution()
        # The first result is stale once second/third have been queued.  It is
        # discarded rather than briefly played; only the newest frame installs.
        assert installed == [], installed
        assert state._convolution_future is not None

        third_future = state._convolution_future
        third_future.result(timeout=5.0)
        state._poll_convolution()
        assert installed == [[{"pointer": "third"}]], installed
        assert state._convolution_future is None

        # A replacement that cannot be prepared must not erase the last good
        # graph (the install callback is not called for a failed future).
        state._queue_convolution("failure")
        failed_future = state._convolution_future
        failed_future.exception(timeout=5.0)
        state._poll_convolution()
        assert installed == [[{"pointer": "third"}]], installed
    finally:
        release.set()
        realtime._convolution_worker = original_worker
        state.active = False
        state._convolution_executor.shutdown(wait=True, cancel_futures=True)


def _check_device_fallback():
    """Force constructor failure and fall back to a real default device."""
    settings = bpy.context.scene.blend_acoustics
    original_layout = settings.channel_layout
    original_device_type = realtime.aud.Device
    original_devices = realtime._audio_devices.copy()

    def unavailable_device(*args, **kwargs):
        if not args and not kwargs:
            # Keep the actual Blender aud device, rather than a fake stereo
            # object, so _configure_device observes its real channel count/rate.
            return original_device_type()
        raise RuntimeError("forced multichannel device failure")

    try:
        realtime._audio_devices.clear()
        realtime.aud.Device = unavailable_device
        settings.channel_layout = "SURROUND_5_1"
        device = realtime._get_audio_device(6)

        preview = object.__new__(realtime.RealtimePreview)
        preview.scene = bpy.context.scene
        preview._configure_device()
        assert preview.device is device
        assert preview.requested_channels == 6
        assert preview.channels == int(device.channels) == 2
        assert preview.device_rate == int(device.rate) == 48000
        assert preview.rate == int(settings.sample_rate)
        assert any("instead of 6" in warning for warning in preview.warnings)
    finally:
        realtime.aud.Device = original_device_type
        realtime._audio_devices.clear()
        realtime._audio_devices.update(original_devices)
        settings.channel_layout = original_layout


def _check_partial_speaker_failure():
    """A failed speaker keeps its graph while healthy speakers crossfade."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    first = bpy.context.object
    first.location = (-1.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    second = bpy.context.object
    second.location = (1.0, 0.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.use_viewport_listener = False
    settings.duration = 0.2
    settings.max_reflections = 0
    settings.diffuse_reverb = False
    settings.normalize = False
    settings.realtime_loop = True
    settings.realtime_gpu = False
    settings.channel_layout = "STEREO"

    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    assert state is not None and state.active
    time.sleep(0.12)
    state._update_convolution_fades()
    assert len(state._convolution_records) == 2, state._convolution_records
    old_records = {
        obj.as_pointer(): record
        for obj, record in (
            (record["obj"], record) for record in state._convolution_records
        )
    }
    failed_pointer = second.as_pointer()
    healthy_pointer = first.as_pointer()
    failed_old = old_records[failed_pointer]
    healthy_old = old_records[healthy_pointer]

    original_prepare = realtime._prepare_convolution_sound

    def fail_one_speaker(**job):
        if job["pointer"] == failed_pointer:
            raise RuntimeError("forced partial-speaker failure")
        return original_prepare(**job)

    realtime._prepare_convolution_sound = fail_one_speaker
    try:
        state._refresh_convolution()
        failed_current = next(
            record
            for record in state._convolution_records
            if record["obj"].as_pointer() == failed_pointer
            and record["handle"] == failed_old["handle"]
        )
        assert not failed_current["fading_out"], failed_current
        assert failed_old["handle"].status, "failed speaker's previous graph stopped"

        healthy_old_current = next(
            record
            for record in state._convolution_records
            if record["obj"].as_pointer() == healthy_pointer
            and record["handle"] == healthy_old["handle"]
        )
        assert healthy_old_current["fading_out"], healthy_old_current
        assert any(
            record["obj"].as_pointer() == healthy_pointer
            and record["handle"] != healthy_old["handle"]
            and not record["fading_out"]
            for record in state._convolution_records
        ), "healthy speaker did not install its replacement graph"
        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
    finally:
        realtime._prepare_convolution_sound = original_prepare
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()


def _check_normalization_transaction():
    """A reference failure rejects the whole replacement graph set."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    first = bpy.context.object
    first.location = (-1.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    second = bpy.context.object
    second.location = (1.0, 0.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.use_viewport_listener = False
    settings.duration = 0.1
    settings.max_reflections = 0
    settings.diffuse_reverb = False
    settings.realtime_loop = False
    settings.realtime_gpu = False
    settings.normalize = True
    settings.channel_layout = "STEREO"

    original_peak = realtime._normalization_reference_peak
    failed = []

    def controlled_peak(samples, obj, settings, **kwargs):
        x = float(obj.matrix_world.translation.x)
        if x > 0.0 and failed:
            raise RuntimeError("forced normalization reference failure")
        return 2.0 if x > 0.0 else 1.0

    realtime._normalization_reference_peak = controlled_peak
    try:
        assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
        state = realtime._state
        time.sleep(0.12)
        state._update_convolution_fades()
        initial = {
            record["obj"].as_pointer(): record
            for record in state._convolution_records
            if not record["fading_out"]
        }
        assert len(initial) == 2, initial
        assert all(abs(record["gain"] - 0.95 / 3.0) < 1.0e-12 for record in initial.values())

        failed.append(True)
        state._refresh_convolution()
        current = [
            record for record in state._convolution_records
            if not record["fading_out"]
        ]
        assert len(current) == 2, current
        for record in current:
            pointer = record["obj"].as_pointer()
            assert record["handle"] == initial[pointer]["handle"]
            assert record["gain"] == initial[pointer]["gain"]
            assert record["handle"].status
        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
    finally:
        realtime._normalization_reference_peak = original_peak
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()


def _check_vertex_mesh_refresh():
    """Vertex-only evaluated mesh edits invalidate preview physics."""
    _clear_objects()
    bpy.ops.mesh.primitive_cube_add(size=10.0)
    room = bpy.context.object
    room.data.materials.append(bpy.data.materials.new("Vertex Edit Room"))
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, -2.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = "RAYTRACE"
    settings.duration = 0.05
    settings.max_reflections = 1
    settings.max_reflection_paths = 16
    settings.max_transmission_bounces = 0
    settings.diffuse_reverb = False
    settings.normalize = False
    settings.realtime_loop = True
    settings.realtime_gpu = False
    settings.channel_layout = "STEREO"
    settings.raytrace_rays = 8
    settings.realtime_raytrace_rays = 8
    settings.raytrace_bounces = 1
    settings.realtime_raytrace_bounces = 1

    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    _settle(state)
    before_signature = state._physics_signature()
    before_surfaces = [surface.vertices.copy() for surface in state.surfaces]
    before_bvh = state._direct_bvh
    direct_handles = [handle for _, handle in state.voices]

    room.data.vertices[0].co.x += 1.0
    room.data.update()
    bpy.context.view_layer.update()
    assert state._physics_signature() != before_signature
    _settle(state)

    assert state._physics_signature() != before_signature
    assert any(
        not np.array_equal(before, after.vertices)
        for before, after in zip(before_surfaces, state.surfaces)
    ), "vertex edit did not refresh world surfaces"
    assert state._direct_bvh is not before_bvh, "vertex edit retained a stale BVH"
    assert [handle for _, handle in state.voices] == direct_handles
    assert len(_active_records(state)) == 1
    assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}


def _check_live_sample_rate():
    """A live rate edit rebuilds buffers at the requested rate, not device rate."""
    _clear_objects()
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, -2.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.sample_rate = "44100"
    settings.duration = 0.05
    settings.max_reflections = 0
    settings.diffuse_reverb = False
    settings.normalize = False
    settings.realtime_loop = False
    settings.realtime_gpu = False
    settings.channel_layout = "STEREO"

    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    _settle(state)
    device_rate = state.device_rate
    assert state.rate == 44100
    settings.sample_rate = "96000"
    state.update()
    _settle(state)
    assert state.rate == 96000, state.rate
    assert state.device_rate == device_rate
    active = _active_records(state)
    assert active
    assert all(record["sound"].specs[0] == 96000 for record in active)
    assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}


def _check_normalization_threshold():
    """Preview and offline normalization use the same quiet-source threshold."""
    _clear_objects()
    bpy.ops.blend_acoustics.add_listener()
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, -1.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.normalize = True
    settings.diffuse_reverb = False
    settings.air_absorption = False

    source = np.full(32, 1.0e-9, dtype=np.float64)
    job = {
        "pointer": speaker.as_pointer(),
        "obj": speaker,
        "source_samples": source,
        "settings": settings,
        "surfaces": [],
        "bounds": None,
        "rate": 48000,
        "seed": 17,
        "raytrace_cache": None,
    }
    expected_peak = renderer._normalization_reference_peak(
        source,
        speaker,
        settings,
        surfaces=[],
        bounds=None,
        sample_rate=48000,
        seed=17,
    )
    assert not realtime._resolve_normalization_jobs([job])
    assert job["normalization_peak"] == expected_peak
    expected_gain = 0.95 / expected_peak if expected_peak > 1.0e-12 else 1.0
    assert math.isclose(job["normalization_gain"], expected_gain, rel_tol=1.0e-12)

    zero_job = dict(job, source_samples=np.zeros(32, dtype=np.float64))
    zero_job["normalization_peak"] = None
    assert not realtime._resolve_normalization_jobs([zero_job])
    assert zero_job["normalization_gain"] == 1.0


def _check_stable_seeds_and_source_protection():
    """Disabled speakers keep seeds and cannot be overwritten by a render."""
    _clear_objects()
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    speakers = []
    for x in (-1.0, 1.0, 3.0):
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker = bpy.context.object
        speaker.location = (x, -2.0, 0.0)
        speakers.append(speaker)
    first, second, third = speakers
    ordered = [obj for obj in bpy.context.scene.objects if obj.type == "SPEAKER"]
    expected_seeds = {
        obj.as_pointer(): 17 + index * 101
        for index, obj in enumerate(ordered)
    }
    assert renderer._speaker_seed_map(bpy.context.scene) == expected_seeds
    first.blend_acoustics_emitter.enabled = False
    assert renderer._speaker_seed_map(bpy.context.scene) == expected_seeds

    rate = 48000

    def write_source(path, frequency):
        samples = (
            0.2
            * np.sin(2.0 * np.pi * frequency * np.arange(4800) / rate)
            * 32767
        ).astype("<i2")
        with wave.open(path, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(rate)
            handle.writeframes(samples.tobytes())

    disabled_source = "/tmp/opencode/blend_acoustics_disabled_source.wav"
    enabled_source = "/tmp/opencode/blend_acoustics_enabled_source.wav"
    write_source(disabled_source, 440.0)
    write_source(enabled_source, 660.0)
    # Exercise protection independently for a disabled emitter and an enabled
    # emitter; either one must keep its original source file intact.
    first.data.sound = bpy.data.sounds.load(disabled_source)
    third.data.sound = bpy.data.sounds.load(enabled_source)

    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.sample_rate = "48000"
    settings.duration = 0.02
    settings.max_reflections = 0
    settings.max_transmission_bounces = 0
    settings.diffuse_reverb = False
    settings.air_absorption = False
    settings.normalize = False
    settings.channel_layout = "STEREO"
    for source_path in (disabled_source, enabled_source):
        with open(source_path, "rb") as handle:
            source_digest = hashlib.sha256(handle.read()).hexdigest()
        settings.output_path = source_path
        result = renderer.render_scene(bpy.context.scene)
        assert result["path"] != source_path
        assert result["path"].endswith("_acoustic.wav"), result["path"]
        with open(source_path, "rb") as handle:
            assert hashlib.sha256(handle.read()).hexdigest() == source_digest


def _check_deferred_scene_edits():
    """Slow workers must not make source/physics edits block the timer."""
    _clear_objects()
    bpy.ops.mesh.primitive_cube_add(size=10.0)
    room = bpy.context.object
    material = bpy.data.materials.new("Deferred Edit Room")
    room.data.materials.append(material)
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    speakers = []
    for x in (-1.0, 1.0):
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker = bpy.context.object
        speaker.location = (x, 0.0, 0.0)
        speakers.append(speaker)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.duration = 0.03
    settings.max_reflections = 1
    settings.max_reflection_paths = 16
    settings.max_transmission_bounces = 0
    settings.diffuse_reverb = False
    settings.normalize = False
    settings.realtime_loop = True
    settings.realtime_gpu = False
    settings.channel_layout = "STEREO"
    settings.realtime_update_hz = 60

    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    _settle(state)
    original_worker = realtime._convolution_worker
    started = threading.Event()
    release = threading.Event()

    def slow_worker(jobs):
        started.set()
        if not release.wait(5.0):
            raise RuntimeError("test did not release the worker")
        return original_worker(jobs)

    realtime._convolution_worker = slow_worker
    try:
        # Start a worker, then disable a source while it is still blocked.
        listener.location.x = 0.2
        state.update()
        assert state._convolution_future is not None
        assert started.wait(5.0)
        speakers[0].blend_acoustics_emitter.enabled = False
        before = time.perf_counter()
        state.update()
        source_edit_ms = (time.perf_counter() - before) * 1000.0
        assert source_edit_ms < 100.0, source_edit_ms
        assert state._deferred_rebuild == "source"
        assert state._convolution_future is not None
        assert all(record["handle"].status for record in _active_records(state))

        release.set()
        _settle(state)
        assert len(_active_records(state)) == 1
        direct_after_source = [handle for _, handle in state.voices]

        # A world edit follows the same deferred drain and retains direct handles.
        started.clear()
        release.clear()
        listener.location.x = 0.4
        state.update()
        assert state._convolution_future is not None
        assert started.wait(5.0)
        material.blend_acoustics.absorption_mid = 0.7
        before = time.perf_counter()
        state.update()
        physics_edit_ms = (time.perf_counter() - before) * 1000.0
        assert physics_edit_ms < 100.0, physics_edit_ms
        assert state._deferred_rebuild == "physics"
        assert all(record["handle"].status for record in _active_records(state))
        release.set()
        _settle(state)
        assert len(_active_records(state)) == 1
        assert [handle for _, handle in state.voices] == direct_after_source
        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
    finally:
        release.set()
        realtime._convolution_worker = original_worker
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()


def _check_last_speaker_disable():
    """Disabling the final emitter stops cleanly through the timer path."""
    _clear_objects()
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, -2.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.duration = 0.05
    settings.max_reflections = 0
    settings.diffuse_reverb = False
    settings.normalize = False
    settings.realtime_loop = True
    settings.realtime_gpu = False
    settings.channel_layout = "STEREO"

    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    _settle(state)
    assert state.active and state.voices
    speaker.blend_acoustics_emitter.enabled = False
    assert realtime._timer_callback() is None
    assert realtime._state is None
    assert not state.active
    assert not state.voices
    assert not state._convolution_records
    assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}


def main():
    blend_acoustics.register()
    try:
        _check_async_generation()
        _check_device_fallback()
        _check_partial_speaker_failure()
        _check_normalization_transaction()
        _check_vertex_mesh_refresh()
        _check_live_sample_rate()
        _check_normalization_threshold()
        _check_stable_seeds_and_source_protection()
        _check_deferred_scene_edits()
        _check_last_speaker_disable()
        print("REALTIME ASYNC AND DEVICE FALLBACK TEST PASSED")
    finally:
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

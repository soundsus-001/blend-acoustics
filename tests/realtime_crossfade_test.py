"""Regressions for NumPy fallback and continuous crossfaded preview audio."""

import os
import sys
import time
import math

import bpy
import numpy as np


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics import realtime


def _make_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_cube_add(size=10.0)
    room = bpy.context.object
    material = bpy.data.materials.new("Crossfade Test Material")
    room.data.materials.append(material)
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, -2.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.duration = 0.2
    settings.max_reflections = 0
    settings.diffuse_reverb = False
    settings.normalize = False
    settings.realtime_loop = True
    settings.realtime_gpu = False
    settings.realtime_update_hz = 60
    settings.channel_layout = "STEREO"
    return material


def _start_preview():
    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    assert state is not None and state.active
    return state


def _check_peak_estimate():
    source = np.sin(np.arange(4096, dtype=np.float64) * 0.01)
    bands = [source * 0.5, source * 0.3, source * 0.2]
    impulses = [np.zeros((128, 2), dtype=np.float64) for _ in range(3)]
    impulses[0][4, 0] = 0.25
    impulses[1][8, 1] = 0.5
    peak = realtime._preview_peak_estimate(bands, impulses)
    assert np.isfinite(peak) and peak > 0.0
    impulses[0][4, 0] = 0.5
    assert realtime._preview_peak_estimate(bands, impulses) > peak
    assert realtime._preview_peak_estimate([np.zeros(0)] * 3, impulses) == 0.0


def _check_numpy_fallback():
    settings = bpy.context.scene.blend_acoustics
    original_loop = settings.realtime_loop
    settings.realtime_loop = False
    original_thread_pool = realtime.aud.ThreadPool

    def unavailable_thread_pool(*args, **kwargs):
        raise RuntimeError("Forced NumPy fallback")

    realtime.aud.ThreadPool = unavailable_thread_pool
    try:
        state = _start_preview()
        records = state._convolution_records
        assert records and all(record["pool"] is None for record in records)
        samples = np.asarray(records[0]["sound"].data())
        assert samples.ndim == 2 and samples.shape[1] == state.channels
        assert np.any(samples), "NumPy fallback produced a silent buffer"
        assert np.all(np.isfinite(samples))
        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
    finally:
        realtime.aud.ThreadPool = original_thread_pool
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()
        settings.realtime_loop = original_loop


def _check_crossfade_continuity(material):
    state = _start_preview()
    # Let the initial fade finish and let the native audio clock advance.
    time.sleep(0.12)
    state._update_convolution_fades()
    assert len(state._convolution_records) == 1
    old_record = state._convolution_records[0]
    old_handle = old_record["handle"]
    assert old_handle.status and old_handle.position > 0.0

    original_impulse_response = realtime._speaker_impulse_response

    def slow_impulse_response(*args, **kwargs):
        # Exceed the 80 ms fade so a stale fade timestamp would remove the old
        # voice before the replacement graph is ready.
        time.sleep(0.12)
        return original_impulse_response(*args, **kwargs)

    realtime._speaker_impulse_response = slow_impulse_response
    try:
        material.blend_acoustics.absorption_mid = 0.73
        state.update()
        records = state._convolution_records
        assert len(records) == 2, "The old and new voices did not overlap"
        old_records = [record for record in records if record["handle"] == old_handle]
        assert len(old_records) == 1 and old_records[0]["fading_out"]
        new_record = next(record for record in records if record["handle"] != old_handle)
        assert not new_record["fading_out"]
        # The new graph seeks to the old graph's position immediately before
        # playback, rather than to the position from before graph generation.
        position_error = abs(new_record["handle"].position - old_handle.position)
        assert position_error <= state.rate * 0.05, position_error
        assert new_record["handle"].volume < 1.0
        assert old_record["handle"].volume > 0.0
        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
    finally:
        realtime._speaker_impulse_response = original_impulse_response
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()


def _check_bounded_updates(material):
    settings = bpy.context.scene.blend_acoustics
    original_backend = settings.acoustic_backend
    original_duration = settings.duration
    original_reflections = settings.max_reflections
    original_paths = settings.max_reflection_paths
    original_reverb = settings.diffuse_reverb
    original_normalize = settings.normalize
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.duration = 0.3
    settings.max_reflections = 2
    settings.max_reflection_paths = 128
    settings.diffuse_reverb = True
    settings.normalize = True
    try:
        state = _start_preview()
        initial_sounds = len(state.sounds)
        max_records = 0
        max_target = 0.0
        max_volume_sum = 0.0
        max_sounds = len(state.sounds)
        for step in range(30):
            listener = bpy.context.scene.blend_acoustics.listener_object
            listener.location.x = 0.4 * math.sin(step * 0.6)
            material.blend_acoustics.absorption_mid = 0.05 + 0.75 * (
                (step % 6) / 5.0
            )
            state.update()
            records = state._convolution_records
            max_records = max(max_records, len(records))
            max_sounds = max(max_sounds, len(state.sounds))
            max_target = max(
                max_target,
                max(float(record.get("fade_to", 0.0)) for record in records),
            )
            volume_sum = sum(
                max(0.0, float(record["handle"].volume)) for record in records
            )
            max_volume_sum = max(max_volume_sum, volume_sum)
            time.sleep(0.01)
            state._update_convolution_fades()
        assert max_records <= 6, max_records
        assert max_sounds <= initial_sounds + 2, (
            initial_sounds,
            max_sounds,
        )
        assert max_target > 0.0
        assert max_volume_sum <= max_target * 1.05, (
            max_volume_sum,
            max_target,
        )
        time.sleep(0.12)
        state._update_convolution_fades()
        assert len(state._convolution_records) == 1
        # Crossfaded graphs must release their aud.Sound references; otherwise
        # every drag/absorption edit leaks a graph and memory keeps growing.
        assert len(state.sounds) == initial_sounds, (
            initial_sounds,
            len(state.sounds),
        )
        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
    finally:
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()
        settings.acoustic_backend = original_backend
        settings.duration = original_duration
        settings.max_reflections = original_reflections
        settings.max_reflection_paths = original_paths
        settings.diffuse_reverb = original_reverb
        settings.normalize = original_normalize


def main():
    blend_acoustics.register()
    try:
        material = _make_scene()
        _check_peak_estimate()
        _check_numpy_fallback()
        _check_crossfade_continuity(material)
        _check_bounded_updates(material)
        print("REALTIME NUMPY FALLBACK AND CROSSFADE TEST PASSED")
    finally:
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

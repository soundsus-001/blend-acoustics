"""Live listener/speaker animation regression for responsive, continuous audio."""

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
from blend_acoustics import realtime


def _settle(state, timeout=15.0):
    deadline = time.monotonic() + timeout
    while state._convolution_future is not None or state._pending_convolution is not None:
        if time.monotonic() > deadline:
            raise AssertionError("live preview worker did not settle")
        state.update()
        time.sleep(0.005)
    state.update()
    time.sleep(0.12)
    state._update_convolution_fades()


def _active_records(state):
    return [
        record for record in state._convolution_records if not record["fading_out"]
    ]


def main():
    blend_acoustics.register()
    state = None
    try:
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.ops.mesh.primitive_cube_add(size=10.0)
        room = bpy.context.object
        room.data.materials.append(bpy.data.materials.new("Live Animation Room"))
        bpy.ops.blend_acoustics.add_listener()
        listener = bpy.context.object
        listener.location = (0.0, 0.0, 0.0)
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker = bpy.context.object
        speaker.location = (0.0, -2.0, 0.0)
        settings = bpy.context.scene.blend_acoustics
        settings.use_viewport_listener = False
        settings.acoustic_backend = "RAYTRACE"
        settings.realtime_gpu = False
        settings.duration = 0.2
        settings.max_reflections = 2
        settings.max_reflection_paths = 128
        settings.diffuse_reverb = True
        settings.normalize = False
        settings.realtime_loop = True
        settings.realtime_update_hz = 60
        settings.channel_layout = "STEREO"

        assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
        state = realtime._state
        assert state is not None and state.active
        direct_handle = state.voices[0][1]
        reflection_handles = [handle for _, handle in state.reflection_voices]
        reverb_handles = [handle for _, handle in state.reverb_voices]
        initial_sounds = len(state.sounds)

        installs = []
        waits = []
        original_install = state._install_convolution
        original_invalidate = state._invalidate_convolution_job

        def tracked_install(prepared):
            installs.append(prepared)
            return original_install(prepared)

        def tracked_invalidate(wait=True):
            waits.append(wait)
            return original_invalidate(wait=wait)

        state._install_convolution = tracked_install
        state._invalidate_convolution_job = tracked_invalidate
        _settle(state)
        installs_before = len(installs)
        waits.clear()

        update_times = []
        max_records = 0
        max_sounds = initial_sounds
        for step in range(50):
            phase = step * 0.16
            # Move both transforms and rotate the listener without changing its
            # location on alternate steps.  This exercises the head model and
            # verifies that rotation alone still produces new audio snapshots.
            listener.location = (
                1.4 * math.sin(phase),
                1.0 * math.cos(phase * 0.7),
                0.2 * math.sin(phase * 0.3),
            )
            listener.rotation_euler = (0.0, 0.0, 0.8 * math.sin(phase))
            speaker.location = (
                0.8 * math.cos(phase * 0.8),
                -2.0 + 0.6 * math.sin(phase),
                0.1 * math.cos(phase),
            )
            speaker.rotation_euler = (0.0, 0.0, 0.5 * math.sin(phase))
            started = time.perf_counter()
            state.update()
            update_times.append(time.perf_counter() - started)
            state._update_convolution_fades()
            records = state._convolution_records
            max_records = max(max_records, len(records))
            max_sounds = max(max_sounds, len(state.sounds))
            assert max_records <= 4, max_records
            for record in records:
                volume = float(record["handle"].volume)
                assert math.isfinite(volume) and 0.0 <= volume <= 1.0
                pointer = record["obj"].as_pointer()
                total = sum(
                    max(0.0, float(other["handle"].volume))
                    for other in records
                    if other["obj"].as_pointer() == pointer
                )
                assert total <= 1.05, (pointer, total)
            time.sleep(0.016)

        _settle(state)
        assert len(installs) >= installs_before + 1, (
            installs_before,
            len(installs),
            "continuous motion did not install the final replacement graph",
        )
        assert not any(waits), "ordinary animation waited for a worker"
        assert state.voices[0][1] == direct_handle
        assert [handle for _, handle in state.reflection_voices] == reflection_handles
        assert [handle for _, handle in state.reverb_voices] == reverb_handles
        active = _active_records(state)
        assert len(active) == 1, active
        assert active[0]["handle"].status
        assert active[0]["handle"].volume > 0.0
        # Do not call aud.Sound.data() on a looping playback graph: Blender's
        # aud binding can crash for that reader type.  Buffer contents are
        # covered by the offline/preview consistency tests instead.
        assert active[0]["sound"].specs[1] == state.channels
        assert math.isfinite(float(active[0]["gain"]))

        # Fixed-position rotation must also advance the preview, not merely
        # update the device orientation while leaving a stale convolution graph.
        installs_before = len(installs)
        orientation_before = tuple(state.device.listener_orientation)
        listener.location = (0.0, 0.0, 0.0)
        for angle in (-0.9, 0.0, 0.9, 0.0):
            listener.rotation_euler = (0.0, 0.0, angle)
            state.update()
            state._update_convolution_fades()
            time.sleep(0.02)
        _settle(state)
        assert len(installs) > installs_before
        assert not np.allclose(
            np.asarray(state.device.listener_orientation, dtype=np.float64),
            np.asarray(orientation_before, dtype=np.float64),
        )
        assert not any(waits), "rotation waited for a worker"

        assert max_records <= 4
        assert max_sounds <= initial_sounds + 4, (initial_sounds, max_sounds)
        print(
            "LIVE ANIMATION update mean ms:",
            round(1000 * sum(update_times) / len(update_times), 2),
            "max ms:",
            round(1000 * max(update_times), 2),
            "installs:",
            len(installs),
        )
        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
        print("REALTIME LIVE ANIMATION TEST PASSED")
    finally:
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

"""Regression for live scene edits during an active Cycles preview."""

import os
import sys
import threading
import time

import bpy


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics import cycles, realtime


def _clear_objects():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def _active_records(state):
    return [
        record for record in state._convolution_records if not record["fading_out"]
    ]


def _settle(state, seconds=0.12):
    time.sleep(seconds)
    state._update_convolution_fades()


def main():
    blend_acoustics.register()
    original_render = cycles.render_cycles_speaker
    render_threads = []
    render_calls = []

    def tracked_render(*args, **kwargs):
        render_threads.append(threading.current_thread() is threading.main_thread())
        render_calls.append(len(render_threads))
        return original_render(*args, **kwargs)

    cycles.render_cycles_speaker = tracked_render
    try:
        _clear_objects()
        bpy.ops.mesh.primitive_cube_add(size=10.0)
        room = bpy.context.object
        material = bpy.data.materials.new("Scene Edit Test Material")
        room.data.materials.append(material)
        bpy.ops.blend_acoustics.add_listener()
        listener = bpy.context.object
        listener.location = (0.0, 0.0, 0.0)
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker1 = bpy.context.object
        speaker1.location = (0.0, -2.0, 0.0)
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker2 = bpy.context.object
        speaker2.location = (2.0, -2.0, 0.0)
        settings = bpy.context.scene.blend_acoustics
        settings.use_viewport_listener = False
        settings.acoustic_backend = "CYCLES"
        settings.cycles_device = "CPU"
        settings.realtime_cycles_resolution = 32
        settings.realtime_cycles_samples = 1
        settings.duration = 0.2
        settings.max_reflections = 0
        settings.max_transmission_bounces = 0
        settings.diffuse_reverb = False
        settings.realtime_loop = True
        settings.realtime_gpu = False
        settings.normalize = True

        assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
        state = realtime._state
        assert state is not None and state.active
        assert len(state.voices) == 2
        assert len(_active_records(state)) == 2
        assert all(render_threads), render_threads

        # Drag objects and edit material properties during preview. Every
        # render must stay on the main thread and old graphs must crossfade out.
        for step in range(6):
            listener.location.x = 0.1 * step
            speaker1.location.y = -2.0 + 0.05 * step
            speaker2.location.x = 2.0 - 0.05 * step
            room.rotation_euler.z = 0.01 * step
            material.blend_acoustics.absorption_mid = 0.1 + 0.12 * step
            state.update()
            assert state.active
            assert state._convolution_future is None
        assert all(render_threads), render_threads
        _settle(state)
        active = _active_records(state)
        assert len(active) == 2, len(active)
        assert {record["obj"] for record in active} == {speaker1, speaker2}
        assert all(record["handle"].status for record in active)
        assert len(state._convolution_records) == 2

        # Add a speaker while preview is active and verify a full rebuild.
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker3 = bpy.context.object
        speaker3.location = (0.0, -3.0, 0.0)
        state.update()
        assert state.active
        assert state._convolution_future is None
        assert set(obj for obj, _ in state.voices) == {
            speaker1,
            speaker2,
            speaker3,
        }
        assert len(_active_records(state)) == 3
        assert all(render_threads), render_threads

        # Delete a speaker during preview; stale records must be discarded and
        # the remaining speakers must keep playing.
        bpy.data.objects.remove(speaker1, do_unlink=True)
        state.update()
        assert state.active
        assert state._convolution_future is None
        assert set(obj for obj, _ in state.voices) == {speaker2, speaker3}
        _settle(state)
        active = _active_records(state)
        assert len(active) == 2, active
        assert all(record["handle"].status for record in active)
        assert {record["obj"] for record in active} == {speaker2, speaker3}
        assert all(render_threads), render_threads
        state.update()
        assert state.active

        # Removing the last speakers must stop the preview cleanly through the
        # timer error path instead of touching removed Blender objects.
        bpy.data.objects.remove(speaker2, do_unlink=True)
        bpy.data.objects.remove(speaker3, do_unlink=True)
        assert realtime._timer_callback() is None
        assert realtime._state is None
        assert not state.active
        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
        print("REALTIME SCENE EDIT TEST PASSED")
    finally:
        cycles.render_cycles_speaker = original_render
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

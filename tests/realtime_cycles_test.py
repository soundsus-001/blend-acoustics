"""Regression for main-thread Cycles real-time preview and cleanup."""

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


def main():
    blend_acoustics.register()
    original_render = cycles.render_cycles_speaker
    render_threads = []
    render_calls = []

    def tracked_render(*args, **kwargs):
        render_threads.append(threading.current_thread() is threading.main_thread())
        render_calls.append(time.monotonic())
        return original_render(*args, **kwargs)

    cycles.render_cycles_speaker = tracked_render
    try:
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.ops.mesh.primitive_cube_add(size=10.0)
        room = bpy.context.object
        room.data.materials.append(bpy.data.materials.new("Cycles Preview Test"))
        bpy.ops.blend_acoustics.add_listener()
        listener = bpy.context.object
        listener.location = (0.0, 0.0, 0.0)
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker = bpy.context.object
        speaker.location = (0.0, -2.0, 0.0)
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
        assert state._convolution_future is None
        assert len(render_calls) == 1
        assert all(render_threads), render_threads
        initial_records = list(state._convolution_records)
        assert len(initial_records) == 1
        initial_record = initial_records[0]

        # Listener movement in Cycles mode renders synchronously on Blender's
        # main thread; there must never be a background Cycles job.
        listener.location.x = 0.2
        state.update()
        assert state.active
        assert state._convolution_future is None
        assert len(render_calls) == 2
        assert all(render_threads), render_threads
        active = [
            record
            for record in state._convolution_records
            if not record["fading_out"]
        ]
        fading = [
            record for record in state._convolution_records if record["fading_out"]
        ]
        assert len(active) == 1 and active[0] is not initial_record
        assert fading and initial_record in fading
        time.sleep(0.12)
        state._update_convolution_fades()
        assert state._convolution_records == active
        assert active[0]["handle"].volume > 0.0

        # Repeated movement must crossfade and discard old records instead of
        # accumulating handles and loudness.
        for step in range(4):
            listener.location.x = 0.25 + 0.05 * step
            state.update()
            time.sleep(0.1)
            state._update_convolution_fades()
        assert state.active
        assert len(state._convolution_records) == 1
        assert all(render_threads), render_threads

        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
        assert realtime._state is None
        print("REALTIME CYCLES MAIN-THREAD TEST PASSED")
    finally:
        cycles.render_cycles_speaker = original_render
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

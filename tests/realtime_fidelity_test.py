"""Regression tests for real-time acoustic fidelity and extended settings."""

import os
import sys

import bpy
import numpy as np


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics import realtime
from blend_acoustics.gpu_accel import tail_noise
from blend_acoustics.renderer import _reflection_sequences


def main():
    blend_acoustics.register()
    try:
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.ops.mesh.primitive_cube_add(size=10.0)
        room = bpy.context.object
        room.data.materials.append(bpy.data.materials.new("Fidelity Test Material"))
        bpy.ops.blend_acoustics.add_listener()
        listener = bpy.context.object
        listener.location = (0.0, 0.0, 0.0)
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker = bpy.context.object
        speaker.location = (0.0, -2.0, 0.0)
        settings = bpy.context.scene.blend_acoustics
        settings.use_viewport_listener = False
        settings.duration = 40.0
        settings.max_reflections = 8
        settings.max_transmission_bounces = 8
        settings.visualization_bounces = 8
        settings.max_reflection_paths = 128
        settings.realtime_loop = True
        settings.realtime_gpu = True
        assert settings.duration == 40.0
        assert settings.max_reflections == 8
        assert settings.max_transmission_bounces == 8
        assert settings.visualization_bounces == 8

        noise = tail_noise(1024, 48000, 0.1, 17)
        assert noise is not None, "GPU tail generation should work on this Blender build"
        assert noise.shape == (1024,) and np.all(np.isfinite(noise))
        assert float(np.sqrt(np.mean(noise * noise))) > 0.0
        sequences = _reflection_sequences(12, 8, 128)
        assert any(len(sequence) > 4 for sequence in sequences)

        assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
        state = realtime._state
        assert state is not None and state.active
        assert state.reverb_voices, "Enclosed preview should have a reverb voice"
        state.update()
        assert any(handle.volume > 0.0 for _, handle in state.reverb_voices)
        direct_handle = state.voices[0][1]
        room.location.x = 0.25
        state.update()
        assert state.voices[0][1] == direct_handle
        settings.realtime_loop = False
        state.update()
        assert state._loop_value is False
        settings.realtime_loop = True
        state.update()
        assert state._loop_value is True
        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
        print("REALTIME FIDELITY AND EXTENDED SETTINGS TEST PASSED")
    finally:
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

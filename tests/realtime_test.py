"""Background-mode smoke test for the native real-time preview."""

import os
import sys

import bpy


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics import realtime


def main():
    blend_acoustics.register()
    try:
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)

        bpy.ops.mesh.primitive_cube_add(size=10.0)
        room = bpy.context.object
        material = bpy.data.materials.new("Realtime Test Material")
        room.data.materials.append(material)

        bpy.ops.blend_acoustics.add_listener()
        listener = bpy.context.object
        listener.location = (0.0, 0.0, 0.0)
        bpy.ops.blend_acoustics.add_speaker(mode="SPOT")
        speaker = bpy.context.object
        speaker.location = (0.0, -2.0, 0.0)
        speaker.rotation_euler = (listener.location - speaker.location).to_track_quat("-Z", "Y").to_euler()

        settings = bpy.context.scene.blend_acoustics
        settings.use_viewport_listener = False
        settings.realtime_update_hz = 20
        settings.realtime_loop = True
        assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
        state = realtime._state
        assert state is not None and state.active
        assert len(state.voices) == 1

        handle = state.voices[0][1]
        speaker.location.x = 1.0
        state.update()
        assert abs(state.voices[0][1].location[0] - 1.0) < 1.0e-5

        settled_handle = state.voices[0][1]
        state.update()
        assert state.voices[0][1] == settled_handle

        old_handle = state.voices[0][1]
        material.blend_acoustics.absorption_mid = 0.8
        state.update()
        assert state.voices[0][1] == old_handle, "Physics update restarted the audio"
        room.location.x = 1.0
        state.update()
        assert state.voices[0][1] == old_handle, "Geometry update restarted the audio"

        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
        assert realtime._state is None
        print("REALTIME SMOKE TEST PASSED")
    finally:
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

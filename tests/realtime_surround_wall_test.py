"""Regression tests for real-time surround output and wall reflections."""

import os
import sys

import bpy
from mathutils import Vector


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics import realtime
import blend_acoustics.renderer as renderer


def main():
    blend_acoustics.register()
    try:
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.ops.mesh.primitive_cube_add(size=10.0)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -0.5, 0.0))
        wall = bpy.context.object
        wall.scale = (2.0, 0.05, 2.0)
        wall_material = bpy.data.materials.new("Opaque Internal Wall")
        wall.data.materials.append(wall_material)
        wall_material.blend_acoustics.transmission = 0.0
        bpy.ops.blend_acoustics.add_listener()
        listener = bpy.context.object
        listener.location = (0.0, 0.0, 0.0)
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker = bpy.context.object
        speaker.location = (0.0, -1.0, 0.0)
        settings = bpy.context.scene.blend_acoustics
        settings.use_viewport_listener = False
        settings.diffuse_reverb = False
        settings.max_reflections = 2
        settings.max_reflection_paths = 128
        settings.realtime_loop = True

        for layout, expected in (("SURROUND_5_1", 6), ("SURROUND_7_1", 8)):
            settings.channel_layout = layout
            assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
            state = realtime._state
            assert state is not None and state.channels == expected
            assert len(state.voices) == 1
            assert state.voices[0][1].volume == 0.0
            assert state.reflection_voices
            assert any(handle.volume > 0.0 for _, handle in state.reflection_voices)
            assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}

        # Moving a viewport listener must not restart delayed reflection voices.
        # Clear the explicit listener so this section tests viewport priority.
        settings.use_viewport_listener = True
        settings.listener_object = None
        listener_position = [0.0, -2.0, 0.0]

        def viewport_transform():
            position = tuple(listener_position)
            direction = Vector((0.0, -1.0, 0.0)) - Vector(position)
            return position, direction.to_track_quat("-Z", "Y")

        realtime._viewport_listener_transform = viewport_transform
        renderer._viewport_listener_transform = viewport_transform
        state = realtime.RealtimePreview(bpy.context.scene)
        direct_handle = state.voices[0][1]
        reflection_handles = [handle for _, handle in state.reflection_voices]
        assert direct_handle.volume > 0.0
        assert reflection_handles
        listener_position[:] = [0.0, 0.0, 0.0]
        state.update()
        assert state.voices[0][1] == direct_handle
        assert direct_handle.volume == 0.0
        assert [handle for _, handle in state.reflection_voices] == reflection_handles
        assert any(handle.volume > 0.0 and handle.status for handle in reflection_handles)
        state.stop()
        print("REALTIME SURROUND AND WALL REGRESSION PASSED")
    finally:
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

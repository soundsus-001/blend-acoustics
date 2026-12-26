"""Run with Blender in background mode to smoke-test registration and rendering."""

import os
import sys
import wave

import bpy


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics.renderer import render_scene


def main():
    blend_acoustics.register()
    try:
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)

        # A closed room gives the renderer surfaces for early reflections and reverb.
        bpy.ops.mesh.primitive_cube_add(size=10.0, location=(0.0, 0.0, 0.0))
        room = bpy.context.object
        room.name = "Smoke Test Room"
        material = bpy.data.materials.new("Smoke Test Acoustic Material")
        room.data.materials.append(material)
        material.blend_acoustics.absorption_low = 0.15
        material.blend_acoustics.absorption_mid = 0.35
        material.blend_acoustics.absorption_high = 0.55
        material.blend_acoustics.scattering = 0.20

        bpy.ops.blend_acoustics.add_listener()
        listener = bpy.context.object
        listener.location = (0.0, 0.0, 0.0)

        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker = bpy.context.object
        speaker.location = (0.0, -2.0, 0.0)

        settings = bpy.context.scene.blend_acoustics
        settings.use_viewport_listener = False
        settings.sample_rate = "48000"
        settings.duration = 0.5
        settings.max_reflections = 1
        settings.max_surfaces = 64
        settings.max_reflection_paths = 64
        output_source_path = "/tmp/opencode/blend_acoustics_smoke.m4a"
        settings.output_path = output_source_path
        settings.normalize = True
        with open(output_source_path, "wb") as handle:
            handle.write(b"not a rendered wav")

        result = render_scene(bpy.context.scene)
        assert result["path"].endswith(".wav"), result
        assert settings.output_path.endswith(".wav")
        assert os.path.isfile(result["path"]), result
        with open(output_source_path, "rb") as handle:
            assert handle.read() == b"not a rendered wav"
        with wave.open(result["path"], "rb") as handle:
            assert handle.getnchannels() == 2
            assert handle.getframerate() == 48000
            frames = handle.readframes(handle.getnframes())
            assert any(frames), "Rendered WAV is silent"
        assert bpy.ops.blend_acoustics.play() == {"FINISHED"}
        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
        print("SMOKE TEST PASSED", result)
    finally:
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

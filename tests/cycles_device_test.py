"""Verify CPU/GPU Cycles acoustic renders and restoration of user settings."""

import os
import sys
import wave

import bpy
import numpy as np


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics import cycles
from blend_acoustics.renderer import render_scene


def _preference_state(preferences):
    if preferences is None:
        return None
    try:
        preferences.get_devices()
    except (AttributeError, RuntimeError):
        pass
    return (
        preferences.compute_device_type,
        [(device.name, device.type, bool(device.use)) for device in preferences.devices],
    )


def main():
    blend_acoustics.register()
    original_configure = cycles._configure_cycles_device
    try:
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.ops.mesh.primitive_cube_add(size=10.0)
        room = bpy.context.object
        room.data.materials.append(bpy.data.materials.new("Cycles Device Test Material"))
        bpy.ops.blend_acoustics.add_listener()
        listener = bpy.context.object
        listener.location = (0.0, 0.0, 0.0)
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker = bpy.context.object
        speaker.location = (0.0, -2.0, 0.0)

        settings = bpy.context.scene.blend_acoustics
        settings.use_viewport_listener = False
        settings.acoustic_backend = "CYCLES"
        settings.cycles_resolution = 32
        settings.duration = 0.1
        settings.max_reflections = 0
        settings.max_transmission_bounces = 0
        settings.diffuse_reverb = False
        settings.normalize = False
        settings.sample_rate = "48000"

        scene = bpy.context.scene
        original_engine = scene.render.engine
        original_device = scene.cycles.device
        original_camera = scene.camera
        original_world = scene.world
        original_filepath = scene.render.filepath
        original_materials = list(room.data.materials)
        preferences = cycles._cycles_preferences()
        original_preferences = _preference_state(preferences)
        gpu_available = bool(
            preferences is not None
            and any(device.type != "CPU" for device in preferences.devices)
        )
        selected = []

        def recording_configure(scene_arg, requested):
            result = original_configure(scene_arg, requested)
            selected.append((requested, result[0]))
            return result

        cycles._configure_cycles_device = recording_configure

        # The shipped default must be GPU, and on a machine with a usable
        # device the pass must actually select it rather than silently using CPU.
        assert settings.cycles_device == "GPU", settings.cycles_device
        settings.output_path = "/tmp/opencode/blend_acoustics_cycles_default.wav"
        result = render_scene(scene)
        assert not result["warnings"], result["warnings"]
        expected_default = "GPU" if gpu_available else "CPU"
        assert selected[-1] == ("GPU", expected_default), selected
        with wave.open(result["path"], "rb") as handle:
            assert any(handle.readframes(handle.getnframes()))

        for requested in ("CPU", "GPU"):
            settings.cycles_device = requested
            settings.output_path = f"/tmp/opencode/blend_acoustics_cycles_{requested}.wav"
            result = render_scene(scene)
            assert not result["warnings"], result["warnings"]
            assert selected[-1][0] == requested
            if requested == "GPU" and gpu_available:
                assert selected[-1][1] == "GPU", selected
            with wave.open(result["path"], "rb") as handle:
                assert handle.getnchannels() == 2
                assert handle.getframerate() == 48000
                assert any(handle.readframes(handle.getnframes()))

            assert scene.render.engine == original_engine
            assert scene.cycles.device == original_device
            assert scene.camera == original_camera
            assert scene.world == original_world
            assert scene.render.filepath == original_filepath
            assert list(room.data.materials) == original_materials
            assert not any(
                scene_arg.name.startswith("Blend Acoustics Cycles Internal Scene")
                for scene_arg in bpy.data.scenes
            )
            assert not any(
                obj.name.startswith("Blend Acoustics Cycles ")
                for obj in bpy.data.objects
            )

        cycles._configure_cycles_device = original_configure
        assert _preference_state(cycles._cycles_preferences()) == original_preferences

        # A failed Cycles pass must still remove its temporary scene, objects,
        # data, materials, and restore preferences and the user's scene.
        before = {
            "scenes": len(bpy.data.scenes),
            "objects": len(bpy.data.objects),
            "meshes": len(bpy.data.meshes),
            "materials": len(bpy.data.materials),
            "worlds": len(bpy.data.worlds),
            "cameras": len(bpy.data.cameras),
            "node_groups": len(bpy.data.node_groups),
        }
        original_read = cycles._read_exr_channel

        def fail_read(*args, **kwargs):
            raise RuntimeError("Injected EXR read failure")

        cycles._read_exr_channel = fail_read
        try:
            from blend_acoustics import renderer

            surfaces, bounds = renderer._scene_surfaces(scene, settings.max_surfaces)
            frame = renderer._listener_frame(scene)
            failed = False
            try:
                cycles.render_cycles_speaker(
                    speaker,
                    scene,
                    frame[0],
                    frame[1],
                    frame[2],
                    frame[3],
                    surfaces,
                    bounds,
                    settings,
                    [np.zeros(16, dtype=np.float64) for _ in range(3)],
                    48000,
                    4800,
                    343.0,
                    17,
                    resolution=32,
                    samples=1,
                    convolve_source=False,
                )
            except RuntimeError:
                failed = True
            assert failed, "Injected Cycles failure did not propagate"
        finally:
            cycles._read_exr_channel = original_read
        after = {
            "scenes": len(bpy.data.scenes),
            "objects": len(bpy.data.objects),
            "meshes": len(bpy.data.meshes),
            "materials": len(bpy.data.materials),
            "worlds": len(bpy.data.worlds),
            "cameras": len(bpy.data.cameras),
            "node_groups": len(bpy.data.node_groups),
        }
        assert after == before, (before, after)
        assert scene.render.engine == original_engine
        assert scene.cycles.device == original_device
        assert scene.camera == original_camera
        assert scene.world == original_world
        assert scene.render.filepath == original_filepath
        assert list(room.data.materials) == original_materials
        assert _preference_state(cycles._cycles_preferences()) == original_preferences
        print(
            "CYCLES DEVICE TEST PASSED",
            {"selected": selected, "gpu_available": gpu_available},
        )
    finally:
        cycles._configure_cycles_device = original_configure
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

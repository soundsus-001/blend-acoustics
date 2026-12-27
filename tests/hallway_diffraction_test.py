"""Regression for localized corner diffraction without open-world reverb."""

import os
import sys

import bpy
import numpy as np


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics import cycles, realtime, renderer


def _quad_surfaces(vertices, absorption=0.1):
    """Triangulate one world-space quad and retain its shared vertical edge."""
    a, b, c, d = (np.asarray(vertex, dtype=np.float64) for vertex in vertices)
    surfaces = []
    for points in ((a, b, c), (a, c, d)):
        cross = np.cross(points[1] - points[0], points[2] - points[0])
        area = 0.5 * float(np.linalg.norm(cross))
        surfaces.append(
            renderer.Surface(
                np.asarray(points, dtype=np.float64),
                cross / np.linalg.norm(cross),
                area,
                np.array([absorption] * 3, dtype=np.float64),
                0.1,
                0.0,
            )
        )
    return surfaces


def main():
    blend_acoustics.register()
    try:
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker = bpy.context.object
        speaker.location = (-2.0, 3.0, 0.0)
        bpy.context.view_layer.update()

        # Two finite walls meet at the vertical edge (0, 0, z).  The direct
        # segment crosses the x=0 wall, but both legs through the corner edge
        # remain in free space.  There is deliberately no enclosing room.
        surfaces = _quad_surfaces(
            [(0.0, 0.0, -2.0), (0.0, 4.0, -2.0),
             (0.0, 4.0, 2.0), (0.0, 0.0, 2.0)]
        )
        surfaces += _quad_surfaces(
            [(0.0, 0.0, -2.0), (4.0, 0.0, -2.0),
             (4.0, 0.0, 2.0), (0.0, 0.0, 2.0)]
        )
        bounds = (
            np.array([-2.0, -2.0, -2.0], dtype=np.float64),
            np.array([4.0, 4.0, 2.0], dtype=np.float64),
        )
        listener = np.array([3.0, -2.0, 0.0], dtype=np.float64)
        forward = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        settings = bpy.context.scene.blend_acoustics
        settings.max_reflections = 0
        settings.max_transmission_bounces = 0
        settings.diffuse_reverb = True
        settings.air_absorption = False

        source = np.array(tuple(speaker.matrix_world.translation), dtype=np.float64)
        assert np.all(renderer._direct_band_amplitudes(
            speaker, listener, surfaces, settings
        ) == 0.0)
        assert renderer._enclosure_factor(source, listener, surfaces, bounds) == 0.0
        diffracted = renderer._diffraction_paths(source, listener, surfaces)
        assert diffracted, "the L-corner must have a localized edge arrival"
        assert any(
            np.linalg.norm(path.points[0] - np.array([0.0, 0.0, 0.0])) < 1.0e-5
            for path in diffracted
        ), diffracted

        with_tail = renderer._speaker_impulse_response(
            speaker, listener, forward, right, up, surfaces, bounds,
            settings, 48000, 4800, 343.0, 17, channels=2,
        )
        settings.diffuse_reverb = False
        without_tail = renderer._speaker_impulse_response(
            speaker, listener, forward, right, up, surfaces, bounds,
            settings, 48000, 4800, 343.0, 17, channels=2,
        )
        expected_arrival = min(path.distance for path in diffracted) / 343.0
        for band in range(3):
            active = np.abs(with_tail[band]) > 1.0e-8
            assert np.any(active)
            first_frame = int(np.flatnonzero(np.any(active, axis=1))[0])
            # Check actual frames, not flatnonzero's flattened (frame, channel)
            # indices: a stereo column offset otherwise looks like a doubled delay.
            assert abs(first_frame / 48000.0 - expected_arrival) <= 1.0 / 48000.0
            assert np.allclose(with_tail[band], without_tail[band]), (
                "an open corner must not acquire a diffuse tail"
            )

        # A zero panorama isolates the Cycles fallback.  With no reflected
        # pixels, its direct and edge arrivals must exactly match the shared
        # image-source calculation; this is not a test of lucky path tracing.
        cycles_impulses = cycles._impulse_from_panorama(
            np.zeros((16, 32), dtype=np.float64),
            np.zeros((16, 32, 3), dtype=np.float64),
            listener,
            forward,
            right,
            up,
            speaker,
            settings,
            [np.zeros(1, dtype=np.float64) for _ in range(3)],
            48000,
            4800,
            343.0,
            2,
            surfaces,
            bounds,
            17,
            convolve_source=False,
        )
        for band in range(3):
            assert np.allclose(cycles_impulses[band], with_tail[band]), (
                "Cycles must use the same localized corner fallback"
            )

        # Exercise the real temporary-scene Cycles path as well.  The fallback
        # must still provide a localized arrival when the direct ray is blocked;
        # this is not dependent on a lucky nonzero panorama pixel.
        settings.acoustic_backend = "CYCLES"
        settings.cycles_device = "CPU"
        settings.diffuse_reverb = True
        rendered = cycles.render_cycles_speaker(
            speaker,
            bpy.context.scene,
            listener,
            forward,
            right,
            up,
            surfaces,
            bounds,
            settings,
            [np.zeros(1, dtype=np.float64) for _ in range(3)],
            48000,
            4800,
            343.0,
            17,
            resolution=32,
            samples=1,
            convolve_source=False,
        )
        arrival_window = (
            (np.arange(4800) / 48000.0 >= expected_arrival - 0.005)
            & (np.arange(4800) / 48000.0 <= expected_arrival + 0.01)
        )
        for band in range(3):
            active = np.any(np.abs(rendered[band]) > 1.0e-10, axis=1)
            assert np.any(active & arrival_window), (
                "the real Cycles path must produce corner energy"
            )
            assert np.all(np.isfinite(rendered[band]))

        # A sealed opaque box with transmission 0 must stay silent outside,
        # including real-time Cycles preview: edges between solid faces are not
        # open diffraction corners, and edge reflections cannot tunnel out.
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.ops.mesh.primitive_cube_add(size=4.0)
        box = bpy.context.object
        material = bpy.data.materials.new("Sealed Opaque Box")
        box.data.materials.append(material)
        material.blend_acoustics.absorption_low = 0.1
        material.blend_acoustics.absorption_mid = 0.1
        material.blend_acoustics.absorption_high = 0.1
        material.blend_acoustics.scattering = 0.5
        material.blend_acoustics.transmission = 0.0
        bpy.ops.blend_acoustics.add_listener()
        listener_obj = bpy.context.object
        listener_obj.location = (4.0, 0.0, 0.0)
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker_obj = bpy.context.object
        speaker_obj.location = (0.0, 0.0, 0.0)
        bpy.context.view_layer.update()

        settings.use_viewport_listener = False
        settings.duration = 0.2
        settings.max_reflections = 2
        settings.air_absorption = False
        settings.normalize = False
        settings.realtime_loop = False
        settings.realtime_gpu = False
        settings.sample_rate = "48000"
        settings.channel_layout = "STEREO"
        settings.cycles_device = "CPU"
        settings.cycles_resolution = 32
        settings.realtime_cycles_resolution = 32
        settings.realtime_cycles_samples = 1

        surfaces, bounds = renderer._scene_surfaces(bpy.context.scene, 128)
        frame = renderer._listener_frame(bpy.context.scene)
        source = np.array(tuple(speaker_obj.matrix_world.translation), dtype=np.float64)
        listener = np.array(tuple(listener_obj.matrix_world.translation), dtype=np.float64)
        assert renderer._diffraction_paths(source, listener, surfaces) == []

        for backend in ("IMAGE_SOURCE", "RAYTRACE"):
            settings.acoustic_backend = backend
            impulses = renderer._speaker_impulse_response(
                speaker_obj, listener, frame[1], frame[2], frame[3],
                surfaces, bounds, settings, 48000, 9600, 343.0, 17,
                channels=2,
            )
            assert all(not np.any(impulse) for impulse in impulses), backend

        settings.acoustic_backend = "CYCLES"
        cycles_impulses = cycles._impulse_from_panorama(
            np.zeros((16, 32), dtype=np.float64),
            np.zeros((16, 32, 3), dtype=np.float64),
            listener, frame[1], frame[2], frame[3], speaker_obj, settings,
            [np.zeros(1, dtype=np.float64) for _ in range(3)],
            48000, 9600, 343.0, 2, surfaces, bounds, 17,
            convolve_source=False,
        )
        assert all(not np.any(impulse) for impulse in cycles_impulses)

        assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
        state = realtime._state
        assert state is not None and state.active
        records = [
            record for record in state._convolution_records
            if not record["fading_out"]
        ]
        assert len(records) == 1
        data = np.asarray(records[0]["sound"].data(), dtype=np.float64)
        assert float(np.max(np.abs(data))) <= 1.0e-9
        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
        print("HALLWAY DIFFRACTION TEST PASSED")
    finally:
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

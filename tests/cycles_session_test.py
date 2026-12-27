"""Regression for geometry invalidation in the reusable Cycles session."""

import os
import sys

import bpy
import bmesh
import numpy as np


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics import cycles, renderer


def _panorama(session, scene, speaker, settings):
    surfaces, _ = renderer._scene_surfaces(scene, 100000)
    lp, lf, lr, lu = renderer._listener_frame(scene)
    source = np.array(tuple(speaker.matrix_world.translation), dtype=np.float64)
    return session.render_panorama(
        source, lp, lf, lr, lu, surfaces, settings, resolution=32, samples=2
    )


def main():
    blend_acoustics.register()
    session = None
    try:
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.ops.mesh.primitive_cube_add(size=10.0)
        room = bpy.context.object
        room.data.materials.append(bpy.data.materials.new("Cycles Session Test"))
        bpy.ops.blend_acoustics.add_listener()
        listener = bpy.context.object
        listener.location = (2.0, 0.0, 0.0)
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker = bpy.context.object
        speaker.location = (-2.0, 0.0, 0.0)
        settings = bpy.context.scene.blend_acoustics
        settings.use_viewport_listener = False
        settings.cycles_device = "CPU"
        settings.diffuse_reverb = False
        settings.max_reflections = 2
        settings.max_transmission_bounces = 0
        bpy.context.view_layer.update()

        session = cycles.CyclesPreviewSession()
        closed_distance, closed_combined = _panorama(
            session, bpy.context.scene, speaker, settings
        )
        assert np.any(closed_combined > 1.0e-10)

        # Removing a real acoustic surface must invalidate persistent render
        # data even when the camera and emitter have not moved.
        bm = bmesh.new()
        bm.from_mesh(room.data)
        face = next(
            face
            for face in bm.faces
            if all(abs(vertex.co.x - 5.0) < 1.0e-5 for vertex in face.verts)
        )
        bmesh.ops.delete(bm, geom=[face], context="FACES")
        bm.to_mesh(room.data)
        bm.free()
        room.data.update()
        bpy.context.view_layer.update()
        open_distance, open_combined = _panorama(
            session, bpy.context.scene, speaker, settings
        )
        assert not np.allclose(closed_combined, open_combined)
        assert not np.allclose(closed_distance, open_distance)

        session.close()
        session = cycles.CyclesPreviewSession()
        fresh_distance, fresh_combined = _panorama(
            session, bpy.context.scene, speaker, settings
        )
        assert np.allclose(open_combined, fresh_combined)
        assert np.allclose(open_distance, fresh_distance)
        print("CYCLES SESSION INVALIDATION TEST PASSED")
    finally:
        if session is not None:
            session.close()
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

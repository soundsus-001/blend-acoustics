"""Blend Acoustics: offline physically based acoustics for Blender."""

bl_info = {
    "name": "Blend Acoustics",
    "author": "Blend Acoustics contributors",
    "version": (1, 7, 0),
    "blender": (5, 3, 0),
    "location": "3D View > Sidebar > Acoustics; Properties > Material/Object/Scene",
    "description": "Geometric-acoustics real-time preview and offline rendering (image-source and Cycles ray tracing) with acoustic materials and native speakers",
    "category": "Sound",
}

from . import operators, properties, ui


def register():
    properties.register()
    operators.register()
    ui.register()


def unregister():
    ui.unregister()
    operators.unregister()
    properties.unregister()

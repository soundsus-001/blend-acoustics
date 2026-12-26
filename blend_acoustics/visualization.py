"""Viewport-only visualization of sound rays and reflection intensity."""

import math

import bpy
import numpy as np
from mathutils import Vector

from .properties import effective_beam_angle
from .renderer import (
    _direct_transmission,
    _directivity,
    _listener_frame,
    _ray_triangle_parameter,
    _scene_surfaces,
    _speaker_forward,
    _speaker_gain_and_distance_floor,
)


_COLLECTION_NAME = "Blend Acoustics Sound Visualization"
_VISUALIZATION_PROPERTY = "blend_acoustics_sound_visualization"


def _materials():
    # Green is quiet, yellow is medium, and red is loud relative to this render.
    specifications = (
        ("Low", (0.05, 0.80, 0.16, 1.0)),
        ("Medium", (1.0, 0.72, 0.04, 1.0)),
        ("High", (1.0, 0.08, 0.04, 1.0)),
    )
    materials = []
    for label, color in specifications:
        name = f"Blend Acoustics Intensity {label}"
        material = bpy.data.materials.get(name)
        if material is None:
            material = bpy.data.materials.new(name)
        material.use_nodes = False
        material.diffuse_color = color
        materials.append(material)
    return materials


def _clear_visualization():
    collection = bpy.data.collections.get(_COLLECTION_NAME)
    if collection is None:
        return
    for obj in list(collection.objects):
        if obj.get(_VISUALIZATION_PROPERTY, False):
            bpy.data.objects.remove(obj, do_unlink=True)


def _collection_for_scene(scene):
    collection = bpy.data.collections.get(_COLLECTION_NAME)
    if collection is None:
        collection = bpy.data.collections.new(_COLLECTION_NAME)
    if collection.name not in scene.collection.children:
        scene.collection.children.link(collection)
    collection.hide_render = True
    return collection


def _add_cylinder(vertices, faces, face_materials, start, end, radius, material_index, sides=6):
    direction = end - start
    if direction.length <= 1.0e-6:
        return
    axis = direction.normalized()
    reference = Vector((0.0, 0.0, 1.0)) if abs(axis.z) < 0.9 else Vector((0.0, 1.0, 0.0))
    u = axis.cross(reference).normalized()
    v = axis.cross(u).normalized()
    first = len(vertices)
    for point in (start, end):
        for index in range(sides):
            angle = 2.0 * math.pi * index / sides
            vertices.append(tuple(point + radius * (u * math.cos(angle) + v * math.sin(angle))))
    for index in range(sides):
        next_index = (index + 1) % sides
        faces.append((first + index, first + next_index, first + sides + next_index, first + sides + index))
        face_materials.append(material_index)
    faces.append(tuple(first + index for index in reversed(range(sides))))
    face_materials.append(material_index)
    faces.append(tuple(first + sides + index for index in range(sides)))
    face_materials.append(material_index)


def _add_marker(vertices, faces, face_materials, point, radius, material_index):
    first = len(vertices)
    vertices.extend(
        [
            tuple(point + Vector((radius, 0.0, 0.0))),
            tuple(point + Vector((-radius, 0.0, 0.0))),
            tuple(point + Vector((0.0, radius, 0.0))),
            tuple(point + Vector((0.0, -radius, 0.0))),
            tuple(point + Vector((0.0, 0.0, radius))),
            tuple(point + Vector((0.0, 0.0, -radius))),
        ]
    )
    for face in (
        (0, 2, 4),
        (2, 1, 4),
        (1, 3, 4),
        (3, 0, 4),
        (2, 0, 5),
        (1, 2, 5),
        (3, 1, 5),
        (0, 3, 5),
    ):
        faces.append(tuple(first + index for index in face))
        face_materials.append(material_index)


def _ray_directions(obj, props, count):
    directions = []
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for index in range(count):
        z = 1.0 - 2.0 * (index + 0.5) / count
        radius = math.sqrt(max(0.0, 1.0 - z * z))
        angle = golden_angle * index
        directions.append(Vector((radius * math.cos(angle), radius * math.sin(angle), z)))
    if props.mode == "POINT":
        return directions

    forward = Vector(tuple(_speaker_forward(obj)))
    half_angle = max(0.001, effective_beam_angle(props) * 0.5)
    threshold = math.cos(half_angle)
    selected = [direction for direction in directions if direction.dot(forward) >= threshold]
    if not selected or selected[0].dot(forward) < 1.0 - 1.0e-6:
        selected.insert(0, forward.copy())
    return selected[:count]


def _nearest_hit(start, direction, surfaces, ignored, max_distance):
    end = start + direction * max_distance
    segment = end - start
    start_array = np.asarray(tuple(start), dtype=np.float64)
    segment_array = np.asarray(tuple(segment), dtype=np.float64)
    nearest = None
    for index, surface in enumerate(surfaces):
        if index in ignored:
            continue
        parameter = _ray_triangle_parameter(start_array, segment_array, surface)
        if parameter is not None and parameter > 1.0e-5:
            if nearest is None or parameter < nearest[0]:
                nearest = (parameter, index)
    if nearest is None:
        return None
    parameter, index = nearest
    return start + segment * parameter, index


def _intensity_material_index(intensity, maximum):
    if maximum <= 1.0e-12:
        return 0
    value = max(0.0, min(1.0, intensity / maximum))
    if value < 0.34:
        return 0
    if value < 0.67:
        return 1
    return 2


def update_sound_visualization(scene):
    """Rebuild the viewport overlay for the current scene."""
    _clear_visualization()
    settings = scene.blend_acoustics
    if not getattr(settings, "show_sound_visualization", False):
        return None

    speakers = [
        obj
        for obj in scene.objects
        if hasattr(obj, "blend_acoustics_emitter") and obj.blend_acoustics_emitter.enabled
    ]
    if not speakers:
        return None

    surfaces, bounds = _scene_surfaces(scene, settings.max_surfaces)
    if bounds is None:
        return None
    listener_position, _, _, _ = _listener_frame(scene)
    extent = max(float(np.linalg.norm(bounds[1] - bounds[0])), 1.0)
    max_distance = extent * 4.0
    radius = max(0.004, extent * 0.0012)
    segments = []
    markers = []

    for obj in speakers:
        props = obj.blend_acoustics_emitter
        source_position = Vector(tuple(obj.matrix_world.translation))
        forward = _speaker_forward(obj)
        gain, distance_floor = _speaker_gain_and_distance_floor(props)

        # Include the direct path to the listener when it is audible.
        listener_vector = listener_position - np.array(tuple(source_position), dtype=np.float64)
        listener_distance = float(np.linalg.norm(listener_vector))
        if listener_distance > 1.0e-6:
            direction = listener_vector / listener_distance
            transmission = _direct_transmission(
                np.array(tuple(source_position), dtype=np.float64), listener_position, surfaces
            )
            intensity = gain * _directivity(props, forward, direction) * transmission / max(
                listener_distance, distance_floor
            )
            if intensity > 1.0e-12:
                segments.append((source_position, Vector(tuple(listener_position)), intensity))

        ignored = set()
        for direction in _ray_directions(obj, props, settings.visualization_ray_count):
            origin = source_position.copy()
            current_direction = direction.normalized()
            ignored.clear()
            reflection = 1.0
            traveled = 0.0
            for _ in range(settings.visualization_bounces + 1):
                hit = _nearest_hit(origin, current_direction, surfaces, ignored, max_distance)
                if hit is None:
                    break
                point, surface_index = hit
                segment_length = (point - origin).length
                traveled += segment_length
                intensity = (
                    gain
                    * _directivity(props, forward, current_direction)
                    * reflection
                    / max(traveled, distance_floor)
                )
                if intensity > 1.0e-12:
                    segments.append((origin.copy(), point.copy(), intensity))
                    markers.append((point.copy(), intensity))
                surface = surfaces[surface_index]
                normal = Vector(tuple(surface.normal)).normalized()
                current_direction = current_direction - 2.0 * current_direction.dot(normal) * normal
                if current_direction.length <= 1.0e-6:
                    break
                current_direction.normalize()
                origin = point + current_direction * 1.0e-4
                ignored.add(surface_index)
                energy = max(0.0, min(1.0, 1.0 - float(np.mean(surface.absorption)) - surface.transmission))
                reflection *= math.sqrt(energy) * (1.0 - 0.5 * surface.scattering)

    if not segments and not markers:
        return None
    maximum = max((intensity for _, _, intensity in segments), default=0.0)
    maximum = max(maximum, max((intensity for _, intensity in markers), default=0.0))
    vertices = []
    faces = []
    face_materials = []
    for start, end, intensity in segments:
        material_index = _intensity_material_index(intensity, maximum)
        _add_cylinder(vertices, faces, face_materials, start, end, radius, material_index)
    for point, intensity in markers:
        material_index = _intensity_material_index(intensity, maximum)
        _add_marker(vertices, faces, face_materials, point, radius * 2.2, material_index)

    mesh = bpy.data.meshes.new("Blend Acoustics Sound Rays")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for material in _materials():
        mesh.materials.append(material)
    for polygon, material_index in zip(mesh.polygons, face_materials):
        polygon.material_index = material_index
    obj = bpy.data.objects.new("Blend Acoustics Sound Rays", mesh)
    _collection_for_scene(scene).objects.link(obj)
    obj.hide_render = True
    obj.show_in_front = True
    obj.display_type = "SOLID"
    obj[_VISUALIZATION_PROPERTY] = True
    return obj

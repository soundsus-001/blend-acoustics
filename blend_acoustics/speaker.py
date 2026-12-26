"""Native Blender speaker objects and their viewport acoustic gizmos."""

import math

import bpy

from .properties import effective_beam_angle, effective_blend


_INDICATOR_PROPERTY = "blend_acoustics_indicator"


def _indicator_material():
    material = bpy.data.materials.get("Blend Acoustics Indicator")
    if material is None:
        material = bpy.data.materials.new("Blend Acoustics Indicator")
        material.use_nodes = False
        material.diffuse_color = (0.10, 0.75, 1.0, 1.0)
    return material


def _indicator_for(obj):
    for child in obj.children:
        if child.get(_INDICATOR_PROPERTY, False):
            return child
    return None


def _update_sound_visualization(obj):
    scenes = list(obj.users_scene)
    if not scenes and bpy.context.scene is not None:
        scenes = [bpy.context.scene]
    for scene in scenes:
        if not getattr(scene.blend_acoustics, "show_sound_visualization", False):
            continue
        from .visualization import update_sound_visualization

        update_sound_visualization(scene)


def _ensure_indicator(obj):
    indicator = _indicator_for(obj)
    if indicator is not None:
        return indicator

    collection = obj.users_collection[0] if obj.users_collection else bpy.context.scene.collection
    mesh = bpy.data.meshes.new(f"{obj.name} Acoustic Indicator")
    indicator = bpy.data.objects.new(f"{obj.name} Acoustic Indicator", mesh)
    collection.objects.link(indicator)
    indicator.parent = obj
    indicator.location = (0.0, 0.0, 0.0)
    indicator.rotation_euler = (0.0, 0.0, 0.0)
    indicator.scale = (1.0, 1.0, 1.0)
    indicator.hide_render = True
    indicator.display_type = "WIRE"
    indicator.show_in_front = True
    indicator.show_name = False
    indicator[_INDICATOR_PROPERTY] = True
    mesh.materials.append(_indicator_material())
    return indicator


def _sync_native_speaker(obj, props):
    if obj.type != "SPEAKER":
        return
    data = obj.data
    angle = effective_beam_angle(props)
    blend = effective_blend(props)
    if props.mode == "POINT" or angle >= 2.0 * math.pi - 1.0e-6:
        inner = outer = 360.0
        outer_volume = 1.0
    else:
        outer = max(0.0, min(360.0, math.degrees(angle)))
        inner = outer * (1.0 - blend)
        outer_volume = max(0.0, 1.0 - blend)

    # Native speaker data also makes the object useful outside this add-on.
    # Keep a sound assigned through Blender's native Speaker controls; the
    # renderer uses it when the add-on's optional source field is empty.
    if props.source_sound is not None and data.sound is None:
        data.sound = props.source_sound
    data.cone_angle_inner = inner
    data.cone_angle_outer = outer
    data.cone_volume_outer = outer_volume
    gain = 10.0 ** ((props.power_db - 94.0) / 20.0)
    data.volume = max(0.0, min(1.0, gain))
    data.distance_reference = 1.0
    data.distance_max = 1000.0


def _add_circle(vertices, edges, radius, z, segments=32):
    start = len(vertices)
    for index in range(segments):
        angle = 2.0 * math.pi * index / segments
        vertices.append((radius * math.cos(angle), radius * math.sin(angle), z))
    for index in range(segments):
        edges.append((start + index, start + (index + 1) % segments))


def _indicator_geometry(props):
    scale = max(0.001, props.display_size)
    laser_like = props.mode == "LASER" or (
        props.mode in {"SPOT", "AREA"} and props.beam_angle <= 1.0e-6
    )
    angle = effective_beam_angle(props)
    length_world = max(1.0, scale * 2.0)
    if props.mode == "AREA" and not laser_like:
        length_world = max(
            length_world,
            max(props.area_size, props.area_size_y) * 1.5,
        )
    length = length_world / scale

    # The apex and forward axis are shared by all indicator shapes.
    vertices = [(0.0, 0.0, 0.0)]
    edges = []
    forward_tip = len(vertices)
    vertices.append((0.0, 0.0, -length))
    edges.append((0, forward_tip))

    if angle >= 2.0 * math.pi - 1.0e-6:
        _add_circle(vertices, edges, length * 0.5, -length)
    else:
        half_angle = angle * 0.5
        segments = max(4, min(32, int(math.degrees(angle) / 8.0) + 1))
        # Two perpendicular wedge outlines make the cone readable in 3D.
        for plane in ("XZ", "YZ"):
            arc = []
            for index in range(segments + 1):
                current = -half_angle + angle * index / segments
                if plane == "XZ":
                    point = (
                        math.sin(current) * length,
                        0.0,
                        -math.cos(current) * length,
                    )
                else:
                    point = (
                        0.0,
                        math.sin(current) * length,
                        -math.cos(current) * length,
                    )
                arc.append(len(vertices))
                vertices.append(point)
            edges.append((0, arc[0]))
            edges.append((0, arc[-1]))
            edges.extend((arc[index], arc[index + 1]) for index in range(segments))

    if props.mode == "AREA" and not laser_like:
        # The outline is in the speaker's local XY plane, perpendicular to -Z.
        if props.area_shape == "DISK":
            _add_circle(
                vertices,
                edges,
                props.area_size / (2.0 * scale),
                0.0,
            )
        else:
            width = props.area_size / scale
            height = props.area_size_y / scale
            start = len(vertices)
            vertices.extend(
                [
                    (-width * 0.5, -height * 0.5, 0.0),
                    (width * 0.5, -height * 0.5, 0.0),
                    (width * 0.5, height * 0.5, 0.0),
                    (-width * 0.5, height * 0.5, 0.0),
                ]
            )
            edges.extend(
                (start + index, start + (index + 1) % 4) for index in range(4)
            )
    return vertices, edges


def update_speaker_visual(obj):
    if obj is None or not hasattr(obj, "blend_acoustics_emitter"):
        return None
    props = obj.blend_acoustics_emitter
    indicator = _indicator_for(obj)
    if not props.enabled:
        if indicator is not None:
            indicator.hide_viewport = True
        _update_sound_visualization(obj)
        return indicator

    if obj.type in {"SPEAKER", "EMPTY"}:
        size = max(0.001, props.display_size)
        obj.scale = (size, size, size)
        if obj.type == "EMPTY":
            obj.empty_display_size = 1.0
        obj.show_in_front = True
    _sync_native_speaker(obj, props)

    indicator = _ensure_indicator(obj)
    indicator.hide_viewport = False
    indicator.hide_render = True
    vertices, edges = _indicator_geometry(props)
    mesh = indicator.data
    mesh.clear_geometry()
    mesh.from_pydata(vertices, edges, [])
    mesh.update()
    _update_sound_visualization(obj)
    return indicator


def update_all_speaker_visuals(scene):
    for obj in scene.objects:
        if obj.blend_acoustics_emitter.enabled:
            update_speaker_visual(obj)

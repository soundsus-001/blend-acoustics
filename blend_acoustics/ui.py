"""Blender panels for Blend Acoustics."""

import bpy


def _draw_emitter_properties(layout, obj, emitter):
    layout.label(text="Native Blender Speaker")
    layout.prop(emitter, "mode")
    layout.prop(emitter, "display_size")
    layout.prop(emitter, "power_db")
    if emitter.mode in {"SPOT", "AREA"}:
        layout.prop(emitter, "beam_angle")
        layout.label(text="0 deg = laser; 360 deg = omnidirectional")
        if emitter.beam_angle <= 1.0e-6:
            layout.prop(emitter, "divergence")
        else:
            layout.prop(emitter, "blend")
    if emitter.mode == "LASER":
        layout.prop(emitter, "divergence")
    if emitter.mode == "AREA" and emitter.beam_angle > 1.0e-6:
        layout.prop(emitter, "area_shape")
        layout.prop(emitter, "area_size")
        if emitter.area_shape == "RECTANGLE":
            layout.prop(emitter, "area_size_y")
    if obj.type == "SPEAKER" and obj.data is not None:
        layout.prop(obj.data, "sound", text="Source sound")
    else:
        layout.prop(emitter, "source_sound", text="Source sound")
    layout.operator(
        "blend_acoustics.choose_source_sound",
        text="Choose Source File...",
        icon="FILE",
    )


def _draw_add_objects(layout):
    layout.label(text="Add Speaker")
    row = layout.row(align=True)
    for mode, label in (("POINT", "Point"), ("SPOT", "Spot"), ("AREA", "Area"), ("LASER", "Laser")):
        op = row.operator("blend_acoustics.add_speaker", text=label)
        op.mode = mode
    layout.operator("blend_acoustics.add_listener", text="Add Listener", icon="ADD")


def _draw_listener_controls(layout, settings):
    layout.prop(settings, "listener_object")
    listener = settings.listener_object
    if listener is not None:
        try:
            layout.prop(
                listener.blend_acoustics_listener,
                "enabled",
                text="Listener object enabled",
            )
        except ReferenceError:
            pass
    layout.prop(settings, "use_viewport_listener")


class BLENDACOUSTICS_PT_scene(bpy.types.Panel):
    bl_label = "Blend Acoustics"
    bl_idname = "BLENDACOUSTICS_PT_scene"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "scene"

    def draw(self, context):
        layout = self.layout
        _draw_add_objects(layout)
        layout.separator()
        settings = context.scene.blend_acoustics
        layout.prop(settings, "acoustic_backend")
        layout.prop(settings, "sound_speed")
        if settings.acoustic_backend == "CYCLES":
            layout.prop(settings, "cycles_device")
            layout.prop(settings, "cycles_resolution")
            layout.prop(settings, "realtime_cycles_resolution")
            layout.prop(settings, "realtime_cycles_samples")
        elif settings.acoustic_backend == "RAYTRACE":
            layout.prop(settings, "raytrace_rays")
            layout.prop(settings, "realtime_raytrace_rays")
            layout.prop(settings, "raytrace_bounces")
            layout.prop(settings, "realtime_raytrace_bounces")
            layout.prop(settings, "raytrace_bin_ms")
            layout.label(text="BVH rays with occlusion, transmission, and echogram reverb")
        elif settings.acoustic_backend == "WAVE":
            layout.prop(settings, "wave_max_cells")
            layout.prop(settings, "wave_max_seconds")
            layout.label(text="Experimental: grid-limited bandwidth; FDTD can be slow")
        layout.prop(settings, "sample_rate")
        layout.prop(settings, "channel_layout")
        layout.prop(settings, "duration")
        _draw_listener_controls(layout, settings)
        layout.separator()
        layout.prop(settings, "max_reflections")
        layout.prop(settings, "max_transmission_bounces")
        layout.prop(settings, "max_surfaces")
        layout.prop(settings, "max_reflection_paths")
        layout.prop(settings, "air_absorption")
        if settings.air_absorption:
            layout.prop(settings, "air_absorption_strength")
        layout.prop(settings, "diffuse_reverb")
        layout.prop(settings, "show_sound_visualization")
        if settings.show_sound_visualization:
            layout.prop(settings, "visualization_ray_count")
            layout.prop(settings, "visualization_bounces")
            layout.label(text="Green = low; yellow = medium; red = high")
        layout.prop(settings, "normalize")
        layout.prop(settings, "realtime_update_hz")
        layout.prop(settings, "realtime_loop")
        layout.prop(settings, "realtime_gpu")
        layout.separator()
        layout.prop(settings, "output_path")
        row = layout.row(align=True)
        row.operator("blend_acoustics.render", icon="FILE")
        row.operator("blend_acoustics.play", icon="PLAY")
        row.operator("blend_acoustics.stop", icon="PAUSE")
        layout.operator("blend_acoustics.realtime", text="Real-time Preview", icon="PLAY")


class BLENDACOUSTICS_PT_material(bpy.types.Panel):
    bl_label = "Acoustic Properties"
    bl_idname = "BLENDACOUSTICS_PT_material"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "material"

    def draw(self, context):
        layout = self.layout
        material = context.material
        if material is None:
            layout.label(text="Select a material")
            return
        props = material.blend_acoustics
        layout.prop(props, "absorption_low")
        layout.prop(props, "absorption_mid")
        layout.prop(props, "absorption_high")
        layout.prop(props, "scattering")
        layout.prop(props, "transmission")


class BLENDACOUSTICS_PT_object(bpy.types.Panel):
    bl_label = "Acoustic Properties"
    bl_idname = "BLENDACOUSTICS_PT_object"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "object"

    @classmethod
    def poll(cls, context):
        obj = context.object
        if obj is None:
            return False
        settings = context.scene.blend_acoustics
        current_listener = settings.listener_object
        return bool(
            obj.blend_acoustics_emitter.enabled
            or obj.blend_acoustics_listener.enabled
            or obj == current_listener
        )

    def draw(self, context):
        layout = self.layout
        obj = context.object
        if obj is None:
            layout.label(text="Select an object")
            return

        emitter = obj.blend_acoustics_emitter
        listener = obj.blend_acoustics_listener
        settings = context.scene.blend_acoustics
        is_current_listener = settings.listener_object == obj
        if not emitter.enabled and not listener.enabled and not is_current_listener:
            layout.label(text="No acoustic properties on this object")
            layout.operator("blend_acoustics.add_speaker", text="Add Speaker")
            layout.operator("blend_acoustics.add_listener", text="Add Listener")
            return

        if emitter.enabled:
            _draw_emitter_properties(layout, obj, emitter)
            layout.separator()

        if listener.enabled or is_current_listener:
            layout.label(text="Listener")
            layout.prop(listener, "enabled")
            if is_current_listener:
                layout.label(text="Active scene listener (Scene > Blend Acoustics)")
            else:
                layout.label(text="Assign in Scene > Blend Acoustics to activate")


class BLENDACOUSTICS_PT_view(bpy.types.Panel):
    bl_label = "Acoustics"
    bl_idname = "BLENDACOUSTICS_PT_view"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Acoustics"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.blend_acoustics
        _draw_add_objects(layout)
        obj = context.object
        if obj is not None and obj.blend_acoustics_emitter.enabled:
            layout.separator()
            _draw_emitter_properties(layout, obj, obj.blend_acoustics_emitter)
        layout.separator()
        layout.prop(settings, "acoustic_backend")
        layout.prop(settings, "sound_speed")
        if settings.acoustic_backend == "CYCLES":
            layout.prop(settings, "cycles_device")
            layout.prop(settings, "cycles_resolution")
            layout.prop(settings, "realtime_cycles_resolution")
            layout.prop(settings, "realtime_cycles_samples")
        elif settings.acoustic_backend == "RAYTRACE":
            layout.prop(settings, "raytrace_rays")
            layout.prop(settings, "realtime_raytrace_rays")
            layout.prop(settings, "raytrace_bounces")
            layout.prop(settings, "realtime_raytrace_bounces")
            layout.prop(settings, "raytrace_bin_ms")
            layout.label(text="BVH rays with occlusion, transmission, and echogram reverb")
        elif settings.acoustic_backend == "WAVE":
            layout.prop(settings, "wave_max_cells")
            layout.prop(settings, "wave_max_seconds")
            layout.label(text="Experimental: grid-limited bandwidth; FDTD can be slow")
        layout.prop(settings, "channel_layout")
        layout.prop(settings, "air_absorption")
        if settings.air_absorption:
            layout.prop(settings, "air_absorption_strength")
        layout.separator()
        layout.prop(settings, "output_path")
        row = layout.row(align=True)
        row.operator("blend_acoustics.render", icon="FILE")
        row.operator("blend_acoustics.play", icon="PLAY")
        row.operator("blend_acoustics.stop", icon="PAUSE")
        layout.operator("blend_acoustics.realtime", text="Real-time Preview", icon="PLAY")
        layout.prop(settings, "realtime_gpu")
        layout.separator()
        layout.prop(settings, "show_sound_visualization")
        if settings.show_sound_visualization:
            layout.prop(settings, "visualization_ray_count")
            layout.prop(settings, "visualization_bounces")
            layout.label(text="Green = low; yellow = medium; red = high")


_CLASSES = (
    BLENDACOUSTICS_PT_scene,
    BLENDACOUSTICS_PT_material,
    BLENDACOUSTICS_PT_object,
    BLENDACOUSTICS_PT_view,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)

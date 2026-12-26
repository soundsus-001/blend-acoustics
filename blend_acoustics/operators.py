"""Blender operators for adding acoustic objects and rendering/playing sound."""

import math

import bpy
from bpy.props import EnumProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from .renderer import render_scene
from .realtime import start_realtime, stop_realtime
from .speaker import update_speaker_visual


_playback_device = None
_playback_handle = None
_playback_sound = None


def _activate_object(obj):
    for selected in list(bpy.context.selected_objects):
        selected.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _new_empty(name, display_type, size=0.35):
    collection = bpy.context.collection or bpy.context.scene.collection
    obj = bpy.data.objects.new(name, None)
    collection.objects.link(obj)
    obj.empty_display_type = display_type
    obj.empty_display_size = size
    obj.show_name = True
    _activate_object(obj)
    return obj


def _new_speaker(name):
    collection = bpy.context.collection or bpy.context.scene.collection
    data = bpy.data.speakers.new(name)
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    obj.show_name = True
    obj.show_in_front = True
    _activate_object(obj)
    return obj


class BLENDACOUSTICS_OT_add_speaker(bpy.types.Operator):
    bl_idname = "blend_acoustics.add_speaker"
    bl_label = "Add Acoustic Speaker"
    bl_description = "Add a native Blender speaker with an acoustic beam indicator; its local -Z axis is forward"
    bl_options = {"REGISTER", "UNDO"}

    mode: EnumProperty(
        items=[
            ("POINT", "Point", "Omnidirectional speaker"),
            ("SPOT", "Spot", "Adjustable cone speaker"),
            ("AREA", "Area", "Planar area speaker"),
            ("LASER", "Laser", "Narrow directional speaker"),
        ],
        default="POINT",
    )

    def execute(self, context):
        labels = {"POINT": "Point", "SPOT": "Spot", "AREA": "Area", "LASER": "Laser"}
        obj = _new_speaker(f"Acoustic {labels[self.mode]} Speaker")
        props = obj.blend_acoustics_emitter
        props.enabled = True
        props.mode = self.mode
        if self.mode == "SPOT":
            props.beam_angle = math.radians(45.0)
            props.blend = 0.25
        elif self.mode == "AREA":
            props.beam_angle = math.radians(120.0)
            props.blend = 0.35
        elif self.mode == "LASER":
            props.divergence = math.radians(3.0)
        update_speaker_visual(obj)
        if context.scene.blend_acoustics.show_sound_visualization:
            from .visualization import update_sound_visualization

            update_sound_visualization(context.scene)
        return {"FINISHED"}


class BLENDACOUSTICS_OT_add_listener(bpy.types.Operator):
    bl_idname = "blend_acoustics.add_listener"
    bl_label = "Add Acoustic Listener"
    bl_description = "Add an empty used as the acoustic listener"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = _new_empty("Acoustic Listener", "SPHERE", size=0.25)
        obj.blend_acoustics_listener.enabled = True
        context.scene.blend_acoustics.listener_object = obj
        if context.scene.blend_acoustics.show_sound_visualization:
            from .visualization import update_sound_visualization

            update_sound_visualization(context.scene)
        return {"FINISHED"}


class BLENDACOUSTICS_OT_choose_source_sound(bpy.types.Operator, ImportHelper):
    bl_idname = "blend_acoustics.choose_source_sound"
    bl_label = "Choose Source Sound File"
    bl_description = "Load an audio file from disk and assign it to the selected acoustic speaker"
    bl_options = {"REGISTER", "UNDO"}

    filter_glob: StringProperty(
        default="*.wav;*.mp3;*.flac;*.ogg;*.oga;*.m4a;*.mp4;*.aac;*.opus;*",
        options={"HIDDEN"},
    )

    @classmethod
    def poll(cls, context):
        obj = context.object
        return obj is not None and (
            obj.type == "SPEAKER" or obj.blend_acoustics_emitter.enabled
        )

    def execute(self, context):
        obj = context.object
        if obj is None:
            self.report({"ERROR"}, "Select an acoustic speaker first")
            return {"CANCELLED"}
        try:
            sound = bpy.data.sounds.load(self.filepath, check_existing=True)
        except (OSError, RuntimeError) as exc:
            self.report({"ERROR"}, f"Could not load source sound: {exc}")
            return {"CANCELLED"}

        if obj.type == "SPEAKER" and obj.data is not None:
            # Keep Blender's native Speaker sound as the canonical source.
            obj.data.sound = sound
        else:
            obj.blend_acoustics_emitter.source_sound = sound
        self.report({"INFO"}, f"Source sound loaded: {sound.name}")
        return {"FINISHED"}


class BLENDACOUSTICS_OT_render(bpy.types.Operator):
    bl_idname = "blend_acoustics.render"
    bl_label = "Render Acoustic Audio"
    bl_description = "Render the current scene's acoustics to a WAV file"

    def execute(self, context):
        try:
            result = render_scene(context.scene)
        except Exception as exc:
            self.report({"ERROR"}, f"Acoustic render failed: {exc}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Rendered acoustic audio: {result['path']}")
        return {"FINISHED"}


class BLENDACOUSTICS_OT_play(bpy.types.Operator):
    bl_idname = "blend_acoustics.play"
    bl_label = "Play Acoustic Audio"
    bl_description = "Render and play the current scene's acoustic WAV through Blender's audio device"

    def execute(self, context):
        global _playback_device, _playback_handle, _playback_sound

        stop_realtime()
        try:
            result = render_scene(context.scene)
            path = result["path"]
        except Exception as exc:
            self.report({"ERROR"}, f"Could not render audio: {exc}")
            return {"CANCELLED"}

        try:
            import aud

            if _playback_handle is not None:
                try:
                    _playback_handle.stop()
                except Exception:
                    pass
                _playback_handle = None
            if _playback_device is None:
                _playback_device = aud.Device()
            _playback_sound = aud.Sound.file(path)
            _playback_handle = _playback_device.play(_playback_sound)
        except Exception as exc:
            self.report({"ERROR"}, f"Audio playback failed: {exc}")
            return {"CANCELLED"}
        return {"FINISHED"}


class BLENDACOUSTICS_OT_realtime(bpy.types.Operator):
    bl_idname = "blend_acoustics.realtime"
    bl_label = "Real-time Acoustic Preview"
    bl_description = "Continuously play native spatial audio with live speaker and listener updates"

    def execute(self, context):
        try:
            stop_playback()
            state = start_realtime(context.scene)
        except Exception as exc:
            self.report({"ERROR"}, f"Real-time preview failed: {exc}")
            return {"CANCELLED"}
        if state.warnings:
            self.report({"WARNING"}, state.warnings[0])
        self.report({"INFO"}, "Real-time acoustic preview started")
        return {"FINISHED"}


class BLENDACOUSTICS_OT_stop(bpy.types.Operator):
    bl_idname = "blend_acoustics.stop"
    bl_label = "Stop Acoustic Audio"
    bl_description = "Stop acoustic audio playback"

    def execute(self, context):
        stop_playback()
        return {"FINISHED"}


_CLASSES = (
    BLENDACOUSTICS_OT_add_speaker,
    BLENDACOUSTICS_OT_add_listener,
    BLENDACOUSTICS_OT_choose_source_sound,
    BLENDACOUSTICS_OT_render,
    BLENDACOUSTICS_OT_play,
    BLENDACOUSTICS_OT_realtime,
    BLENDACOUSTICS_OT_stop,
)


def stop_playback():
    global _playback_handle
    if _playback_handle is not None:
        try:
            _playback_handle.stop()
        except Exception:
            pass
        _playback_handle = None
    if _playback_device is not None:
        try:
            _playback_device.stopAll()
        except Exception:
            pass
    stop_realtime()


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    stop_playback()
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)

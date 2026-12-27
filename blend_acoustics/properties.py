"""Blender acoustic material, emitter, listener, and scene properties."""

import math

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from bpy.types import PropertyGroup


def _update_emitter_visual(self, context):
    from .speaker import update_speaker_visual

    try:
        update_speaker_visual(self.id_data)
    except Exception as exc:
        print(f"Blend Acoustics speaker visual update failed: {exc}")


_CHANNEL_LAYOUTS = {
    "STEREO": 2,
    "SURROUND_5_1": 6,
    "SURROUND_7_1": 8,
}


def audio_channel_count(settings):
    return _CHANNEL_LAYOUTS.get(settings.channel_layout, 2)


def effective_blend(props):
    if props.mode == "LASER":
        return 0.15
    if props.mode in {"SPOT", "AREA"} and props.beam_angle <= 1.0e-6:
        return 0.15
    return props.blend


def effective_beam_angle(props):
    if props.mode == "POINT":
        return 2.0 * math.pi
    if props.mode == "LASER":
        return props.divergence
    if props.beam_angle <= 1.0e-6:
        # An area/spot angle of zero is the laser special case.
        return props.divergence
    return props.beam_angle


def _update_scene_visual(self, context):
    from .visualization import update_sound_visualization

    try:
        update_sound_visualization(self.id_data)
    except Exception as exc:
        print(f"Blend Acoustics sound visualization update failed: {exc}")


class BlendAcousticsMaterialProperties(PropertyGroup):
    absorption_low: FloatProperty(
        name="Low absorption",
        description="Fraction of low-frequency acoustic energy absorbed by this material",
        min=0.0,
        max=1.0,
        default=0.10,
    )
    absorption_mid: FloatProperty(
        name="Mid absorption",
        description="Fraction of mid-frequency acoustic energy absorbed by this material",
        min=0.0,
        max=1.0,
        default=0.10,
    )
    absorption_high: FloatProperty(
        name="High absorption",
        description="Fraction of high-frequency acoustic energy absorbed by this material",
        min=0.0,
        max=1.0,
        default=0.10,
    )
    scattering: FloatProperty(
        name="Scattering / diffusion",
        description="How much the surface diffuses reflected sound instead of producing specular reflections",
        min=0.0,
        max=1.0,
        default=0.10,
    )
    transmission: FloatProperty(
        name="Transmission",
        description="Fraction of acoustic energy transmitted through the surface",
        min=0.0,
        max=1.0,
        default=0.0,
    )


class BlendAcousticsEmitterProperties(PropertyGroup):
    enabled: BoolProperty(name="Acoustic emitter", default=False, update=_update_emitter_visual)
    mode: EnumProperty(
        name="Speaker type",
        items=[
            ("POINT", "Point", "Omnidirectional speaker"),
            ("SPOT", "Spot", "Speaker with an adjustable cone"),
            ("AREA", "Area", "Planar speaker with adjustable area and spread"),
            ("LASER", "Laser", "Narrow directional speaker"),
        ],
        default="POINT",
        update=_update_emitter_visual,
    )
    power_db: FloatProperty(
        name="Power (dB SPL at 1 m)",
        description="Source level at one metre; distance attenuation is applied during rendering",
        min=-60.0,
        max=140.0,
        default=80.0,
        update=_update_emitter_visual,
    )
    display_size: FloatProperty(
        name="Speaker size",
        description="Viewport size of the native speaker and its acoustic indicator",
        min=0.01,
        max=100.0,
        default=1.0,
        update=_update_emitter_visual,
    )
    beam_angle: FloatProperty(
        name="Beam angle (0° = laser)",
        description="Full cone angle for spot and area speakers; 0 degrees is a laser and 360 degrees is omnidirectional; local -Z is forward",
        subtype="ANGLE",
        min=0.0,
        max=2.0 * math.pi,
        default=math.radians(45.0),
        update=_update_emitter_visual,
    )
    blend: FloatProperty(
        name="Blend",
        description="Softness of the edge of the speaker cone",
        min=0.0,
        max=1.0,
        default=0.25,
        update=_update_emitter_visual,
    )
    area_shape: EnumProperty(
        name="Area shape",
        items=[("RECTANGLE", "Rectangle", "Rectangular area"), ("DISK", "Disk", "Circular area")],
        default="RECTANGLE",
        update=_update_emitter_visual,
    )
    area_size: FloatProperty(
        name="Area size",
        description="Rectangle width or disk diameter in Blender units",
        min=0.01,
        max=1000.0,
        default=1.0,
        update=_update_emitter_visual,
    )
    area_size_y: FloatProperty(
        name="Area height",
        description="Rectangle height in Blender units",
        min=0.01,
        max=1000.0,
        default=1.0,
        update=_update_emitter_visual,
    )
    divergence: FloatProperty(
        name="Laser divergence",
        description="Full angle of the laser speaker's narrow cone",
        subtype="ANGLE",
        min=math.radians(0.1),
        max=math.radians(45.0),
        default=math.radians(3.0),
        update=_update_emitter_visual,
    )
    source_sound: PointerProperty(
        name="Source sound",
        description="Optional source audio; decoded through Blender aud or FFmpeg; a generated chirp is used as fallback",
        type=bpy.types.Sound,
        update=_update_emitter_visual,
    )


class BlendAcousticsListenerProperties(PropertyGroup):
    enabled: BoolProperty(name="Acoustic listener", default=False)


def _update_listener_object(self, context):
    """Selecting an object as the scene listener activates its listener role."""
    listener = self.listener_object
    if listener is None:
        return
    try:
        listener.blend_acoustics_listener.enabled = True
    except ReferenceError:
        pass


class BlendAcousticsSceneProperties(PropertyGroup):
    acoustic_backend: EnumProperty(
        name="Acoustic renderer",
        description="Cycles uses a plugin-local pass; image source is fast; RAYTRACE uses BVH rays and echograms; WAVE is experimental and resolution-limited",
        items=[
            ("CYCLES", "Cycles (plugin)", "Use Cycles ray tracing through a plugin-owned acoustic pass"),
            ("IMAGE_SOURCE", "Image source", "Use the add-on's fast image-source renderer"),
            ("RAYTRACE", "Ray trace (BVH)", "Use independent BVH ray tracing with occlusion, transmission, and echogram reverb"),
            ("WAVE", "Wave field (experimental)", "Use a resolution-limited 3D FDTD wave-field solver; coarse grids are not full-bandwidth"),
        ],
        default="CYCLES",
    )
    sound_speed: FloatProperty(
        name="Speed of sound (m/s)",
        description="Speed used to convert acoustic travel distance into time delay",
        min=1.0,
        max=2000.0,
        default=343.0,
    )
    cycles_resolution: IntProperty(
        name="Cycles panorama resolution",
        description="Horizontal resolution of the temporary Cycles acoustic panorama",
        min=32,
        max=512,
        default=128,
    )
    cycles_device: EnumProperty(
        name="Cycles device",
        description="Processor for the temporary Cycles acoustic pass; GPU rendering falls back to CPU when no GPU is available",
        items=[
            ("CPU", "CPU", "Render the acoustic pass on the CPU"),
            ("GPU", "GPU", "Render the acoustic pass on an available Cycles GPU device"),
        ],
        default="GPU",
    )
    realtime_cycles_resolution: IntProperty(
        name="Real-time Cycles resolution",
        description="Reduced horizontal panorama resolution used by the real-time Cycles acoustic solver",
        min=32,
        max=256,
        default=32,
    )
    realtime_cycles_samples: IntProperty(
        name="Real-time Cycles samples",
        description="Low sample count for interactive Cycles acoustic path tracing",
        min=1,
        max=16,
        default=1,
    )
    wave_max_cells: IntProperty(
        name="Wave grid cell budget",
        description="Experimental FDTD grid budget; larger grids resolve higher frequencies at greater CPU/memory cost",
        min=1024,
        max=1048576,
        default=65536,
    )
    wave_max_seconds: FloatProperty(
        name="Wave preview duration (s)",
        description="Maximum FDTD impulse-response duration for real-time preview (capped at 12 seconds); offline WAV renders retain the requested output duration",
        min=0.05,
        max=12.0,
        default=12.0,
        subtype="TIME",
    )
    raytrace_rays: IntProperty(
        name="Ray trace rays",
        description="Number of stochastic BVH source rays used for offline echogram reverb",
        min=16,
        max=4096,
        default=256,
    )
    realtime_raytrace_rays: IntProperty(
        name="Real-time ray trace rays",
        description="Reduced BVH source-ray count used by real-time echogram preview",
        min=16,
        max=1024,
        default=64,
    )
    raytrace_bounces: IntProperty(
        name="Ray trace bounces",
        description="Maximum stochastic BVH ray bounces for echogram generation",
        min=0,
        max=32,
        default=4,
    )
    realtime_raytrace_bounces: IntProperty(
        name="Real-time ray trace bounces",
        description="Maximum stochastic BVH ray bounces for real-time echogram preview",
        min=0,
        max=16,
        default=3,
    )
    raytrace_bin_ms: FloatProperty(
        name="Echogram bin width (ms)",
        description="Time resolution of the ray-traced reverberation echogram",
        min=0.5,
        max=100.0,
        default=5.0,
        subtype="TIME",
    )
    sample_rate: EnumProperty(
        name="Sample rate",
        items=[
            ("44100", "44.1 kHz", "CD-quality audio"),
            ("48000", "48 kHz", "Video and professional audio"),
            ("96000", "96 kHz", "High-resolution audio"),
        ],
        default="48000",
    )
    channel_layout: EnumProperty(
        name="Channel layout",
        description="Stereo or multichannel WAV output; real-time playback depends on the audio device",
        items=[
            ("STEREO", "Stereo", "Two channels"),
            ("SURROUND_5_1", "5.1 Surround", "Six channels: L, R, C, LFE, Ls, Rs"),
            ("SURROUND_7_1", "7.1 Surround", "Eight channels: L, R, C, LFE, Ls, Rs, Lrs, Rrs"),
        ],
        default="STEREO",
    )
    duration: FloatProperty(
        name="Output duration",
        description="Total rendered duration in seconds, including the reverb tail",
        min=0.1,
        max=300.0,
        default=4.0,
        subtype="TIME",
    )
    temperature_c: FloatProperty(
        name="Temperature (°C)",
        description="Air temperature used to calculate the speed of sound",
        min=-50.0,
        max=60.0,
        default=20.0,
    )
    max_reflections: IntProperty(
        name="Reflection bounces",
        description="Maximum number of specular reflection bounces in early-reflection paths",
        min=0,
        max=32,
        default=2,
    )
    max_transmission_bounces: IntProperty(
        name="Transmission bounces",
        description="Maximum number of transmission events through acoustic surfaces in the Cycles pass",
        min=0,
        max=32,
        default=4,
    )
    max_surfaces: IntProperty(
        name="Surface limit",
        description="Maximum number of mesh triangles used by the renderer",
        min=16,
        max=4096,
        default=256,
    )
    max_reflection_paths: IntProperty(
        name="Reflection path limit",
        description="Maximum number of candidate image-source paths",
        min=32,
        max=2048,
        default=512,
    )
    air_absorption: BoolProperty(name="Air absorption", default=True)
    air_absorption_strength: FloatProperty(
        name="Air absorption strength",
        description="Multiplier for the frequency-dependent air absorption coefficients",
        min=0.0,
        max=10.0,
        default=1.0,
    )
    diffuse_reverb: BoolProperty(name="Diffuse reverb", default=True)
    show_sound_visualization: BoolProperty(
        name="Show sound visualization",
        description="Show viewport rays, reflection hit points, and relative intensity in green, yellow, and red",
        default=False,
        update=_update_scene_visual,
    )
    visualization_ray_count: IntProperty(
        name="Visualization rays",
        description="Number of sample sound rays shown in the viewport",
        min=4,
        max=64,
        default=16,
        update=_update_scene_visual,
    )
    visualization_bounces: IntProperty(
        name="Visualization reflections",
        description="Number of reflection segments shown for each sample ray",
        min=0,
        max=32,
        default=2,
        update=_update_scene_visual,
    )
    normalize: BoolProperty(name="Normalize output", default=True)
    realtime_update_hz: IntProperty(
        name="Preview update rate (Hz)",
        description="How often the real-time preview checks for scene and transform changes",
        min=1,
        max=60,
        default=20,
    )
    realtime_loop: BoolProperty(name="Loop real-time preview", default=True)
    realtime_gpu: BoolProperty(
        name="GPU acceleration",
        description="Use Blender GPU compute for reverb tail noise and RAYTRACE source-ray intersection when available; falls back to CPU",
        default=True,
    )
    use_viewport_listener: BoolProperty(
        name="Use viewport camera",
        description="Use the active 3D View camera when no explicit acoustic listener is selected",
        default=True,
    )
    listener_object: PointerProperty(
        name="Listener",
        description="Optional explicit listener; assigning an object enables its acoustic listener role",
        type=bpy.types.Object,
        update=_update_listener_object,
    )
    output_path: bpy.props.StringProperty(
        name="Render destination (WAV)",
        description="Destination for the rendered WAV; source audio is assigned on each speaker",
        subtype="FILE_PATH",
        default="//acoustic_render.wav",
    )


_CLASSES = (
    BlendAcousticsMaterialProperties,
    BlendAcousticsEmitterProperties,
    BlendAcousticsListenerProperties,
    BlendAcousticsSceneProperties,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Material.blend_acoustics = PointerProperty(type=BlendAcousticsMaterialProperties)
    bpy.types.Object.blend_acoustics_emitter = PointerProperty(type=BlendAcousticsEmitterProperties)
    bpy.types.Object.blend_acoustics_listener = PointerProperty(type=BlendAcousticsListenerProperties)
    bpy.types.Scene.blend_acoustics = PointerProperty(type=BlendAcousticsSceneProperties)


def unregister():
    del bpy.types.Scene.blend_acoustics
    del bpy.types.Object.blend_acoustics_listener
    del bpy.types.Object.blend_acoustics_emitter
    del bpy.types.Material.blend_acoustics

    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)

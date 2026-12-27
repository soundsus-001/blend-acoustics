"""Plugin-local Cycles acoustics render pass.

Blender's normal render engine is not replaced.  A temporary Cycles scene setup
traces acoustic paths, while plugin-created materials and AOVs record the path
length.  The resulting panorama is converted to an impulse response using the
scene's sound-speed and material settings.
"""

import math
import os
import shutil
import tempfile
import uuid

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .properties import audio_channel_count
from .renderer import (
    _AIR_ABSORPTION_DB_PER_M,
    _add_impulse,
    _air_factor,
    _direct_band_amplitudes,
    _diffraction_paths,
    _enclosure_factor,
    _fft_convolve,
    _material_acoustics,
    _path_band_amplitudes,
    _segment_blocked,
    _speaker_forward,
    _speaker_gain_and_distance_floor,
    _spatial_channel_response,
    _spatial_channel_responses,
    _tail_fields,
    _tail_parameters,
)


def _save_attrs(target, names):
    return {name: getattr(target, name) for name in names if hasattr(target, name)}


def _restore_attrs(target, state):
    for name, value in state.items():
        try:
            setattr(target, name, value)
        except (AttributeError, TypeError, ValueError):
            pass


def _cycles_preferences():
    """Return Cycles' user preferences without changing the render engine."""
    import addon_utils

    try:
        addon_utils.enable("cycles", default_set=False, persistent=True)
    except Exception:
        pass
    addon = bpy.context.preferences.addons.get("cycles")
    return addon.preferences if addon is not None else None


def _save_cycles_preferences(preferences):
    if preferences is None:
        return None
    try:
        # Device RNA objects can be invalidated when get_devices() refreshes
        # the collection. Keep stable identifiers rather than those objects.
        return (
            preferences.compute_device_type,
            [
                (
                    getattr(device, "id", ""),
                    device.name,
                    device.type,
                    bool(device.use),
                )
                for device in preferences.devices
            ],
        )
    except (AttributeError, ReferenceError, RuntimeError):
        return None


def _restore_cycles_preferences(preferences, state):
    if preferences is None or state is None:
        return
    compute_device_type, devices = state
    try:
        preferences.compute_device_type = compute_device_type
        preferences.get_devices()
    except (AttributeError, TypeError, ValueError, RuntimeError):
        pass
    for device_id, name, device_type, use in devices:
        for device in preferences.devices:
            try:
                if device.type != device_type:
                    continue
                same_id = device_id and getattr(device, "id", "") == device_id
                if same_id or device.name == name:
                    device.use = use
                    break
            except (AttributeError, ReferenceError, RuntimeError):
                continue


def _configure_cycles_device(scene, requested_device):
    """Select a Cycles device and return its temporary preferences state.

    Cycles reads GPU devices from its global preferences rather than from the
    scene. The caller restores those preferences after the internal render.
    CPU remains a usable fallback when a Blender build has no GPU backend.
    """
    preferences = _cycles_preferences()
    if preferences is None or requested_device != "GPU":
        scene.cycles.device = "CPU"
        return "CPU", preferences, _save_cycles_preferences(preferences)

    state = _save_cycles_preferences(preferences)
    try:
        original_type = preferences.compute_device_type
        candidates = []
        if original_type not in ("", "NONE"):
            candidates.append(original_type)
        candidates.extend(("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"))
        gpu_available = False
        for device_type in candidates:
            try:
                preferences.compute_device_type = device_type
                preferences.get_devices()
                if any(device.type != "CPU" for device in preferences.devices):
                    gpu_available = True
                    break
            except (AttributeError, TypeError, ValueError, RuntimeError):
                continue
        if gpu_available:
            for device in preferences.devices:
                device.use = device.type != "CPU"
            scene.cycles.device = "GPU"
            return "GPU", preferences, state
    except (AttributeError, TypeError, ValueError, RuntimeError):
        pass

    # A missing GPU backend must not make the acoustic renderer unavailable.
    scene.cycles.device = "CPU"
    return "CPU", preferences, state


def _context_selected_objects():
    """Return selected objects in both main-thread and worker contexts."""
    selected = getattr(bpy.context, "selected_objects", None)
    if selected is not None:
        return list(selected)
    view_layer = getattr(bpy.context, "view_layer", None)
    if view_layer is not None:
        return [obj for obj in view_layer.objects if obj.select_get()]
    return [obj for obj in bpy.data.objects if obj.select_get()]


def _add_distance_aov(nodes, links, name):
    light_path = nodes.new("ShaderNodeLightPath")
    output = nodes.new("ShaderNodeOutputAOV")
    output.name = name
    output.aov_name = name
    links.new(light_path.outputs["Ray Length"], output.inputs["Value"])


def _surface_material_from_values(absorption, scattering, transmission, aov_name):
    absorption = np.asarray(absorption, dtype=np.float64).reshape(3)
    transmission = np.full(3, float(transmission), dtype=np.float64)
    # Cycles BSDF colors are linear energy reflectances/transmittances, not
    # pressure amplitudes.  Squaring the reflectance here made a 0.9 absorbing
    # wall reflect 0.45 of the energy, which made absorption nearly inaudible.
    reflection = np.clip(1.0 - absorption - transmission, 0.0, 1.0)
    reflection_color = tuple(float(value) for value in reflection) + (1.0,)
    transmission_color = tuple(float(value) for value in transmission) + (1.0,)

    material = bpy.data.materials.new("Blend Acoustics Cycles Surface")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")

    glossy = nodes.new("ShaderNodeBsdfGlossy")
    glossy.inputs["Color"].default_value = reflection_color
    glossy.inputs["Roughness"].default_value = 0.18 + 0.42 * float(scattering)
    diffuse = nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = reflection_color
    scatter = nodes.new("ShaderNodeMixShader")
    scatter.inputs[0].default_value = float(scattering)
    links.new(glossy.outputs[0], scatter.inputs[1])
    links.new(diffuse.outputs[0], scatter.inputs[2])

    transparent = nodes.new("ShaderNodeBsdfTransparent")
    transparent.inputs["Color"].default_value = transmission_color
    transmit = nodes.new("ShaderNodeMixShader")
    transmit.inputs[0].default_value = float(np.mean(transmission))
    links.new(scatter.outputs[0], transmit.inputs[1])
    links.new(transparent.outputs[0], transmit.inputs[2])
    links.new(transmit.outputs[0], output.inputs["Surface"])
    _add_distance_aov(nodes, links, aov_name)
    return material


def _surface_material(original, settings, aov_name):
    absorption, scattering, transmission = _material_acoustics(original)
    return _surface_material_from_values(absorption, scattering, transmission, aov_name)


def _emitter_material(aov_name, emission_strength):
    material = bpy.data.materials.new("Blend Acoustics Cycles Emitter")
    material.use_nodes = True
    # Direct light sampling gives a much lower-variance estimate of the small
    # emitter's contribution to every reflection direction than tracing paths
    # until they randomly hit it.
    if hasattr(material.cycles, "emission_sampling"):
        material.cycles.emission_sampling = "FRONT"
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    emission.inputs["Strength"].default_value = float(emission_strength)
    links.new(emission.outputs[0], output.inputs["Surface"])
    _add_distance_aov(nodes, links, aov_name)
    return material


def _read_exr_channel(path, channel, width, height):
    import OpenEXR

    handle = OpenEXR.InputFile(path)
    try:
        data = handle.channel(channel)
        values = np.frombuffer(data, dtype="<f4")
        if values.size != width * height:
            raise RuntimeError(f"Unexpected EXR channel size in {path}")
        return values.reshape((height, width)).copy()
    finally:
        handle.close()


def _camera_matrix(position, forward, right, up):
    # Camera local axes are X=right, Y=up, -Z=forward.
    matrix = Matrix(
        (
            (right[0], up[0], -forward[0]),
            (right[1], up[1], -forward[1]),
            (right[2], up[2], -forward[2]),
        )
    ).to_4x4()
    matrix.translation = Vector(position)
    return matrix

def _surface_acoustics_key(surface):
    return (
        tuple(round(float(value), 6) for value in surface.absorption),
        round(float(surface.scattering), 6),
        round(float(surface.transmission), 6),
    )


def _build_surface_object(
    surfaces,
    aov_name,
    temporary_objects,
    temporary_data,
    temporary_materials,
):
    """Create a render-only mesh from the acoustic triangle snapshot."""
    if not surfaces:
        return None
    groups = {}
    for surface in surfaces:
        groups.setdefault(_surface_acoustics_key(surface), []).append(surface)
    vertices = []
    faces = []
    material_indices = []
    materials = []
    for key, grouped_surfaces in groups.items():
        absorption, scattering, transmission = key
        material = _surface_material_from_values(
            absorption, scattering, transmission, aov_name
        )
        materials.append(material)
        temporary_materials.append(material)
        material_index = len(materials) - 1
        for surface in grouped_surfaces:
            base = len(vertices)
            vertices.extend(
                tuple(float(value) for value in vertex)
                for vertex in surface.vertices
            )
            faces.append((base, base + 1, base + 2))
            material_indices.append(material_index)
    mesh = bpy.data.meshes.new("Blend Acoustics Cycles Surfaces")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for material in materials:
        mesh.materials.append(material)
    for polygon, material_index in zip(mesh.polygons, material_indices):
        polygon.material_index = material_index
    obj = bpy.data.objects.new("Blend Acoustics Cycles Surfaces", mesh)
    temporary_objects.append(obj)
    temporary_data.append((bpy.data.meshes, mesh))
    return obj


def _session_surface_signature(surfaces):
    return tuple(
        (
            _surface_acoustics_key(surface),
            tuple(
                tuple(round(float(coordinate), 6) for coordinate in vertex)
                for vertex in surface.vertices
            ),
        )
        for surface in surfaces
    )


class CyclesPreviewSession:
    """Reusable plugin-owned Cycles scene for interactive preview updates.

    Building a temporary scene for every listener movement dominates preview
    latency. Keeping the plugin-owned scene alive with persistent render data
    lets successive Cycles passes reuse compiled kernels, geometry, and GPU
    buffers; moving the camera or emitter between renders becomes inexpensive.
    The session is always closed explicitly on preview stop/unregister and
    restores Blender's Cycles preferences just like one-shot offline renders.
    """

    def __init__(self):
        self.closed = False
        self.temporary_directory = None
        self.aov_name = None
        self.scene = None
        self.view_layer = None
        self.world = None
        self.group = None
        self.file_output = None
        self.camera = None
        self.camera_data = None
        self.emitter = None
        self.emitter_mesh = None
        self.emitter_material = None
        self.emitter_emission = None
        self.surface_object = None
        self.surface_mesh = None
        self.surface_materials = []
        self.surface_key = None
        self.preferences = None
        self.preferences_state = None
        self.device_requested = None
        self.actual_device = "CPU"
        try:
            self._initialize()
        except Exception:
            self.close()
            raise

    def _initialize(self):
        import addon_utils

        try:
            addon_utils.enable("cycles", default_set=False, persistent=True)
        except Exception:
            pass
        self.temporary_directory = tempfile.mkdtemp(
            prefix="blend_acoustics_cycles_",
            dir="/tmp/opencode" if os.path.isdir("/tmp/opencode") else None,
        )
        self.aov_name = "blend_acoustics_distance_" + uuid.uuid4().hex[:8]
        render_scene = bpy.data.scenes.new("Blend Acoustics Cycles Preview Scene")
        self.scene = render_scene
        render_scene.render.engine = "CYCLES"

        world = bpy.data.worlds.new("Blend Acoustics Cycles Preview World")
        world.use_nodes = True
        background = world.node_tree.nodes.get("Background")
        if background is not None:
            background.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            background.inputs["Strength"].default_value = 0.0
        render_scene.world = world
        self.world = world

        emitter_mesh = bpy.data.meshes.new("Blend Acoustics Cycles Preview Emitter Mesh")
        vertices = [
            (-1.0, -1.0, -1.0), (1.0, -1.0, -1.0),
            (1.0, 1.0, -1.0), (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0), (1.0, -1.0, 1.0),
            (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0),
        ]
        faces = [
            (0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
            (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
        ]
        emitter_mesh.from_pydata(vertices, [], faces)
        emitter_mesh.update()
        emitter_material = _emitter_material(self.aov_name, 1.0)
        emitter_mesh.materials.append(emitter_material)
        emitter = bpy.data.objects.new("Blend Acoustics Cycles Preview Emitter", emitter_mesh)
        render_scene.collection.objects.link(emitter)
        emitter.visible_camera = False
        self.emitter = emitter
        self.emitter_mesh = emitter_mesh
        self.emitter_material = emitter_material
        self.emitter_emission = next(
            (node for node in emitter_material.node_tree.nodes if node.type == "EMISSION"),
            None,
        )

        camera_data = bpy.data.cameras.new("Blend Acoustics Cycles Preview Camera")
        camera_data.type = "PANO"
        camera_data.panorama_type = "EQUIRECTANGULAR"
        camera = bpy.data.objects.new("Blend Acoustics Cycles Preview Camera", camera_data)
        render_scene.collection.objects.link(camera)
        render_scene.camera = camera
        self.camera = camera
        self.camera_data = camera_data

        view_layer = render_scene.view_layers[0]
        self.view_layer = view_layer
        aov = view_layer.aovs.add()
        aov.name = self.aov_name
        aov.type = "VALUE"

        group = bpy.data.node_groups.new(
            "Blend Acoustics Cycles Preview Compositor", "CompositorNodeTree"
        )
        self.group = group
        render_scene.compositing_node_group = group
        render_layers = group.nodes.new("CompositorNodeRLayers")
        render_layers.scene = render_scene
        render_layers.layer = view_layer.name
        file_output = group.nodes.new("CompositorNodeOutputFile")
        file_output.directory = self.temporary_directory
        file_output.file_name = "blend_acoustics_"
        file_output.format.media_type = "IMAGE"
        file_output.format.file_format = "OPEN_EXR"
        file_output.format.color_mode = "RGBA"
        file_output.format.color_depth = "32"
        file_output.file_output_items.new("FLOAT", self.aov_name)
        group.links.new(render_layers.outputs[self.aov_name], file_output.inputs[self.aov_name])
        self.file_output = file_output

        render_scene.render.resolution_x = 32
        render_scene.render.resolution_y = 16
        render_scene.render.resolution_percentage = 100
        render_scene.render.film_transparent = False
        render_scene.render.use_compositing = True
        render_scene.render.use_persistent_data = True
        render_scene.render.image_settings.media_type = "IMAGE"
        render_scene.render.image_settings.file_format = "OPEN_EXR"
        render_scene.render.image_settings.color_mode = "RGBA"
        render_scene.render.image_settings.color_depth = "32"
        try:
            render_scene.view_settings.view_transform = "Standard"
            render_scene.view_settings.look = "None"
        except (TypeError, ValueError):
            pass

    def _clear_surfaces(self):
        if self.surface_object is not None:
            try:
                bpy.data.objects.remove(self.surface_object, do_unlink=True)
            except (ReferenceError, RuntimeError):
                pass
            self.surface_object = None
        if self.surface_mesh is not None:
            try:
                bpy.data.meshes.remove(self.surface_mesh)
            except (ReferenceError, RuntimeError):
                pass
            self.surface_mesh = None
        for material in self.surface_materials:
            try:
                bpy.data.materials.remove(material)
            except (ReferenceError, RuntimeError):
                pass
        self.surface_materials = []
        self.surface_key = None

    def _set_surfaces(self, surfaces):
        signature = _session_surface_signature(surfaces)
        if signature == self.surface_key:
            return
        self._clear_surfaces()
        if surfaces:
            objects = []
            data = []
            materials = []
            obj = _build_surface_object(
                surfaces, self.aov_name, objects, data, materials
            )
            if obj is not None:
                self.scene.collection.objects.link(obj)
                self.surface_object = obj
                self.surface_mesh = obj.data
                self.surface_materials = list(materials)
        self.surface_key = signature

    def _ensure_device(self, requested_device):
        requested_device = requested_device or "CPU"
        if self.device_requested == requested_device:
            return
        if self.device_requested is not None:
            _restore_cycles_preferences(self.preferences, self.preferences_state)
            self.preferences = None
            self.preferences_state = None
        (
            actual_device,
            preferences,
            preferences_state,
        ) = _configure_cycles_device(self.scene, requested_device)
        self.preferences = preferences
        self.preferences_state = preferences_state
        self.device_requested = requested_device
        self.actual_device = actual_device
        self.scene.cycles.device = actual_device
        if requested_device == "GPU" and actual_device == "CPU":
            print("Blend Acoustics: no usable Cycles GPU device; using CPU")

    def render_panorama(
        self,
        source_position,
        listener_position,
        listener_forward,
        listener_right,
        listener_up,
        surfaces,
        settings,
        resolution=None,
        samples=1,
    ):
        if self.closed or self.scene is None:
            raise RuntimeError("Cycles preview session is closed")
        render_scene = self.scene
        self._set_surfaces(surfaces)
        if resolution is None:
            resolution = getattr(settings, "cycles_resolution", 128)
        resolution = max(32, int(resolution))
        height = max(16, resolution // 2)
        if (
            render_scene.render.resolution_x != resolution
            or render_scene.render.resolution_y != height
        ):
            render_scene.render.resolution_x = resolution
            render_scene.render.resolution_y = height

        source_position = Vector(source_position)
        listener_position = Vector(listener_position)
        distance_to_listener = float((listener_position - source_position).length)
        angular_size = max(0.02, 4.0 / resolution)
        radius = max(0.05, min(10.0, distance_to_listener * angular_size))
        self.emitter.location = source_position
        self.emitter.scale = (radius, radius, radius)
        emission_strength = 4.0 / max(24.0 * radius * radius, 1.0e-8)
        if self.emitter_emission is not None:
            self.emitter_emission.inputs["Strength"].default_value = emission_strength
        self.camera.matrix_world = _camera_matrix(
            listener_position, listener_forward, listener_right, listener_up
        )
        self.camera_data.clip_end = max(1000.0, distance_to_listener * 10.0 + 100.0)

        self._ensure_device(getattr(settings, "cycles_device", "CPU"))
        render_scene.cycles.samples = max(1, int(samples))
        render_scene.cycles.use_denoising = False
        render_scene.cycles.use_adaptive_sampling = False
        reflection_bounces = max(1, int(settings.max_reflections) + 1)
        transmission_bounces = max(
            0, int(getattr(settings, "max_transmission_bounces", 4))
        )
        render_scene.cycles.max_bounces = reflection_bounces + transmission_bounces
        for name in ("diffuse_bounces", "glossy_bounces"):
            if hasattr(render_scene.cycles, name):
                setattr(render_scene.cycles, name, reflection_bounces)
        for name in ("transmission_bounces", "transparent_max_bounces"):
            if hasattr(render_scene.cycles, name):
                setattr(render_scene.cycles, name, transmission_bounces)

        for name in os.listdir(self.temporary_directory):
            if name.endswith(".exr"):
                try:
                    os.remove(os.path.join(self.temporary_directory, name))
                except OSError:
                    pass
        combined_path = os.path.join(self.temporary_directory, "combined.exr")
        render_scene.render.filepath = combined_path
        render_scene.view_layers[0].update()
        bpy.ops.render.render(scene=render_scene.name, write_still=True)

        names = os.listdir(self.temporary_directory)
        candidates = [
            os.path.join(self.temporary_directory, name)
            for name in names
            if name.endswith(".exr") and self.aov_name in name
        ]
        if not candidates:
            raise RuntimeError("Cycles did not produce the acoustic distance AOV")
        if not os.path.isfile(combined_path):
            combined_candidates = [
                os.path.join(self.temporary_directory, name)
                for name in names
                if name.endswith(".exr") and "combined" in name
            ]
            if not combined_candidates:
                raise RuntimeError("Cycles did not produce the acoustic panorama")
            combined_path = combined_candidates[0]
        distance = _read_exr_channel(candidates[0], "R", resolution, height)
        combined = np.stack(
            [
                _read_exr_channel(combined_path, channel, resolution, height)
                for channel in ("R", "G", "B")
            ],
            axis=2,
        )
        return distance, combined

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self._clear_surfaces()
        except Exception:
            pass
        scene = self.scene
        self.scene = None
        self.view_layer = None
        if scene is not None:
            try:
                bpy.data.scenes.remove(scene)
            except (ReferenceError, RuntimeError):
                pass
        for obj in (self.camera, self.emitter):
            if obj is not None:
                try:
                    bpy.data.objects.remove(obj, do_unlink=True)
                except (ReferenceError, RuntimeError):
                    pass
        self.camera = None
        self.emitter = None
        for collection, data in (
            (bpy.data.cameras, self.camera_data),
            (bpy.data.meshes, self.emitter_mesh),
            (bpy.data.worlds, self.world),
            (bpy.data.node_groups, self.group),
        ):
            if data is not None:
                try:
                    collection.remove(data)
                except (ReferenceError, RuntimeError):
                    pass
        self.camera_data = None
        self.emitter_mesh = None
        self.world = None
        self.group = None
        self.file_output = None
        if self.emitter_material is not None:
            try:
                bpy.data.materials.remove(self.emitter_material)
            except (ReferenceError, RuntimeError):
                pass
        self.emitter_material = None
        self.emitter_emission = None
        if self.preferences is not None:
            _restore_cycles_preferences(self.preferences, self.preferences_state)
        self.preferences = None
        self.preferences_state = None
        self.device_requested = None
        if self.temporary_directory:
            shutil.rmtree(self.temporary_directory, ignore_errors=True)
        self.temporary_directory = None


def _pixel_directivity(props, forward, directions):
    """Vectorized speaker directivity for reflected panorama pixels."""
    directions = np.asarray(directions, dtype=np.float64)
    count = len(directions)
    if props.mode == "POINT":
        return np.ones(count, dtype=np.float64)
    from .properties import effective_beam_angle, effective_blend

    lengths = np.linalg.norm(directions, axis=1)
    result = np.zeros(count, dtype=np.float64)
    valid = lengths > 1.0e-6
    if not np.any(valid):
        return result
    unit = directions[valid] / lengths[valid, None]
    cosine = np.clip(unit @ np.asarray(forward, dtype=np.float64), -1.0, 1.0)
    angle = np.arccos(cosine)
    full_angle = effective_beam_angle(props)
    if full_angle >= 2.0 * math.pi - 1.0e-6:
        result[valid] = 1.0
        return result
    outer = max(full_angle * 0.5, 1.0e-5)
    blend = max(0.0, min(1.0, effective_blend(props)))
    inner = outer * (1.0 - blend)
    values = np.ones(len(angle), dtype=np.float64)
    values[angle >= outer] = 0.0
    transition = (angle > inner) & (angle < outer) & (outer - inner > 1.0e-8)
    if np.any(transition):
        x = (outer - angle[transition]) / (outer - inner)
        values[transition] = x * x * (3.0 - 2.0 * x)
    result[valid] = values
    return result


def _impulse_from_panorama(
    distance,
    combined,
    listener_position,
    listener_forward,
    listener_right,
    listener_up,
    obj,
    settings,
    source_bands,
    sample_rate,
    output_length,
    speed_of_sound,
    channels,
    surfaces,
    bounds,
    seed,
    convolve_source=True,
    noise_factory=None,
    tail_cache=None,
    noise_id=None,
):
    """Turn a reflected-radiance panorama into band impulse responses.

    The direct path is evaluated analytically with the same speaker model used
    by the image-source renderer.  The Cycles panorama contains only light that
    reached the listener after bouncing off the scene surfaces (the emitter is
    hidden from camera rays), so its pixel energy directly reflects surface
    absorption, scattering, and transmission without being swamped by the
    emitter's own direct image.
    """
    height, width = distance.shape
    output = np.zeros((output_length, channels), dtype=np.float64)
    impulses = None if convolve_source else [
        np.zeros((output_length, channels), dtype=np.float64) for _ in range(3)
    ]

    from .renderer import _directivity

    props = obj.blend_acoustics_emitter
    source_position = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    forward = _speaker_forward(obj)
    to_listener = listener_position - source_position
    direct_distance = float(np.linalg.norm(to_listener))
    direct_direction = (
        to_listener / direct_distance if direct_distance > 1.0e-8 else forward
    )
    direct_directivity = _directivity(props, forward, direct_direction)
    direct_gain, distance_floor = _speaker_gain_and_distance_floor(props)
    direct_amplitudes = _direct_band_amplitudes(
        obj, listener_position, surfaces, settings
    )

    image_peak = float(np.max(combined)) if combined.size else 0.0
    hit_threshold = max(1.0e-8, image_peak * 1.0e-6)
    mask = (np.max(combined, axis=2) > hit_threshold) & (distance > 1.0e-5)
    ys, xs = np.nonzero(mask)

    # Keep the DSP work bounded for high-resolution panorama renders.
    if len(xs) > 16384:
        indices = np.linspace(0, len(xs) - 1, 16384).astype(int)
        xs, ys = xs[indices], ys[indices]

    if len(xs):
        u = (xs.astype(np.float64) + 0.5) / width
        v = (ys.astype(np.float64) + 0.5) / height
        longitude = (u - 0.5) * 2.0 * np.pi
        latitude = (0.5 - v) * np.pi
        cos_latitude = np.cos(latitude)
        local_x = np.sin(longitude) * cos_latitude
        local_y = np.sin(latitude)
        local_forward = np.cos(longitude) * cos_latitude
        directions = (
            local_x[:, None] * np.asarray(listener_right)[None, :]
            + local_y[:, None] * np.asarray(listener_up)[None, :]
            + local_forward[:, None] * np.asarray(listener_forward)[None, :]
        )
        directions /= np.maximum(
            np.linalg.norm(directions, axis=1, keepdims=True), 1.0e-8
        )
        wall_distance = distance[ys, xs]
        hit_points = listener_position[None, :] + directions * wall_distance[:, None]
        to_hit = hit_points - source_position[None, :]
        source_to_hit = np.linalg.norm(to_hit, axis=1)
        path_distance = wall_distance + source_to_hit
        path_directivity = _pixel_directivity(props, forward, to_hit)
        # Each panorama pixel is radiance per unit solid angle.  Multiplying by
        # the pixel solid angle converts it to irradiance; its square root is
        # the pressure amplitude of that reflected path.  The emitter material
        # is normalized to unit acoustic power gain (see emission_strength in
        # render_cycles_speaker), so direct_gain restores the speaker level.
        pixel_solid_angle = (
            4.0 * math.pi / max(1, width * height)
        ) * np.maximum(cos_latitude, 0.0)
        amplitudes = np.sqrt(
            np.maximum(combined[ys, xs, :], 0.0) * pixel_solid_angle[:, None]
        )
        amplitudes *= (direct_gain * path_directivity)[:, None]
        amplitudes = np.maximum(amplitudes, 0.0)
        if settings.air_absorption:
            air_strength = float(getattr(settings, "air_absorption_strength", 1.0))
            air_decibels = (
                path_distance[:, None]
                * _AIR_ABSORPTION_DB_PER_M[None, :]
                * air_strength
            )
            amplitudes *= np.power(10.0, -air_decibels / 20.0)
        path_delays = path_distance / max(speed_of_sound, 1.0e-6)
    else:
        directions = np.zeros((0, 3), dtype=np.float64)
        amplitudes = np.zeros((0, 3), dtype=np.float64)
        path_delays = np.zeros(0, dtype=np.float64)

    tail_specs = [None, None, None]
    enclosure_factor = _enclosure_factor(source_position, listener_position, surfaces, bounds)
    if settings.diffuse_reverb and enclosure_factor > 0.0:
        for band in range(3):
            tail_specs[band] = _tail_parameters(
                surfaces, bounds, band, enclosure_factor=enclosure_factor
            )
    tail_fields = _tail_fields(
        tail_specs,
        output_length,
        sample_rate,
        channels,
        seed,
        direct_gain,
        speed_of_sound,
        settings,
        tail_cache=tail_cache,
        noise_factory=noise_factory,
        noise_id=noise_id,
    )
    diffraction_paths = []
    if _segment_blocked(source_position, listener_position, surfaces):
        for path in _diffraction_paths(source_position, listener_position, surfaces):
            diffraction_paths.append(
                (
                    path,
                    _path_band_amplitudes(
                        obj, path, (), listener_position, surfaces, settings
                    ),
                )
            )
    for band in range(3):
        impulse = np.zeros((output_length, channels), dtype=np.float64)
        direct_gains, direct_delays = _spatial_channel_response(
            source_position - listener_position,
            listener_forward,
            listener_right,
            listener_up,
            channels,
            band,
            speed_of_sound=speed_of_sound,
        )
        _add_impulse(
            impulse,
            direct_distance / max(speed_of_sound, 1.0e-6),
            direct_amplitudes[band],
            0.0,
            sample_rate,
            channel_gains=direct_gains,
            channel_delays=direct_delays,
        )

        # Cycles traces transport paths, but a shadowed direct ray can still
        # have a localized wave arrival around a real mesh edge.  Use the same
        # bounded fallback as the image-source renderer rather than allowing a
        # missing far wall to silence the listener or inventing a room tail.
        for path, path_amplitudes in diffraction_paths:
            arrival_direction = path.points[-1] - listener_position
            path_gains, diffraction_delays = _spatial_channel_response(
                arrival_direction,
                listener_forward,
                listener_right,
                listener_up,
                channels,
                band,
                speed_of_sound=speed_of_sound,
            )
            _add_impulse(
                impulse,
                path.distance / max(speed_of_sound, 1.0e-6),
                path_amplitudes[band],
                0.0,
                sample_rate,
                channel_gains=path_gains,
                channel_delays=diffraction_delays,
            )

        if len(xs):
            gains, ear_delays = _spatial_channel_responses(
                directions,
                listener_forward,
                listener_right,
                listener_up,
                channels,
                band,
                speed_of_sound=speed_of_sound,
            )
            if ear_delays is None:
                ear_delays = np.zeros((len(xs), channels), dtype=np.float64)

            # Each panorama pixel is an independent reflected arrival.  Summing
            # their powers instead of their raw amplitudes prevents many pixels
            # quantized into the same sample bin from adding coherently into an
            # unphysically huge spike and keeps the level resolution independent.
            reflected_power = np.zeros((output_length, channels), dtype=np.float64)
            for channel in range(channels):
                positions = (path_delays + ear_delays[:, channel]) * sample_rate
                base = np.floor(positions).astype(np.int64)
                fraction = positions - base
                for offset, weight in ((0, 1.0 - fraction), (1, fraction)):
                    indices = base + offset
                    valid = (
                        (indices >= 0)
                        & (indices < output_length)
                        & (weight > 0.0)
                    )
                    if not np.any(valid):
                        continue
                    values = (
                        amplitudes[valid, band] * gains[valid, channel]
                    ) ** 2 * weight[valid]
                    np.add.at(reflected_power[:, channel], indices[valid], values)
            impulse += np.sqrt(np.maximum(reflected_power, 0.0))

        if tail_fields is not None:
            fields = tail_fields[band]
            for channel in range(channels):
                field = fields[channel]
                if field is not None:
                    impulse[:, channel] += field

        if convolve_source:
            for channel in range(channels):
                output[:, channel] += _fft_convolve(
                    source_bands[band], impulse[:, channel], output_length
                )
        else:
            impulses[band] = impulse
    return output if convolve_source else impulses


def render_cycles_speaker(
    obj,
    scene,
    listener_position,
    listener_forward,
    listener_right,
    listener_up,
    surfaces,
    bounds,
    settings,
    source_bands,
    sample_rate,
    output_length,
    speed_of_sound,
    seed,
    resolution=None,
    samples=1,
    convolve_source=True,
    noise_factory=None,
    tail_cache=None,
    noise_id=None,
    session=None,
):
    """Render one speaker through a temporary plugin-owned Cycles pass.

    The temporary scene is built exclusively from the world-space acoustic
    surface snapshot.  It never links or edits the user's objects, meshes, or
    materials, so live viewport edits cannot collide with the acoustic pass and
    the user's scene is left untouched.  Call this on Blender's main thread:
    Cycles rendering is not thread-safe with scene edits.  The ``scene``
    argument is accepted for API compatibility and is intentionally unused.

    When *session* is supplied (real-time preview), its persistent plugin-owned
    Cycles scene is reused instead of building and destroying a temporary scene
    on every update. The render itself still runs on the main thread.
    """
    if session is not None:
        distance, combined = session.render_panorama(
            obj.matrix_world.translation.copy(),
            listener_position,
            listener_forward,
            listener_right,
            listener_up,
            surfaces,
            settings,
            resolution=resolution,
            samples=samples,
        )
        channels = audio_channel_count(settings)
        return _impulse_from_panorama(
            distance,
            combined,
            listener_position,
            listener_forward,
            listener_right,
            listener_up,
            obj,
            settings,
            source_bands,
            sample_rate,
            output_length,
            speed_of_sound,
            channels,
            surfaces,
            bounds,
            seed,
            convolve_source=convolve_source,
            noise_factory=noise_factory,
            tail_cache=tail_cache,
            noise_id=noise_id,
        )
    temporary_directory = tempfile.mkdtemp(
        prefix="blend_acoustics_cycles_",
        dir="/tmp/opencode" if os.path.isdir("/tmp/opencode") else None,
    )
    aov_name = "blend_acoustics_distance_" + uuid.uuid4().hex[:8]
    if resolution is None:
        resolution = getattr(settings, "cycles_resolution", 128)
    resolution = max(32, int(resolution))
    temporary_scene = None
    temporary_objects = []
    temporary_data = []
    temporary_materials = []
    cycles_preferences = None
    cycles_preferences_state = None

    try:
        import addon_utils

        try:
            addon_utils.enable("cycles", default_set=False, persistent=True)
        except Exception:
            pass
        temporary_scene = bpy.data.scenes.new(
            "Blend Acoustics Cycles Internal Scene"
        )
        temporary_scene.render.engine = "CYCLES"
        render_scene = temporary_scene

        surface_object = _build_surface_object(
            surfaces,
            aov_name,
            temporary_objects,
            temporary_data,
            temporary_materials,
        )
        if surface_object is not None:
            render_scene.collection.objects.link(surface_object)

        world = bpy.data.worlds.new("Blend Acoustics Cycles World")
        world.use_nodes = True
        background = world.node_tree.nodes.get("Background")
        if background is not None:
            background.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
            background.inputs["Strength"].default_value = 0.0
        render_scene.world = world
        temporary_data.append((bpy.data.worlds, world))

        # Native Speaker objects are not renderable geometry. Use a tiny
        # emissive cube only in the internal render scene.  It is hidden from
        # primary camera rays so the panorama contains reflected paths only;
        # the direct path is added analytically from the shared speaker model.
        source_position = obj.matrix_world.translation.copy()
        distance_to_listener = float(
            (Vector(listener_position) - source_position).length
        )
        angular_size = max(0.02, 4.0 / resolution)
        radius = max(0.05, min(10.0, distance_to_listener * angular_size))
        emitter_mesh = bpy.data.meshes.new("Blend Acoustics Cycles Emitter Mesh")
        r = radius
        vertices = [
            (-r, -r, -r), (r, -r, -r), (r, r, -r), (-r, r, -r),
            (-r, -r, r), (r, -r, r), (r, r, r), (-r, r, r),
        ]
        faces = [
            (0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
            (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
        ]
        emitter_mesh.from_pydata(vertices, [], faces)
        emitter_mesh.update()
        emitter = bpy.data.objects.new("Blend Acoustics Cycles Emitter", emitter_mesh)
        render_scene.collection.objects.link(emitter)
        emitter.location = source_position
        emitter.visible_camera = False
        temporary_objects.append(emitter)
        temporary_data.append((bpy.data.meshes, emitter_mesh))
        # The emissive cube is an isotropic reference source with unit acoustic
        # power gain.  For a convex body the direction-averaged projected area
        # is surface_area / 4, so radiance = 4 * gain^2 / surface_area.  Keeping
        # gain in the impulse conversion avoids extreme Cycles radiance values
        # for very loud or quiet speakers.
        emitter_surface_area = 24.0 * radius * radius
        emission_strength = 4.0 / max(emitter_surface_area, 1.0e-8)
        emitter_material = _emitter_material(aov_name, emission_strength)
        temporary_materials.append(emitter_material)
        emitter.data.materials.append(emitter_material)

        camera_data = bpy.data.cameras.new("Blend Acoustics Cycles Camera")
        camera_data.type = "PANO"
        camera_data.panorama_type = "EQUIRECTANGULAR"
        camera_data.clip_end = max(1000.0, distance_to_listener * 10.0 + 100.0)
        camera = bpy.data.objects.new("Blend Acoustics Cycles Camera", camera_data)
        render_scene.collection.objects.link(camera)
        temporary_objects.append(camera)
        temporary_data.append((bpy.data.cameras, camera_data))
        camera.matrix_world = _camera_matrix(
            listener_position, listener_forward, listener_right, listener_up
        )
        render_scene.camera = camera

        view_layer = render_scene.view_layers[0]
        aov = view_layer.aovs.add()
        aov.name = aov_name
        aov.type = "VALUE"

        group = bpy.data.node_groups.new(
            "Blend Acoustics Cycles Compositor", "CompositorNodeTree"
        )
        temporary_data.append((bpy.data.node_groups, group))
        render_scene.compositing_node_group = group
        render_layers = group.nodes.new("CompositorNodeRLayers")
        render_layers.scene = render_scene
        render_layers.layer = view_layer.name
        file_output = group.nodes.new("CompositorNodeOutputFile")
        file_output.directory = temporary_directory
        file_output.file_name = "blend_acoustics_"
        file_output.format.media_type = "IMAGE"
        file_output.format.file_format = "OPEN_EXR"
        file_output.format.color_mode = "RGBA"
        file_output.format.color_depth = "32"
        file_output.file_output_items.new("FLOAT", aov_name)
        group.links.new(
            render_layers.outputs[aov_name], file_output.inputs[aov_name]
        )

        render_scene.render.resolution_x = resolution
        render_scene.render.resolution_y = max(16, resolution // 2)
        render_scene.render.resolution_percentage = 100
        render_scene.render.film_transparent = False
        render_scene.render.use_compositing = True
        render_scene.render.image_settings.media_type = "IMAGE"
        render_scene.render.image_settings.file_format = "OPEN_EXR"
        render_scene.render.image_settings.color_mode = "RGBA"
        render_scene.render.image_settings.color_depth = "32"
        combined_path = os.path.join(temporary_directory, "combined.exr")
        render_scene.render.filepath = combined_path
        try:
            render_scene.view_settings.view_transform = "Standard"
            render_scene.view_settings.look = "None"
        except (TypeError, ValueError):
            pass

        requested_device = getattr(settings, "cycles_device", "CPU")
        (
            actual_device,
            cycles_preferences,
            cycles_preferences_state,
        ) = _configure_cycles_device(render_scene, requested_device)
        render_scene.cycles.device = actual_device
        if requested_device == "GPU" and actual_device == "CPU":
            print("Blend Acoustics: no usable Cycles GPU device; using CPU")
        render_scene.cycles.samples = max(1, int(samples))
        render_scene.cycles.use_denoising = False
        render_scene.cycles.use_adaptive_sampling = False
        reflection_bounces = max(1, int(settings.max_reflections) + 1)
        transmission_bounces = max(
            0, int(getattr(settings, "max_transmission_bounces", 4))
        )
        render_scene.cycles.max_bounces = reflection_bounces + transmission_bounces
        for name in ("diffuse_bounces", "glossy_bounces"):
            if hasattr(render_scene.cycles, name):
                setattr(render_scene.cycles, name, reflection_bounces)
        for name in ("transmission_bounces", "transparent_max_bounces"):
            if hasattr(render_scene.cycles, name):
                setattr(render_scene.cycles, name, transmission_bounces)

        render_scene.view_layers[0].update()
        bpy.ops.render.render(scene=render_scene.name, write_still=True)

        candidates = [
            os.path.join(temporary_directory, name)
            for name in os.listdir(temporary_directory)
            if name.endswith(".exr") and aov_name in name
        ]
        if not candidates:
            raise RuntimeError("Cycles did not produce the acoustic distance AOV")
        if not os.path.isfile(combined_path):
            combined_candidates = [
                os.path.join(temporary_directory, name)
                for name in os.listdir(temporary_directory)
                if name.endswith(".exr") and "combined" in name
            ]
            if not combined_candidates:
                raise RuntimeError("Cycles did not produce the acoustic panorama")
            combined_path = combined_candidates[0]

        width = int(render_scene.render.resolution_x)
        height = int(render_scene.render.resolution_y)
        distance = _read_exr_channel(candidates[0], "R", width, height)
        combined = np.stack(
            [
                _read_exr_channel(combined_path, channel, width, height)
                for channel in ("R", "G", "B")
            ],
            axis=2,
        )
    finally:
        if temporary_scene is not None:
            try:
                bpy.data.scenes.remove(temporary_scene)
            except (ReferenceError, RuntimeError):
                pass
        _restore_cycles_preferences(cycles_preferences, cycles_preferences_state)
        for temporary_object in reversed(temporary_objects):
            try:
                bpy.data.objects.remove(temporary_object, do_unlink=True)
            except ReferenceError:
                pass
        for collection, data in reversed(temporary_data):
            try:
                collection.remove(data)
            except (ReferenceError, RuntimeError):
                pass
        for material in temporary_materials:
            try:
                bpy.data.materials.remove(material)
            except (ReferenceError, RuntimeError):
                pass
        shutil.rmtree(temporary_directory, ignore_errors=True)

    channels = audio_channel_count(settings)
    return _impulse_from_panorama(
        distance,
        combined,
        listener_position,
        listener_forward,
        listener_right,
        listener_up,
        obj,
        settings,
        source_bands,
        sample_rate,
        output_length,
        speed_of_sound,
        channels,
        surfaces,
        bounds,
        seed,
        convolve_source=convolve_source,
        noise_factory=noise_factory,
        tail_cache=tail_cache,
        noise_id=noise_id,
    )

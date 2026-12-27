"""Offline, physically based acoustic rendering for Blender scenes.

The renderer uses an image-source approximation for early specular reflections and
an absorption-dependent diffuse tail for late reverb. Audio decoding uses Blender's
`aud` library with an FFmpeg fallback. NumPy is bundled with Blender, and WAV output
uses Python's standard library.
"""

from __future__ import annotations

import ctypes
import itertools
import math
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass

import bpy
import numpy as np
from mathutils import Vector

from .properties import audio_channel_count, effective_beam_angle, effective_blend


_EPSILON = 1.0e-6
_DEFAULT_ABSORPTION = np.array([0.10, 0.10, 0.10], dtype=np.float64)
# Approximate air attenuation in dB/m for low, mid, and high bands.
_AIR_ABSORPTION_DB_PER_M = np.array([0.001, 0.003, 0.010], dtype=np.float64)


def _speed_of_sound(settings):
    """Return the shared propagation speed for offline and preview physics.

    The explicit ``sound_speed`` property wins when present.  Older snapshots
    or scripts may only set a temperature, so both paths use the same dry-air
    fallback instead of diverging silently.
    """
    if hasattr(settings, "sound_speed") and settings.sound_speed is not None:
        value = float(settings.sound_speed)
    else:
        temperature = float(getattr(settings, "temperature_c", 20.0))
        value = 331.3 + 0.606 * temperature
    return max(value, 1.0e-6)


def _air_factor(settings, distance, band):
    if not settings.air_absorption:
        return 1.0
    strength = getattr(settings, "air_absorption_strength", 1.0)
    decibels = float(_AIR_ABSORPTION_DB_PER_M[band]) * strength * distance
    return 10.0 ** (-decibels / 20.0)


@dataclass
class Surface:
    vertices: np.ndarray
    normal: np.ndarray
    area: float
    absorption: np.ndarray
    scattering: float
    transmission: float


@dataclass
class ImagePath:
    distance: float
    points: list[np.ndarray]
    reflection: np.ndarray
    # A diffraction path uses the product of its two edge-distance spreading
    # terms instead of the specular path's single 1/distance term.  Keep this
    # explicit so the shared path-amplitude code cannot accidentally apply the
    # wrong delay and attenuation to an edge arrival.
    diffraction: bool = False
    edge_surfaces: tuple[int, ...] = ()


def _material_acoustics(material):
    if material is not None and hasattr(material, "blend_acoustics"):
        props = material.blend_acoustics
        return (
            np.array(
                [props.absorption_low, props.absorption_mid, props.absorption_high],
                dtype=np.float64,
            ),
            float(props.scattering),
            float(props.transmission),
        )
    return _DEFAULT_ABSORPTION.copy(), 0.10, 0.0


def _scene_surfaces(scene, max_surfaces):
    """Extract evaluated, world-space triangles and their acoustic materials."""
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    surfaces = []

    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        # Acoustic properties live on the original Material IDs.  The
        # evaluated copy can retain stale values after a custom PropertyGroup
        # slider changes without tagging the depsgraph.  Keep the evaluated
        # slots as a fallback for geometry nodes, but prefer the original
        # slots so absorption, scattering, and transmission are authoritative.
        original_slots = list(obj.material_slots)
        evaluated = obj.evaluated_get(depsgraph)
        mesh = None
        try:
            mesh = evaluated.to_mesh()
            if mesh is None:
                continue
            mesh.calc_loop_triangles()
            matrix = evaluated.matrix_world
            world_vertices = [matrix @ vertex.co for vertex in mesh.vertices]
            slots = list(evaluated.material_slots)
            for triangle in mesh.loop_triangles:
                indices = triangle.vertices
                if len(indices) != 3:
                    continue
                points = np.array(
                    [tuple(world_vertices[index]) for index in indices], dtype=np.float64
                )
                if not np.all(np.isfinite(points)):
                    continue
                cross = np.cross(points[1] - points[0], points[2] - points[0])
                if not np.all(np.isfinite(cross)):
                    continue
                area = 0.5 * float(np.linalg.norm(cross))
                if not math.isfinite(area) or area <= 1.0e-10:
                    continue
                normal = cross / np.linalg.norm(cross)
                if not np.all(np.isfinite(normal)):
                    continue
                material = None
                material_index = triangle.material_index
                if 0 <= material_index < len(original_slots):
                    material = original_slots[material_index].material
                if material is None and 0 <= material_index < len(slots):
                    material = slots[material_index].material
                absorption, scattering, transmission = _material_acoustics(material)
                surfaces.append(
                    Surface(points, normal, area, absorption, scattering, transmission)
                )
        finally:
            if mesh is not None:
                evaluated.to_mesh_clear()

    if len(surfaces) > max_surfaces:
        # Evenly spaced selection retains geometry distributed around the scene.
        indices = np.linspace(0, len(surfaces) - 1, max_surfaces).astype(int)
        surfaces = [surfaces[int(index)] for index in indices]

    if not surfaces:
        return surfaces, None

    all_points = np.concatenate([surface.vertices for surface in surfaces], axis=0)
    bounds = (all_points.min(axis=0), all_points.max(axis=0))
    return surfaces, bounds


def _reflect_point(point, surface):
    distance = np.dot(point - surface.vertices[0], surface.normal)
    return point - 2.0 * distance * surface.normal


def _point_in_triangle(point, triangle):
    a, b, c = triangle
    v0 = b - a
    v1 = c - a
    v2 = point - a
    d00 = float(np.dot(v0, v0))
    d01 = float(np.dot(v0, v1))
    d11 = float(np.dot(v1, v1))
    d20 = float(np.dot(v2, v0))
    d21 = float(np.dot(v2, v1))
    denominator = d00 * d11 - d01 * d01
    if abs(denominator) <= _EPSILON:
        return False
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    u = 1.0 - v - w
    tolerance = 1.0e-5
    return u >= -tolerance and v >= -tolerance and w >= -tolerance


def _reflection_on_physical_edge(point, surface_index, surfaces):
    """Reject a specular hit sitting on an edge shared with a non-coplanar face.

    A closed opaque box must not reflect through its corners.  Coplanar
    triangulation diagonals remain valid because their shared face normals
    are parallel.
    """
    surface = surfaces[surface_index]
    vertices = surface.vertices
    tolerance = 1.0e-5
    near_edge = any(
        _point_segment_distance(point, vertices[first], vertices[second])
        <= tolerance
        for first, second in ((0, 1), (1, 2), (2, 0))
    )
    if not near_edge:
        return False
    for index, other in enumerate(surfaces):
        if index == surface_index:
            continue
        if abs(float(np.dot(surface.normal, other.normal))) >= 1.0 - 1.0e-5:
            continue
        if abs(float(np.dot(point - other.vertices[0], other.normal))) > tolerance:
            continue
        if _point_in_triangle(point, other.vertices):
            return True
    return False


def _ray_plane_hit(origin, target, surface):
    """Return the hit on a triangle for the segment origin -> target."""
    direction = target - origin
    denominator = float(np.dot(direction, surface.normal))
    if abs(denominator) <= _EPSILON:
        return None
    parameter = float(
        np.dot(surface.vertices[0] - origin, surface.normal) / denominator
    )
    if parameter <= 1.0e-5 or parameter >= 1.0 - 1.0e-5:
        return None
    point = origin + parameter * direction
    if not _point_in_triangle(point, surface.vertices):
        return None
    return point


def _ray_triangle_parameter(origin, direction, surface):
    """Moeller-Trumbore intersection; direction is a segment, so t is 0..1.

    These are three-vectors, so scalar arithmetic is substantially faster than
    creating several tiny NumPy arrays for every triangle in a dense room.
    """
    a, b, c = surface.vertices
    ox, oy, oz = (float(value) for value in origin)
    dx, dy, dz = (float(value) for value in direction)
    ax, ay, az = (float(value) for value in a)
    bx, by, bz = (float(value) for value in b)
    cx, cy, cz = (float(value) for value in c)
    e1x, e1y, e1z = bx - ax, by - ay, bz - az
    e2x, e2y, e2z = cx - ax, cy - ay, cz - az
    hx = dy * e2z - dz * e2y
    hy = dz * e2x - dx * e2z
    hz = dx * e2y - dy * e2x
    determinant = e1x * hx + e1y * hy + e1z * hz
    if abs(determinant) <= _EPSILON:
        return None
    inverse = 1.0 / determinant
    sx, sy, sz = ox - ax, oy - ay, oz - az
    u = inverse * (sx * hx + sy * hy + sz * hz)
    if u < -1.0e-5 or u > 1.0 + 1.0e-5:
        return None
    qx = sy * e1z - sz * e1y
    qy = sz * e1x - sx * e1z
    qz = sx * e1y - sy * e1x
    v = inverse * (dx * qx + dy * qy + dz * qz)
    if v < -1.0e-5 or u + v > 1.0 + 1.0e-5:
        return None
    parameter = inverse * (e2x * qx + e2y * qy + e2z * qz)
    if parameter <= 1.0e-5 or parameter >= 1.0 - 1.0e-5:
        return None
    return parameter


def _segment_blocked(start, end, surfaces, ignore=()):
    ignored = set(ignore)
    direction = end - start
    if float(np.linalg.norm(direction)) <= _EPSILON:
        return False
    for index, surface in enumerate(surfaces):
        if index in ignored:
            continue
        if _ray_triangle_parameter(start, direction, surface) is not None:
            return True
    return False


def _direct_transmission(start, end, surfaces):
    """Return amplitude transmission through the first few surfaces on a ray."""
    total = 1.0
    current_start = np.asarray(start, dtype=np.float64).copy()
    current_end = np.asarray(end, dtype=np.float64).copy()
    ignored = set()

    for _ in range(32):
        nearest = None
        direction = current_end - current_start
        for index, surface in enumerate(surfaces):
            if index in ignored:
                continue
            parameter = _ray_triangle_parameter(current_start, direction, surface)
            if parameter is not None and (nearest is None or parameter < nearest[0]):
                nearest = (parameter, index)
        if nearest is None:
            return total

        parameter, index = nearest
        surface = surfaces[index]
        total *= math.sqrt(max(0.0, min(1.0, surface.transmission)))
        if total <= 1.0e-5:
            return 0.0
        ignored.add(index)
        hit = current_start + parameter * direction
        length = float(np.linalg.norm(direction))
        if length <= _EPSILON:
            return total
        current_start = hit + direction / length * 1.0e-4

    return total


# Rays in these directions test whether sound can escape into Blender's
# infinite world.  Use all 26 neighbour directions, not just axes and body
# diagonals: a missing wall or a narrow open end must not be hidden by a
# coarse set of probes.  A closed room returns a hit in every direction.
_ENCLOSURE_DIRECTIONS = tuple(
    np.array([x, y, z], dtype=np.float64) / math.sqrt(x * x + y * y + z * z)
    for x in (-1, 0, 1)
    for y in (-1, 0, 1)
    for z in (-1, 0, 1)
    if (x, y, z) != (0, 0, 0)
)


def _point_enclosed(point, surfaces, bounds):
    if bounds is None or not surfaces:
        return False
    center = (bounds[0] + bounds[1]) * 0.5
    extent = max(float(np.linalg.norm(bounds[1] - bounds[0])), 1.0)
    distance = extent * 4.0 + float(np.linalg.norm(point - center)) + 1.0
    for direction in _ENCLOSURE_DIRECTIONS:
        end = point + direction * distance
        segment = end - point
        hit = False
        for surface in surfaces:
            parameter = _ray_triangle_parameter(point, segment, surface)
            if parameter is not None and parameter > 1.0e-5:
                hit = True
                break
        if not hit:
            return False
    return True


def _point_enclosure_fraction(point, surfaces, bounds):
    """Fraction of the probe directions that hit the enclosing geometry."""
    if bounds is None or not surfaces:
        return 0.0
    center = (bounds[0] + bounds[1]) * 0.5
    extent = max(float(np.linalg.norm(bounds[1] - bounds[0])), 1.0)
    distance = extent * 4.0 + float(np.linalg.norm(point - center)) + 1.0
    hits = 0
    for direction in _ENCLOSURE_DIRECTIONS:
        end = point + direction * distance
        segment = end - point
        for surface in surfaces:
            parameter = _ray_triangle_parameter(point, segment, surface)
            if parameter is not None and parameter > 1.0e-5:
                hits += 1
                break
    return hits / max(1, len(_ENCLOSURE_DIRECTIONS))


# A single escaping probe is enough to make an open world non-reverberant.
# The lower threshold is deliberately high: a corridor with one open end is
# not a diffuse room, and its corner arrivals are handled by edge diffraction
# below rather than by a room-wide noise tail.
_ENCLOSURE_LOWER = 0.97
_ENCLOSURE_UPPER = 1.0


def _enclosure_factor(source_position, listener_position, surfaces, bounds):
    """Return a smooth 0..1 enclosure factor for diffuse-reverb support.

    A closed room hits every probe direction, while an empty Blender world
    hits none.  A hallway with one narrow end open still surrounds both source
    and listener over almost the full sphere; treating a single escaping probe
    as a completely open world silenced all diffuse reverb there.  Requiring
    most probes to hit keeps genuinely open worlds tail-free while retaining a
    partial diffuse field for mostly enclosed, partially open spaces.
    """
    if bounds is None or not surfaces:
        return 0.0
    fraction = min(
        _point_enclosure_fraction(source_position, surfaces, bounds),
        _point_enclosure_fraction(listener_position, surfaces, bounds),
    )
    if fraction <= _ENCLOSURE_LOWER:
        return 0.0
    if fraction >= _ENCLOSURE_UPPER:
        return 1.0
    value = (fraction - _ENCLOSURE_LOWER) / (_ENCLOSURE_UPPER - _ENCLOSURE_LOWER)
    return value * value * (3.0 - 2.0 * value)


def _reverb_is_enclosed(source_position, listener_position, surfaces, bounds):
    """Diffuse reverb requires meaningful enclosure around source and listener."""
    return _enclosure_factor(source_position, listener_position, surfaces, bounds) > 0.0


_MAX_REFLECTION_SURFACES = 65536
_MAX_REFLECTION_DEPTH = 64
_MAX_REFLECTION_PATHS = 8192


def _bounded_reflection_request(surface_count, max_depth, max_paths):
    """Clamp reflection enumeration inputs to bounded, non-negative values."""
    try:
        surface_count = int(surface_count)
        max_depth = int(max_depth)
        max_paths = int(max_paths)
    except (TypeError, ValueError, OverflowError):
        return 0, 0, 0
    surface_count = max(0, min(_MAX_REFLECTION_SURFACES, surface_count))
    max_depth = max(0, min(_MAX_REFLECTION_DEPTH, max_depth))
    max_paths = max(0, min(_MAX_REFLECTION_PATHS, max_paths))
    return surface_count, max_depth, max_paths


def _reflection_sequences_python(surface_count, max_depth, max_paths, seed=17):
    surface_count, max_depth, max_paths = _bounded_reflection_request(
        surface_count, max_depth, max_paths
    )
    if surface_count == 0 or max_depth <= 0 or max_paths <= 0:
        return []
    rng = np.random.default_rng(seed)
    if surface_count > max_paths:
        indices = rng.choice(surface_count, max_paths, replace=False)
        sequences = [(int(index),) for index in indices]
    else:
        sequences = [(index,) for index in range(surface_count)]
    seen = set(sequences)
    if max_depth <= 1 or len(sequences) >= max_paths:
        return sequences

    # Small rooms can be enumerated exactly. Besides avoiding duplicate
    # rejection loops, this makes the common cube-room case deterministic and
    # much faster than thousands of scalar NumPy RNG calls.
    possible = sum(
        surface_count * (surface_count - 1) ** (depth - 1)
        for depth in range(2, max_depth + 1)
    )
    if possible <= max_paths:
        for depth in range(2, max_depth + 1):
            for sequence in itertools.product(range(surface_count), repeat=depth):
                if any(
                    sequence[index] == sequence[index - 1]
                    for index in range(1, depth)
                ):
                    continue
                if sequence not in seen:
                    seen.add(sequence)
                    sequences.append(sequence)
        return sequences

    # Dense scenes use batched sampling. Each batch creates whole arrays of
    # candidate paths instead of calling rng.integers once per rejected path.
    max_attempts = max_paths * 80
    attempts = 0
    while len(sequences) < max_paths and attempts < max_attempts:
        batch_size = min(max_paths * 4, max_attempts - attempts)
        attempts += batch_size
        depths = rng.integers(2, max_depth + 1, size=batch_size)
        batch_candidates = []
        for depth_value in np.unique(depths):
            depth = int(depth_value)
            count = int(np.count_nonzero(depths == depth_value))
            candidates = rng.integers(0, surface_count, size=(count, depth))
            for candidate in candidates:
                sequence = tuple(int(value) for value in candidate)
                if any(
                    sequence[index] == sequence[index - 1]
                    for index in range(1, depth)
                ):
                    continue
                batch_candidates.append(sequence)
        # Do not let the numerically smallest depths consume the whole path
        # budget before deeper paths have a chance to be sampled.
        for index in rng.permutation(len(batch_candidates)):
            sequence = batch_candidates[int(index)]
            if sequence in seen:
                continue
            seen.add(sequence)
            sequences.append(sequence)
            if len(sequences) >= max_paths:
                return sequences
    return sequences


_NATIVE_LIBRARY = None
_NATIVE_LIBRARY_FAILED = False


def _native_library():
    global _NATIVE_LIBRARY, _NATIVE_LIBRARY_FAILED
    if _NATIVE_LIBRARY is not None or _NATIVE_LIBRARY_FAILED:
        return _NATIVE_LIBRARY
    directory = os.path.dirname(__file__)
    if os.name == "nt":
        names = ("blend_acoustics_native.dll",)
    elif sys.platform == "darwin":
        names = ("libblend_acoustics_native.dylib",)
    else:
        names = ("libblend_acoustics_native.so",)
    for name in names:
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        try:
            library = ctypes.CDLL(path)
            function = library.ba_reflection_sequences
            function.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
            ]
            function.restype = ctypes.c_int
            _NATIVE_LIBRARY = library
            return library
        except (OSError, AttributeError):
            continue
    _NATIVE_LIBRARY_FAILED = True
    return None


def _native_reflection_sequences(surface_count, max_depth, max_paths, seed):
    surface_count, max_depth, max_paths = _bounded_reflection_request(
        surface_count, max_depth, max_paths
    )
    if surface_count <= 0 or max_depth <= 0 or max_paths <= 0:
        return None
    library = _native_library()
    if library is None:
        return None
    try:
        lengths = (ctypes.c_int * max_paths)()
        indices = (ctypes.c_int * (max_paths * max_depth))()
        count = library.ba_reflection_sequences(
            int(surface_count),
            int(max_depth),
            int(max_paths),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            lengths,
            indices,
            int(max_paths),
        )
    except (OSError, ValueError, OverflowError, MemoryError):
        return None
    if count < 0 or count > max_paths:
        return None
    sequences = []
    for index in range(count):
        depth = int(lengths[index])
        if depth < 0 or depth > max_depth:
            return None
        start = index * max_depth
        sequence = tuple(int(value) for value in indices[start : start + depth])
        if any(value < 0 or value >= surface_count for value in sequence):
            return None
        sequences.append(sequence)
    return sequences


def _reflection_sequences(surface_count, max_depth, max_paths, seed=17):
    surface_count, max_depth, max_paths = _bounded_reflection_request(
        surface_count, max_depth, max_paths
    )
    if surface_count <= 0 or max_depth <= 0 or max_paths <= 0:
        return []
    native = _native_reflection_sequences(surface_count, max_depth, max_paths, seed)
    if native is not None:
        return native
    return _reflection_sequences_python(surface_count, max_depth, max_paths, seed)


def _evaluate_image_path(source, receiver, sequence, surfaces, allow_transmission=False):
    """Validate one image-source path and return its length and band reflections."""
    depth = len(sequence)
    if depth == 0:
        return None

    # images[k] is the receiver image after reflecting across surfaces k..end.
    images = [None] * (depth + 1)
    images[depth] = receiver.copy()
    for index in range(depth - 1, -1, -1):
        images[index] = _reflect_point(images[index + 1], surfaces[sequence[index]])

    points = []
    origin = source
    for index, surface_index in enumerate(sequence):
        hit = _ray_plane_hit(origin, images[index], surfaces[surface_index])
        if hit is None:
            return None
        if _reflection_on_physical_edge(hit, surface_index, surfaces):
            return None
        points.append(hit)
        origin = hit

    # Reject paths blocked by another surface before reaching their next bounce.
    for index in range(depth):
        start = source if index == 0 else points[index - 1]
        ignore = set(sequence[: index + 1])
        if not allow_transmission and _segment_blocked(start, points[index], surfaces, ignore=ignore):
            return None
    if not allow_transmission and _segment_blocked(points[-1], receiver, surfaces, ignore=set(sequence)):
        return None

    # Apply the frequency-dependent energy coefficients and diffuse scattering.
    reflection = np.ones(3, dtype=np.float64)
    for surface_index in sequence:
        surface = surfaces[surface_index]
        energy = np.clip(1.0 - surface.absorption - surface.transmission, 0.0, 1.0)
        reflection *= np.sqrt(energy) * (1.0 - 0.5 * surface.scattering)

    segments = [source] + points + [receiver]
    distance = sum(float(np.linalg.norm(segments[i + 1] - segments[i])) for i in range(len(segments) - 1))
    if distance <= _EPSILON:
        return None
    return ImagePath(distance, points, reflection)


def _edge_vertex_key(point):
    """Quantize a vertex so triangulated mesh edges can be reunited."""
    return tuple(int(round(float(value) * 100000.0)) for value in point)


def _point_segment_distance(point, start, end):
    segment = end - start
    length_squared = float(np.dot(segment, segment))
    if length_squared <= _EPSILON:
        return float(np.linalg.norm(point - start))
    fraction = float(np.dot(point - start, segment) / length_squared)
    fraction = max(0.0, min(1.0, fraction))
    return float(np.linalg.norm(point - (start + fraction * segment)))


def _diffraction_edge_candidates(source, receiver, surfaces):
    """Return real mesh edges near the shadow ray, not triangle diagonals.

    A quad is normally stored as two coplanar triangles.  Their shared diagonal
    is only a tessellation artifact and must not create a fictitious acoustic
    arrival.  Boundary edges and edges between non-coplanar faces are physical
    diffraction edges.  Reunite shared vertices before making that decision so
    triangulated room walls retain their actual corners.
    """
    edges = {}
    for surface_index, surface in enumerate(surfaces):
        vertices = surface.vertices
        for first, second in ((0, 1), (1, 2), (2, 0)):
            a = vertices[first]
            b = vertices[second]
            key = tuple(sorted((_edge_vertex_key(a), _edge_vertex_key(b))))
            if key not in edges:
                edges[key] = [a.copy(), b.copy(), []]
            edges[key][2].append((surface_index, surface.normal))

    candidates = []
    for a, b, adjacent in edges.values():
        length = float(np.linalg.norm(b - a))
        if length <= 1.0e-5:
            continue
        if len(adjacent) > 1:
            reference = adjacent[0][1]
            coplanar = all(
                abs(float(np.dot(reference, normal))) >= 1.0 - 1.0e-5
                for _, normal in adjacent[1:]
            )
            if coplanar:
                continue
        surface_indices = tuple(sorted({index for index, _ in adjacent}))
        midpoint = (a + b) * 0.5
        candidates.append(
            (
                _point_segment_distance(midpoint, source, receiver),
                length,
                a,
                b,
                surface_indices,
            )
        )
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[:64]


def _segment_clear_for_diffraction(start, end, surfaces, edge_point):
    """Check both legs while allowing only the actual edge contact point."""
    direction = end - start
    tolerance = max(1.0e-4, float(np.linalg.norm(direction)) * 1.0e-6)
    for surface in surfaces:
        parameter = _ray_triangle_parameter(start, direction, surface)
        if parameter is None:
            continue
        hit = start + parameter * direction
        if float(np.linalg.norm(hit - edge_point)) <= tolerance:
            continue
        return False
    return True


def _same_diffraction_edge_sector(a, b, edge_surface_indices, surfaces, source, receiver):
    """Return whether both endpoints lie in the same free-space wedge at an edge.

    A sealed box edge joins two faces that separate its interior from the open
    exterior.  Source and listener are then in different local sectors around
    the edge, so no diffraction path can cross the solid surface.  An open
    L-corner leaves both endpoints in the same sector and still diffracts.
    """
    edge = b - a
    edge_length = float(np.linalg.norm(edge))
    if edge_length <= 1.0e-6:
        return False
    edge_unit = edge / edge_length
    reference = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(edge_unit, reference))) > 0.9:
        reference = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    basis_x = reference - edge_unit * float(np.dot(reference, edge_unit))
    basis_x /= max(float(np.linalg.norm(basis_x)), 1.0e-12)
    basis_y = np.cross(edge_unit, basis_x)

    def angle(vector):
        perpendicular = vector - edge_unit * float(np.dot(vector, edge_unit))
        x = float(np.dot(perpendicular, basis_x))
        y = float(np.dot(perpendicular, basis_y))
        if math.hypot(x, y) <= 1.0e-8:
            return None
        return math.atan2(y, x)

    face_angles = []
    for index in edge_surface_indices:
        for vertex in surfaces[index].vertices:
            value = angle(vertex - a)
            if value is not None:
                face_angles.append(value)
                break
    if not face_angles:
        return False
    unique_angles = []
    for value in face_angles:
        if not any(
            abs(((value - existing + math.pi) % (2.0 * math.pi)) - math.pi) <= 1.0e-6
            for existing in unique_angles
        ):
            unique_angles.append(value)

    source_angle = angle(source - a)
    receiver_angle = angle(receiver - a)
    if source_angle is None or receiver_angle is None:
        return False

    def arc_crosses_face(start, end):
        span = (end - start) % (2.0 * math.pi)
        for value in unique_angles:
            relative = (value - start) % (2.0 * math.pi)
            if 1.0e-7 < relative < span - 1.0e-7:
                return True
        return False

    # Same sector means at least one of the two arcs between the endpoints
    # does not cross a face plane.  Different sectors have a face on each arc.
    return not (
        arc_crosses_face(source_angle, receiver_angle)
        and arc_crosses_face(receiver_angle, source_angle)
    )


def _diffraction_paths(source, receiver, surfaces, max_paths=24):
    """Approximate the first edge-diffracted arrivals around a shadowing wall.

    This is a localized Keller-style fallback, not a claim to solve the wave
    equation.  Each valid path goes source -> one mesh edge -> listener.  Its
    delay is the actual two-leg distance, while pressure spreading uses
    ``1/sqrt(r_source * r_listener)``.  Low bands diffract more strongly than
    high bands, and material absorption at the edge reduces the coefficient.
    No diffuse or room-wide tail is generated by this function.
    """
    if not surfaces or _segment_blocked(source, receiver, surfaces) is False:
        return []
    direct_distance = float(np.linalg.norm(receiver - source))
    if direct_distance <= _EPSILON:
        return []

    paths = []
    band_frequencies = np.array([500.0, 1500.0, 3000.0], dtype=np.float64)
    band_diffraction = 0.35 * np.sqrt(1000.0 / band_frequencies)
    for _, _, a, b, edge_surface_indices in _diffraction_edge_candidates(
        source, receiver, surfaces
    ):
        if not _same_diffraction_edge_sector(
            a, b, edge_surface_indices, surfaces, source, receiver
        ):
            continue
        # The midpoint is the usual case for a vertical corridor corner.  Try
        # quarter points as a fallback for an edge whose midpoint is occluded.
        for fraction in (0.5, 0.25, 0.75):
            edge_point = a + (b - a) * fraction
            source_distance = float(np.linalg.norm(edge_point - source))
            listener_distance = float(np.linalg.norm(receiver - edge_point))
            if min(source_distance, listener_distance) <= _EPSILON:
                continue
            if not _segment_clear_for_diffraction(
                source, edge_point, surfaces, edge_point
            ):
                continue
            if not _segment_clear_for_diffraction(
                edge_point, receiver, surfaces, edge_point
            ):
                continue

            adjacent = [surfaces[index] for index in edge_surface_indices]
            absorption = np.mean(
                [surface.absorption for surface in adjacent], axis=0
            )
            edge_reflection = np.sqrt(np.clip(1.0 - absorption, 0.0, 1.0))
            reflection = band_diffraction * edge_reflection
            paths.append(
                ImagePath(
                    source_distance + listener_distance,
                    [edge_point],
                    reflection,
                    diffraction=True,
                    edge_surfaces=edge_surface_indices,
                )
            )
            # One arrival per geometric edge avoids coherently stacking several
            # samples along the same edge into an artificial spike.
            break
        if len(paths) >= max_paths:
            break
    return paths


def _speaker_source_sound(obj):
    """Return the native Speaker sound, with the add-on field as a fallback."""
    props = obj.blend_acoustics_emitter
    if obj.type == "SPEAKER" and obj.data is not None:
        # Native Speaker controls are the canonical source for native speakers.
        # This prevents a stale acoustic source from overriding a newly chosen
        # original audio file in Blender's Speaker > Sound field.
        if obj.data.sound is not None:
            return obj.data.sound
    return props.source_sound


def _speaker_seed_map(scene):
    """Return stable seeds in scene speaker order for offline and preview.

    Native speakers remain in the order even when their acoustic emitter is
    disabled.  Add-on speakers that are enabled or have a source are included
    as well.  Thus disabling one speaker does not renumber the others, and the
    offline renderer and a fresh preview assign identical random sequences.
    """
    ordered = []
    for obj in scene.objects:
        props = getattr(obj, "blend_acoustics_emitter", None)
        if obj.type == "SPEAKER" or (
            props is not None
            and (props.enabled or props.source_sound is not None)
        ):
            ordered.append(obj)
    return {
        obj.as_pointer(): 17 + speaker_index * 101
        for speaker_index, obj in enumerate(ordered)
    }


def _source_file_paths(speakers):
    paths = set()
    for obj in speakers:
        sound = _speaker_source_sound(obj)
        if sound is None or not sound.filepath:
            continue
        try:
            path = os.path.abspath(bpy.path.abspath(sound.filepath))
            paths.add(os.path.normcase(os.path.realpath(path)))
        except (TypeError, ValueError):
            continue
    return paths


def _speaker_forward(obj):
    direction = obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))
    if direction.length <= _EPSILON:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return np.array(tuple(direction.normalized()), dtype=np.float64)


def _frame_from_listener_transform(position, rotation):
    forward_vector = rotation @ Vector((0.0, 0.0, -1.0))
    up_vector = rotation @ Vector((0.0, 1.0, 0.0))
    forward_vector.normalize()
    up_vector.normalize()
    right_vector = forward_vector.cross(up_vector)
    if right_vector.length <= _EPSILON:
        right_vector = Vector((1.0, 0.0, 0.0))
    right_vector.normalize()
    up_vector = right_vector.cross(forward_vector).normalized()
    return (
        np.array(tuple(position), dtype=np.float64),
        np.array(tuple(forward_vector), dtype=np.float64),
        np.array(tuple(right_vector), dtype=np.float64),
        np.array(tuple(up_vector), dtype=np.float64),
    )


def _object_listener_frame(obj):
    matrix = obj.matrix_world
    return _frame_from_listener_transform(matrix.translation.copy(), matrix.to_quaternion())


def _viewport_listener_transform():
    """Return a 3D View camera transform, including from timer callbacks."""
    screens = []
    context_screen = getattr(bpy.context, "screen", None)
    if context_screen is not None:
        screens.append(context_screen)
    window_manager = getattr(bpy.context, "window_manager", None)
    if window_manager is not None:
        for window in window_manager.windows:
            screen = getattr(window, "screen", None)
            if screen is not None and screen not in screens:
                screens.append(screen)

    for screen in screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            region = area.spaces.active.region_3d
            if region is None:
                continue
            try:
                distance = float(region.view_distance)
                if distance <= 0.0:
                    continue
                rotation = region.view_rotation.copy()
                position = region.view_location.copy() + rotation @ Vector((0.0, 0.0, distance))
                return position, rotation
            except (AttributeError, TypeError, ValueError):
                pass
            try:
                matrix = region.view_matrix.inverted()
                return matrix.translation.copy(), matrix.to_quaternion()
            except (AttributeError, TypeError, ValueError):
                continue
    return None


def _listener_transform(scene):
    """Return the listener position and rotation in one consistent priority order.

    An explicitly enabled listener is intentional user input and therefore takes
    precedence over the viewport. The viewport is used only when no explicit
    listener is selected; the scene camera is the final scene-specific fallback.
    """
    settings = scene.blend_acoustics
    listener = settings.listener_object
    if listener is not None:
        try:
            if listener.blend_acoustics_listener.enabled:
                matrix = listener.matrix_world
                return matrix.translation.copy(), matrix.to_quaternion()
        except ReferenceError:
            pass

    if getattr(settings, "use_viewport_listener", True):
        viewport_transform = _viewport_listener_transform()
        if viewport_transform is not None:
            return viewport_transform

    if scene.camera is not None:
        matrix = scene.camera.matrix_world
        return matrix.translation.copy(), matrix.to_quaternion()

    # A useful fallback for scenes without a camera, listener, or viewport.
    position = Vector((0.0, -5.0, 1.0))
    orientation = Vector((0.0, 1.0, -0.2)).to_track_quat("-Z", "Y")
    return position, orientation


def _listener_frame(scene):
    return _frame_from_listener_transform(*_listener_transform(scene))


def _cone_directivity(angle, full_angle, blend):
    if full_angle >= 2.0 * math.pi - 1.0e-6:
        return 1.0
    outer = max(full_angle * 0.5, 1.0e-5)
    inner = outer * (1.0 - max(0.0, min(1.0, blend)))
    if angle >= outer:
        return 0.0
    if angle <= inner or outer - inner <= 1.0e-8:
        return 1.0
    value = (outer - angle) / (outer - inner)
    return value * value * (3.0 - 2.0 * value)


def _directivity(props, forward, direction):
    if props.mode == "POINT":
        return 1.0
    length = float(np.linalg.norm(direction))
    if length <= _EPSILON:
        return 0.0
    direction = direction / length
    cosine = max(-1.0, min(1.0, float(np.dot(forward, direction))))
    angle = math.acos(cosine)
    return _cone_directivity(angle, effective_beam_angle(props), effective_blend(props))


def _speaker_gain_and_distance_floor(props):
    gain = 10.0 ** ((props.power_db - 94.0) / 20.0)
    distance_floor = 1.0
    if props.mode == "AREA" and props.beam_angle > 1.0e-6:
        if props.area_shape == "DISK":
            area = math.pi * (props.area_size * 0.5) ** 2
        else:
            area = props.area_size * props.area_size_y
        area = max(area, 1.0e-4)
        # A larger planar source spreads the same source power over more area.
        gain /= math.sqrt(area)
        distance_floor = max(1.0, math.sqrt(area) * 0.5)
    return gain, distance_floor


def _pan_for_direction(direction, listener_right):
    length = float(np.linalg.norm(direction))
    if length <= _EPSILON:
        return 0.0
    return float(np.clip(np.dot(direction / length, listener_right), -1.0, 1.0))


def _band_masks(length, sample_rate):
    frequencies = np.fft.rfftfreq(length, d=1.0 / sample_rate)
    low = np.clip((1000.0 - frequencies) / 750.0, 0.0, 1.0)
    high = np.clip((frequencies - 2000.0) / 2000.0, 0.0, 1.0)
    mid = np.clip(1.0 - low - high, 0.0, 1.0)
    return low, mid, high


def _split_bands(signal, masks):
    if len(signal) == 0:
        return [np.zeros(0, dtype=np.float64) for _ in masks]
    spectrum = np.fft.rfft(signal)
    return [np.fft.irfft(spectrum * mask, n=len(signal)) for mask in masks]


def _generated_signal(sample_rate):
    """A short chirp excites all three acoustic bands when no source is supplied."""
    count = max(1, int(0.35 * sample_rate))
    time = np.arange(count, dtype=np.float64) / sample_rate
    duration = count / sample_rate
    start_frequency = 180.0
    end_frequency = 4000.0
    phase = 2.0 * math.pi * (
        start_frequency * time + 0.5 * (end_frequency - start_frequency) * time * time / duration
    )
    envelope = np.sin(np.pi * np.arange(count) / max(1, count - 1)) ** 2
    return 0.5 * envelope * np.sin(phase)


def _resample_source(samples, source_rate, sample_rate):
    if len(samples) == 0:
        raise ValueError("The source contains no audio samples")
    if source_rate <= 0:
        raise ValueError("The source has an invalid sample rate")
    samples = np.asarray(samples, dtype=np.float64)
    if source_rate != sample_rate:
        target_length = max(1, int(round(len(samples) * sample_rate / source_rate)))
        source_positions = np.arange(len(samples), dtype=np.float64)
        target_positions = np.arange(target_length, dtype=np.float64) * source_rate / sample_rate
        samples = np.interp(target_positions, source_positions, samples)
    return np.ascontiguousarray(samples, dtype=np.float64)


def _load_with_aud(path, sample_rate):
    """Decode through Blender's bundled audio library, including compressed codecs."""
    import aud

    sound = aud.Sound.file(path)
    rate, channels = sound.specs
    data = np.asarray(sound.data(), dtype=np.float64)
    channels = int(channels)
    if data.ndim == 1:
        mono = data
    elif data.ndim == 2 and data.shape[1] == channels:
        mono = data.mean(axis=1)
    elif data.ndim == 2 and data.shape[0] == channels:
        mono = data.mean(axis=0)
    else:
        raise ValueError(f"Unexpected decoded audio shape: {data.shape}")
    return _resample_source(mono, float(rate), sample_rate)


def _load_with_ffmpeg(path, sample_rate):
    """Fallback decoder for codecs not supported by Blender's aud library."""
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("FFmpeg is not available on PATH")
    command = [
        executable,
        "-nostdin",
        "-v",
        "error",
        "-i",
        path,
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=120,
    )
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(message or f"FFmpeg exited with status {completed.returncode}")
    samples = np.frombuffer(completed.stdout, dtype="<f4").astype(np.float64)
    if len(samples) == 0:
        raise ValueError("FFmpeg decoded no audio samples")
    return samples


def _decode_source(path, sample_rate):
    errors = []
    for loader in (_load_with_aud, _load_with_ffmpeg):
        try:
            return loader(path, sample_rate)
        except Exception as exc:
            errors.append(f"{loader.__name__}: {exc}")
    raise RuntimeError("; ".join(errors))


def _load_source(sound, sample_rate):
    if sound is None:
        return _generated_signal(sample_rate), None

    temporary_path = None
    try:
        packed = getattr(sound, "packed_file", None)
        if packed is not None:
            suffix = os.path.splitext(sound.filepath)[1] or ".wav"
            with tempfile.NamedTemporaryFile(
                dir=bpy.app.tempdir or None, suffix=suffix, delete=False
            ) as handle:
                handle.write(packed.data)
                temporary_path = handle.name
            source_path = temporary_path
        else:
            source_path = bpy.path.abspath(sound.filepath)
            if not os.path.isfile(source_path):
                raise FileNotFoundError(source_path)
        samples = _decode_source(source_path, sample_rate)
        return samples, None
    except Exception as exc:
        warning = f"Could not read source sound '{sound.name}': {exc}; using generated chirp"
    finally:
        if temporary_path is not None:
            try:
                os.remove(temporary_path)
            except OSError:
                pass
    return _generated_signal(sample_rate), warning


def _fft_convolve(signal, impulse, output_length):
    if len(signal) == 0 or len(impulse) == 0:
        return np.zeros(output_length, dtype=np.float64)
    full_length = len(signal) + len(impulse) - 1
    fft_length = 1 << (full_length - 1).bit_length()
    result = np.fft.irfft(
        np.fft.rfft(signal, fft_length) * np.fft.rfft(impulse, fft_length), fft_length
    )[:output_length]
    if len(result) < output_length:
        result = np.pad(result, (0, output_length - len(result)))
    return result


def _surround_gains(direction, forward, right, up, channels, band):
    """Adjacent-speaker equal-power panning for 5.1 and 7.1 layouts.

    A cosine lobe assigned to every speaker makes a centered source leak into
    the whole array, which sounds like two separated stereo pairs. Only the
    two speakers bracketing the azimuth are used; circular wrapping keeps the
    rear channels contiguous instead of sending the back sound to the front.
    """
    direction = np.asarray(direction, dtype=np.float64)
    length = float(np.linalg.norm(direction))
    if length <= _EPSILON:
        direction = np.asarray(forward, dtype=np.float64)
    else:
        direction = direction / length
    local_x = float(np.dot(direction, right))
    local_y = float(np.dot(direction, forward))
    azimuth = math.atan2(local_x, local_y)
    if channels == 6:
        # L, R, C, LFE, Ls, Rs. The front pair is narrower than the rear pair.
        speaker_angles = ((-30.0, 0), (30.0, 1), (0.0, 2), (-110.0, 4), (110.0, 5))
        lfe_index = 3
    else:
        # L, R, C, LFE, Ls, Rs, Lrs, Rrs.
        speaker_angles = (
            (-30.0, 0),
            (30.0, 1),
            (0.0, 2),
            (-90.0, 4),
            (90.0, 5),
            (-150.0, 6),
            (150.0, 7),
        )
        lfe_index = 3
    ordered = sorted(
        (math.radians(degrees) % (2.0 * math.pi), index)
        for degrees, index in speaker_angles
    )
    gains = np.zeros(channels, dtype=np.float64)
    azimuth = azimuth % (2.0 * math.pi)
    for position, (start, first_index) in enumerate(ordered):
        end, second_index = ordered[(position + 1) % len(ordered)]
        span = (end - start) % (2.0 * math.pi)
        offset = (azimuth - start) % (2.0 * math.pi)
        if span <= _EPSILON or offset > span:
            continue
        fraction = offset / span
        # Equal-power panning: gains squared sum to one between the pair.
        gains[first_index] = math.cos(fraction * math.pi * 0.5)
        gains[second_index] = math.sin(fraction * math.pi * 0.5)
        break
    if not np.any(gains):
        gains[2] = 1.0
    if band == 0:
        gains[lfe_index] = 0.35 * float(np.max(gains))
    return gains


# Adult human head size used by the stereo binaural approximation. The ears
# sit on opposite sides of a spherical head 17.5 cm apart (8.75 cm radius from
# the head centre).  The three band centres match the renderer's low/mid/high
# split; the spherical-head shadow grows with frequency (ka), so low bass
# reaches both ears almost equally while high frequencies are localized more
# strongly.  This is a compact physical head model, not a full HRTF dataset.
_EAR_DISTANCE_M = 0.175
_HEAD_RADIUS_M = 0.5 * _EAR_DISTANCE_M
_HEAD_BAND_FREQUENCIES = np.array([500.0, 1500.0, 3000.0], dtype=np.float64)
_HEAD_SHADOW_FACTOR = 0.70
_MIN_FAR_EAR_RATIO = 0.08


def _head_far_ear_ratio(band, speed_of_sound=343.0):
    """Return far-ear pressure ratio at maximum lateral incidence."""
    band = max(0, min(len(_HEAD_BAND_FREQUENCIES) - 1, int(band)))
    frequency = float(_HEAD_BAND_FREQUENCIES[band])
    speed = max(float(speed_of_sound), 1.0e-6)
    ka = 2.0 * math.pi * frequency * _HEAD_RADIUS_M / speed
    ratio = 1.0 / math.sqrt(1.0 + (_HEAD_SHADOW_FACTOR * ka) ** 2)
    return max(_MIN_FAR_EAR_RATIO, min(1.0, ratio))


def _head_stereo_gains(lateral, band, speed_of_sound=343.0):
    """Return constant-power left/right ear gains for *lateral* incidence."""
    lateral = np.clip(lateral, -1.0, 1.0)
    far_ratio = _head_far_ear_ratio(band, speed_of_sound)
    far_pressure = 1.0 - (1.0 - far_ratio) * np.abs(lateral)
    left = np.where(lateral > 0.0, far_pressure, 1.0)
    right = np.where(lateral < 0.0, far_pressure, 1.0)
    norm = np.sqrt(left * left + right * right)
    return left / norm, right / norm


def _spatial_channel_response(
    direction, forward, right, up, channels, band, speed_of_sound=343.0
):
    """Return spherical-head stereo gains and per-ear delays.

    Surround layouts keep adjacent-speaker panning. Stereo output models the
    listener as a realistic adult human head: ears 17.5 cm apart receive the
    near ear first, with a Woodworth spherical-head interaural time difference
    and frequency-dependent far-ear shadow. Unlike hard left/right panning,
    low frequencies still reach both ears and the far ear is never silenced.
    """
    if channels > 2:
        return _surround_gains(direction, forward, right, up, channels, band), None

    lateral = _pan_for_direction(direction, right)
    left, right_gain = _head_stereo_gains(lateral, band, speed_of_sound)
    gains = np.array([float(left), float(right_gain)], dtype=np.float64)
    speed = max(float(speed_of_sound), 1.0e-6)
    # Woodworth-Schlosberg path difference around a spherical head:
    # ITD = (a / c) * (theta + sin(theta)), theta = asin(lateral).
    # It is signed; delay the far ear relative to the near ear.
    itd = (_HEAD_RADIUS_M / speed) * (math.asin(lateral) + lateral)
    delays = np.array([max(0.0, itd), max(0.0, -itd)], dtype=np.float64)
    return gains, delays


def _spatial_channel_responses(
    directions, forward, right, up, channels, band, speed_of_sound=343.0
):
    """Vectorized :func:`_spatial_channel_response` for panorama pixels."""
    directions = np.asarray(directions, dtype=np.float64)
    count = len(directions)
    if count == 0:
        return np.zeros((0, int(channels)), dtype=np.float64), None
    if channels > 2:
        return (
            _surround_gains_many(directions, forward, right, up, channels, band),
            None,
        )
    lengths = np.linalg.norm(directions, axis=1)
    valid = lengths > _EPSILON
    unit = np.zeros_like(directions)
    unit[valid] = directions[valid] / lengths[valid, None]
    right_vector = np.asarray(right, dtype=np.float64)
    lateral = np.where(valid, np.clip(unit @ right_vector, -1.0, 1.0), 0.0)
    left, right_gain = _head_stereo_gains(lateral, band, speed_of_sound)
    gains = np.stack((left, right_gain), axis=1)
    speed = max(float(speed_of_sound), 1.0e-6)
    itd = (_HEAD_RADIUS_M / speed) * (np.arcsin(lateral) + lateral)
    delays = np.stack((np.maximum(0.0, itd), np.maximum(0.0, -itd)), axis=1)
    return gains, delays


def _surround_gains_many(directions, forward, right, up, channels, band):
    """Vectorized equal-power adjacent-speaker panning for 5.1/7.1 arrays."""
    directions = np.asarray(directions, dtype=np.float64)
    count = len(directions)
    lengths = np.linalg.norm(directions, axis=1)
    valid = lengths > _EPSILON
    unit = np.empty_like(directions)
    if np.any(valid):
        unit[valid] = directions[valid] / lengths[valid, None]
    if np.any(~valid):
        forward_vector = np.asarray(forward, dtype=np.float64)
        forward_length = float(np.linalg.norm(forward_vector))
        if forward_length <= _EPSILON:
            forward_vector = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            forward_vector = forward_vector / forward_length
        unit[~valid] = forward_vector
    local_x = unit @ np.asarray(right, dtype=np.float64)
    local_y = unit @ np.asarray(forward, dtype=np.float64)
    azimuth = np.mod(np.arctan2(local_x, local_y), 2.0 * math.pi)
    if channels == 6:
        speaker_angles = ((-30.0, 0), (30.0, 1), (0.0, 2), (-110.0, 4), (110.0, 5))
        lfe_index = 3
    else:
        speaker_angles = (
            (-30.0, 0),
            (30.0, 1),
            (0.0, 2),
            (-90.0, 4),
            (90.0, 5),
            (-150.0, 6),
            (150.0, 7),
        )
        lfe_index = 3
    ordered = sorted(
        (math.radians(degrees) % (2.0 * math.pi), index)
        for degrees, index in speaker_angles
    )
    starts = np.array([angle for angle, _ in ordered], dtype=np.float64)
    first_indices = np.array([index for _, index in ordered], dtype=np.int64)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = starts[0] + 2.0 * math.pi
    spans = ends - starts
    interval = np.searchsorted(starts, azimuth, side="right") - 1
    interval[interval < 0] = len(starts) - 1
    offset = np.mod(azimuth - starts[interval], 2.0 * math.pi)
    fraction = np.clip(offset / np.maximum(spans[interval], _EPSILON), 0.0, 1.0)
    gains = np.zeros((count, int(channels)), dtype=np.float64)
    rows = np.arange(count, dtype=np.int64)
    first_speaker = first_indices[interval]
    second_speaker = first_indices[(interval + 1) % len(ordered)]
    gains[rows, first_speaker] = np.cos(fraction * math.pi * 0.5)
    gains[rows, second_speaker] = np.sin(fraction * math.pi * 0.5)
    empty = ~np.any(gains > 0.0, axis=1)
    if np.any(empty):
        gains[empty, 2] = 1.0
    if band == 0:
        gains[:, lfe_index] = 0.35 * np.max(gains, axis=1)
    return gains


def _add_impulse(
    impulse, delay, amplitude, pan, sample_rate, channel_gains=None, channel_delays=None
):
    if amplitude == 0.0 or delay < 0.0:
        return
    if channel_gains is None:
        angle = (max(-1.0, min(1.0, pan)) + 1.0) * math.pi / 4.0
        gains = (math.cos(angle), math.sin(angle))
        delays = (0.0, 0.0)
    else:
        gains = channel_gains
        delays = channel_delays
    if delays is None:
        delays = (0.0,) * len(gains)

    # Each ear can have its own arrival time. This is what makes the stereo
    # result spatial rather than merely two differently weighted copies.
    for channel, gain in enumerate(gains):
        if channel >= impulse.shape[1] or gain == 0.0:
            continue
        position = (delay + delays[channel]) * sample_rate
        index = int(math.floor(position))
        if index >= len(impulse):
            continue
        fraction = position - index
        for offset, weight in ((0, 1.0 - fraction), (1, fraction)):
            target = index + offset
            if target < len(impulse) and weight != 0.0:
                impulse[target, channel] += amplitude * weight * gain


# The diffuse-field energy ratio is capped so a pathological zero-absorption
# room cannot dominate normalised output.  The cap still leaves a very live
# tail: sqrt(12) is about +11 dB relative to a 1 m direct path per band.
_MAX_TAIL_RATIO = 12.0


def _tail_parameters(surfaces, bounds, band, enclosure_factor=1.0):
    """Return the band decay time constant and diffuse-field energy ratio.

    The old implementation tied the tail to the direct path's current
    amplitude.  That made an occluded direct path (or a distant listener)
    silence the whole room, which is unphysical: once the source and listener
    share an enclosed space the reverberant field is fed by reflections from
    every surface and does not disappear when the direct line is blocked.
    The diffuse-field ratio uses the classical room-acoustics result
    ``16*pi*(1-alpha)/(S*alpha)`` relative to a 1 m spherical direct path.
    It rises as absorption falls, instead of being bounded by a fixed 0.35
    factor.
    """
    if not surfaces or bounds is None:
        return None
    total_area = sum(surface.area for surface in surfaces)
    if total_area <= _EPSILON:
        return None
    absorption_energy = sum(
        surface.area * float(surface.absorption[band]) for surface in surfaces
    )
    dimensions = bounds[1] - bounds[0]
    volume = float(np.prod(dimensions)) if np.all(dimensions > 0.0) else 1.0
    volume = max(volume, 1.0)
    if absorption_energy <= 1.0e-8:
        t60 = 10.0
    else:
        # Sabine's formula, with a conservative clamp for open/non-room scenes.
        t60 = 0.161 * volume / absorption_energy
    t60 = max(0.05, min(10.0, t60))
    decay = t60 / math.log(1000.0)  # amplitude falls by 60 dB over T60
    average_absorption = max(
        0.0, min(1.0, absorption_energy / total_area)
    )
    if average_absorption <= 1.0e-4:
        tail_ratio = _MAX_TAIL_RATIO
    else:
        tail_ratio = (
            16.0
            * math.pi
            * (1.0 - average_absorption)
            / (total_area * average_absorption)
        )
    tail_ratio = max(0.0, min(_MAX_TAIL_RATIO, tail_ratio))
    enclosure_factor = max(0.0, min(1.0, float(enclosure_factor)))
    if enclosure_factor <= 0.0:
        return None
    tail_ratio *= enclosure_factor
    return decay, tail_ratio


def _make_tail(length, sample_rate, decay, mask, rng, noise=None):
    time = np.arange(length, dtype=np.float64) / sample_rate
    envelope = np.exp(-time / max(decay, 1.0e-4))
    envelope *= 1.0 - np.exp(-time / 0.002)
    if noise is None:
        noise = rng.standard_normal(length)
    spectrum = np.fft.rfft(noise)
    noise = np.fft.irfft(spectrum * mask, n=length)
    tail = noise * envelope
    energy = float(np.sum(tail * tail))
    if energy > 1.0e-12:
        tail /= math.sqrt(energy)
    return tail


def _tail_air_factor(settings, length, sample_rate, speed_of_sound, band):
    """Frequency-dependent attenuation accumulated along a diffuse-tail ray."""
    if not settings.air_absorption:
        return np.ones(length, dtype=np.float64)
    strength = float(getattr(settings, "air_absorption_strength", 1.0))
    distance = np.arange(length, dtype=np.float64) * (
        max(float(speed_of_sound), 1.0e-6) / float(sample_rate)
    )
    decibels = float(_AIR_ABSORPTION_DB_PER_M[band]) * strength * distance
    return np.power(10.0, -decibels / 20.0)


def _tail_field_signature(
    tails_specs,
    length,
    sample_rate,
    channels,
    seed,
    gain,
    speed_of_sound,
    settings,
):
    return (
        int(length),
        int(sample_rate),
        int(channels),
        int(seed),
        round(float(gain), 9),
        tuple(
            None
            if spec is None
            else (round(float(spec[0]), 9), round(float(spec[1]), 9))
            for spec in tails_specs
        ),
        round(float(speed_of_sound), 6),
        bool(getattr(settings, "air_absorption", True)),
        round(float(getattr(settings, "air_absorption_strength", 1.0)), 6),
    )


def _tail_fields(
    tails_specs,
    length,
    sample_rate,
    channels,
    seed,
    gain,
    speed_of_sound,
    settings,
    tail_cache=None,
    noise_factory=None,
    noise_id=None,
):
    """Build (or reuse) the final per-band/per-channel diffuse tails.

    Diffuse tails depend on room geometry, absorption, air settings and the
    source power, but not on the listener position or orientation.  Keeping
    them in the shared cache lets animated/moving listeners rebuild only the
    direct and reflected arrivals while preserving exact offline parity.
    """
    if not any(spec is not None for spec in tails_specs):
        return None
    signature = _tail_field_signature(
        tails_specs,
        length,
        sample_rate,
        channels,
        seed,
        gain,
        speed_of_sound,
        settings,
    )
    if noise_id is not None:
        signature = signature + (noise_id,)
    if tail_cache is not None:
        cached = tail_cache.get(signature)
        if cached is not None:
            return cached

    rng = np.random.default_rng(seed)
    masks = _band_masks(length, sample_rate)
    fields = [[None for _ in range(channels)] for _ in range(3)]
    for band in range(3):
        spec = tails_specs[band]
        if spec is None:
            continue
        decay, tail_ratio = spec
        air_envelope = _tail_air_factor(
            settings, length, sample_rate, speed_of_sound, band
        )
        tail_scale = gain * math.sqrt(
            max(0.0, tail_ratio) / max(1, channels)
        )
        for channel in range(channels):
            noise = None
            if noise_factory is not None:
                noise = noise_factory(
                    length,
                    sample_rate,
                    decay,
                    seed + band * 1009 + channel * 9176,
                )
            tail = _make_tail(
                length, sample_rate, decay, masks[band], rng, noise=noise
            )
            fields[band][channel] = tail * air_envelope * tail_scale
    if tail_cache is not None:
        if len(tail_cache) >= 16:
            tail_cache.clear()
        tail_cache[signature] = fields
    return fields


def _direct_band_amplitudes(obj, listener_position, surfaces, settings):
    """Return direct-path band coefficients shared by both audio renderers."""
    props = obj.blend_acoustics_emitter
    source_position = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    forward = _speaker_forward(obj)
    to_listener = listener_position - source_position
    distance = float(np.linalg.norm(to_listener))
    direction = to_listener / distance if distance > _EPSILON else forward
    directivity = _directivity(props, forward, direction)
    transmission = _direct_transmission(source_position, listener_position, surfaces)
    gain, distance_floor = _speaker_gain_and_distance_floor(props)
    denominator = max(distance, distance_floor, _EPSILON)
    return np.array(
        [
            gain
            * directivity
            * transmission
            * _air_factor(settings, distance, band)
            / denominator
            for band in range(3)
        ],
        dtype=np.float64,
    )


def _normalization_reference_peak(
    source_samples,
    obj,
    settings,
    surfaces=None,
    bounds=None,
    sample_rate=None,
    raytrace_cache=None,
    seed=17,
):
    """Return a listener-independent peak for output normalization.

    Normalizing the rendered waveform at the current listener position makes a
    single speaker sound equally loud at every distance: moving the listener
    changes the impulse, but the normalization gain changes by the same factor.
    Use a direct path at the speaker's reference distance instead.  The gain is
    then fixed for a source/speaker configuration and the physical 1/d
    attenuation remains audible in both WAV rendering and preview.

    In an enclosed room the diffuse field is part of the source's fixed room
    response too.  Image-source/Cycles/WAVE include the Sabine tail estimate;
    RAYTRACE instead estimates the headroom from its own echogram so a room
    without diffuse returns does not apply a tail normalization it never
    renders.  Both stay independent of where the listener is standing.
    """
    samples = np.asarray(source_samples, dtype=np.float64).reshape(-1)
    if samples.size == 0:
        return 0.0
    source_peak = float(np.max(np.abs(samples)))
    if source_peak <= 1.0e-12:
        return 0.0

    source_position = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    forward = _speaker_forward(obj)
    gain, distance_floor = _speaker_gain_and_distance_floor(
        obj.blend_acoustics_emitter
    )
    reference_position = source_position + forward * max(distance_floor, 1.0)
    # An empty surface list deliberately gives the reference an unobstructed
    # direct path.  Occlusion and reflections still affect the rendered level,
    # but must not make normalization change when the listener moves.
    amplitudes = _direct_band_amplitudes(obj, reference_position, (), settings)
    reference_peak = source_peak * float(np.max(amplitudes))

    if getattr(settings, "acoustic_backend", "IMAGE_SOURCE") == "RAYTRACE":
        if (
            getattr(settings, "diffuse_reverb", False)
            and surfaces
            and bounds is not None
        ):
            from .raytrace import reference_echogram_band_energies

            rate = sample_rate
            if rate is None:
                try:
                    rate = int(settings.sample_rate)
                except (AttributeError, TypeError, ValueError):
                    rate = 48000
            energies = reference_echogram_band_energies(
                obj,
                surfaces,
                bounds,
                settings,
                int(rate),
                _speed_of_sound(settings),
                seed=seed,
                cache=raytrace_cache,
            )
            if energies is not None:
                source_masks = _band_masks(len(samples), int(rate))
                source_bands = _split_bands(samples, source_masks)
                variance = 0.0
                for band in range(3):
                    source_rms = float(
                        np.sqrt(np.mean(source_bands[band] ** 2))
                    )
                    variance += source_rms * source_rms * max(
                        0.0, float(energies[band])
                    )
                # The echogram tail is noise-like; ~4x RMS is a conservative
                # peak estimate for headroom while staying listener independent.
                tail_peak = 4.0 * math.sqrt(max(0.0, variance))
                reference_peak = max(reference_peak, tail_peak)
        return reference_peak

    enclosure_factor = _enclosure_factor(
        source_position, reference_position, surfaces, bounds
    ) if surfaces and bounds is not None else 0.0
    if (
        getattr(settings, "diffuse_reverb", False)
        and surfaces
        and bounds is not None
        and enclosure_factor > 0.0
    ):
        rate = sample_rate
        if rate is None:
            try:
                rate = int(settings.sample_rate)
            except (AttributeError, TypeError, ValueError):
                rate = 48000
        tails_specs = [
            _tail_parameters(
                surfaces, bounds, band, enclosure_factor=enclosure_factor
            )
            for band in range(3)
        ]
        if any(spec is not None for spec in tails_specs):
            source_masks = _band_masks(len(samples), int(rate))
            source_bands = _split_bands(samples, source_masks)
            variance = 0.0
            for band in range(3):
                spec = tails_specs[band]
                if spec is None:
                    continue
                source_rms = float(
                    np.sqrt(np.mean(source_bands[band] * source_bands[band]))
                )
                variance += (source_rms * gain) ** 2 * max(0.0, spec[1])
            # The diffuse tail is noise-like; ~4x RMS is a conservative peak
            # estimate for headroom while staying listener independent.
            tail_peak = 4.0 * math.sqrt(max(0.0, variance))
            reference_peak = max(reference_peak, tail_peak)

    return reference_peak


def _path_band_amplitudes(obj, path, sequence, listener_position, surfaces, settings):
    """Return reflected-path band coefficients shared by both audio renderers."""
    props = obj.blend_acoustics_emitter
    source_position = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    forward = _speaker_forward(obj)
    gain, distance_floor = _speaker_gain_and_distance_floor(props)
    initial_direction = path.points[0] - source_position
    directivity = _directivity(props, forward, initial_direction)
    remaining_surfaces = [
        surface
        for index, surface in enumerate(surfaces)
        if index not in sequence and index not in path.edge_surfaces
    ]
    transmission = _direct_transmission(path.points[-1], listener_position, remaining_surfaces)
    if path.diffraction:
        source_distance = float(np.linalg.norm(path.points[0] - source_position))
        listener_distance = float(np.linalg.norm(listener_position - path.points[-1]))
        denominator = math.sqrt(
            max(source_distance * listener_distance, distance_floor * distance_floor, _EPSILON)
        )
    else:
        denominator = max(path.distance, distance_floor)
    return np.array(
        [
            gain
            * directivity
            * transmission
            * _air_factor(settings, path.distance, band)
            * float(path.reflection[band])
            / denominator
            for band in range(3)
        ],
        dtype=np.float64,
    )


def _speaker_impulse_response(
    obj,
    listener_position,
    listener_forward,
    listener_right,
    listener_up,
    surfaces,
    bounds,
    settings,
    sample_rate,
    output_length,
    speed_of_sound,
    seed,
    channels=None,
    noise_factory=None,
    tail_cache=None,
    noise_id=None,
    raytrace_cache=None,
    raytrace_rays=None,
    raytrace_bounces=None,
    force_image_source=False,
):
    """Build the same multichannel impulse response for WAV and preview rendering.

    The returned list contains one ``(frames, channels)`` impulse per frequency
    band. Keeping this calculation in one place prevents the preview's OpenAL
    voices from drifting away from the offline renderer's acoustics.
    """
    channels = audio_channel_count(settings) if channels is None else int(channels)
    if not force_image_source and getattr(settings, "acoustic_backend", "IMAGE_SOURCE") == "RAYTRACE":
        from .raytrace import raytrace_impulse_response

        return raytrace_impulse_response(
            obj,
            listener_position,
            listener_forward,
            listener_right,
            listener_up,
            surfaces,
            bounds,
            settings,
            sample_rate,
            output_length,
            speed_of_sound,
            seed,
            channels=channels,
            cache=raytrace_cache,
            ray_count=raytrace_rays,
            bounces=raytrace_bounces,
            noise_factory=noise_factory,
            tail_cache=tail_cache,
            noise_id=noise_id,
        )
    source_position = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    gain, _ = _speaker_gain_and_distance_floor(obj.blend_acoustics_emitter)
    enclosure_factor = _enclosure_factor(source_position, listener_position, surfaces, bounds)
    reverb_allowed = settings.diffuse_reverb and enclosure_factor > 0.0
    length = int(output_length)
    impulses = [np.zeros((length, channels), dtype=np.float64) for _ in range(3)]

    sequences = _reflection_sequences(
        len(surfaces), settings.max_reflections, settings.max_reflection_paths, seed=seed
    )
    paths = []
    for sequence in sequences:
        path = _evaluate_image_path(source_position, listener_position, sequence, surfaces)
        if path is not None:
            amplitudes = _path_band_amplitudes(
                obj, path, sequence, listener_position, surfaces, settings
            )
            paths.append((path, sequence, amplitudes))

    tail_specs = [None, None, None]
    if reverb_allowed:
        for band in range(3):
            tail_specs[band] = _tail_parameters(
                surfaces, bounds, band, enclosure_factor=enclosure_factor
            )
    tail_fields = _tail_fields(
        tail_specs,
        length,
        sample_rate,
        channels,
        seed,
        gain,
        speed_of_sound,
        settings,
        tail_cache=tail_cache,
        noise_factory=noise_factory,
        noise_id=noise_id,
    )
    direct_amplitudes = _direct_band_amplitudes(
        obj, listener_position, surfaces, settings
    )

    # A shadowed direct ray can still have a real wave arrival around a nearby
    # edge, even when some specular images also exist.  Add only localized
    # paths; never substitute a diffuse room tail for them, especially in an
    # open hallway or an open Blender world.
    if _segment_blocked(source_position, listener_position, surfaces):
        for path in _diffraction_paths(source_position, listener_position, surfaces):
            paths.append(
                (
                    path,
                    (),
                    _path_band_amplitudes(
                        obj, path, (), listener_position, surfaces, settings
                    ),
                )
            )

    for band in range(3):
        impulse = impulses[band]
        to_listener = listener_position - source_position
        distance = float(np.linalg.norm(to_listener))
        amplitude = direct_amplitudes[band]
        channel_gains, channel_delays = _spatial_channel_response(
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
            distance / speed_of_sound,
            amplitude,
            0.0,
            sample_rate,
            channel_gains=channel_gains,
            channel_delays=channel_delays,
        )

        for path, sequence, path_amplitudes in paths:
            arrival_direction = path.points[-1] - listener_position
            path_amplitude = path_amplitudes[band]
            path_channel_gains, path_channel_delays = _spatial_channel_response(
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
                path.distance / speed_of_sound,
                path_amplitude,
                0.0,
                sample_rate,
                channel_gains=path_channel_gains,
                channel_delays=path_channel_delays,
            )

        if tail_fields is not None:
            fields = tail_fields[band]
            for channel in range(channels):
                field = fields[channel]
                if field is not None:
                    impulse[:, channel] += field

    return impulses


def _render_speaker(
    obj,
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
    raytrace_cache=None,
    raytrace_rays=None,
    raytrace_bounces=None,
    force_image_source=False,
):
    impulses = _speaker_impulse_response(
        obj,
        listener_position,
        listener_forward,
        listener_right,
        listener_up,
        surfaces,
        bounds,
        settings,
        sample_rate,
        output_length,
        speed_of_sound,
        seed,
        raytrace_cache=raytrace_cache,
        raytrace_rays=raytrace_rays,
        raytrace_bounces=raytrace_bounces,
        force_image_source=force_image_source,
    )
    channels = audio_channel_count(settings)
    output = np.zeros((output_length, channels), dtype=np.float64)
    for band in range(3):
        for channel in range(channels):
            output[:, channel] += _fft_convolve(
                source_bands[band], impulses[band][:, channel], output_length
            )
    return output


def _write_wav(path, samples, sample_rate):
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as handle:
        handle.setnchannels(samples.shape[1])
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def render_scene(scene):
    """Render all enabled speakers in *scene* and return a result dictionary."""
    if not hasattr(scene, "blend_acoustics"):
        raise RuntimeError("Blend Acoustics is not registered")
    settings = scene.blend_acoustics
    sample_rate = int(settings.sample_rate)
    output_length = max(16, int(round(settings.duration * sample_rate)))
    speed_of_sound = _speed_of_sound(settings)
    backend = getattr(settings, "acoustic_backend", "IMAGE_SOURCE")

    surfaces, bounds = _scene_surfaces(scene, settings.max_surfaces)
    listener_position, listener_forward, listener_right, listener_up = _listener_frame(scene)
    speakers = [
        obj
        for obj in scene.objects
        if hasattr(obj, "blend_acoustics_emitter") and obj.blend_acoustics_emitter.enabled
    ]
    if not speakers:
        raise ValueError("Add and enable at least one acoustic speaker")
    speaker_seeds = _speaker_seed_map(scene)

    channels = audio_channel_count(settings)
    output = np.zeros((output_length, channels), dtype=np.float64)
    normalization_peak = 0.0
    warnings = []
    raytrace_cache = None
    for index, obj in enumerate(speakers):
        props = obj.blend_acoustics_emitter
        seed = speaker_seeds.get(obj.as_pointer(), 17 + index * 101)
        source, warning = _load_source(_speaker_source_sound(obj), sample_rate)
        if warning:
            warnings.append(warning)
        if len(source) == 0:
            source = _generated_signal(sample_rate)
        if settings.normalize:
            if backend == "RAYTRACE" and raytrace_cache is None:
                from .raytrace import RayTraceCache

                raytrace_cache = RayTraceCache()
            # Normalize from the full decoded source, matching preview's
            # reference calculation even when the output duration is shorter.
            normalization_peak += _normalization_reference_peak(
                source,
                obj,
                settings,
                surfaces=surfaces,
                bounds=bounds,
                sample_rate=sample_rate,
                raytrace_cache=raytrace_cache,
                seed=seed,
            )
        # Split the full source into bands before trimming, matching preview
        # band filtering for renders shorter than the source. Causal
        # convolution only needs the first output_length band samples.
        source_masks = _band_masks(len(source), sample_rate)
        source_bands = [
            band[:output_length]
            for band in _split_bands(source, source_masks)
        ]
        if backend == "RAYTRACE":
            if raytrace_cache is None:
                from .raytrace import RayTraceCache

                raytrace_cache = RayTraceCache()
            try:
                output += _render_speaker(
                    obj,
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
                    seed=seed,
                    raytrace_cache=raytrace_cache,
                    raytrace_rays=getattr(settings, "raytrace_rays", 256),
                    raytrace_bounces=getattr(settings, "raytrace_bounces", 4),
                )
            except Exception as exc:
                warnings.append(f"Ray-trace acoustic render failed: {exc}; using image source")
                output += _render_speaker(
                    obj,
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
                    seed=seed,
                    force_image_source=True,
                )
        elif backend == "WAVE":
            from .wave import render_wave_speaker

            try:
                output += render_wave_speaker(
                    obj,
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
                    seed=seed,
                    convolve_source=True,
                    max_cells=getattr(settings, "wave_max_cells", 65536),
                    # Offline WAVE retains the requested output duration.
                    max_seconds=output_length / float(sample_rate),
                )
            except Exception as exc:
                warnings.append(f"Wave acoustic render failed: {exc}; using image source")
                output += _render_speaker(
                    obj,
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
                    seed=seed,
                )
        elif backend == "CYCLES":
            from .cycles import render_cycles_speaker

            try:
                output += render_cycles_speaker(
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
                    seed=seed,
                )
            except Exception as exc:
                # Keep the add-on usable on Blender builds without a working
                # Cycles device or compositor, while making the fallback visible.
                warnings.append(f"Cycles acoustic render failed: {exc}; using image source")
                output += _render_speaker(
                    obj,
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
                    seed=seed,
                )
        else:
            output += _render_speaker(
                obj,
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
                seed=seed,
            )

    if settings.normalize and normalization_peak > 1.0e-12:
        # Use the same fixed reference as real-time preview.  Normalizing the
        # final waveform here would undo the listener's distance attenuation.
        output *= 0.95 / normalization_peak

    raw_path = settings.output_path.strip() or "//acoustic_render.wav"
    if not raw_path.lower().endswith(".wav"):
        # Never overwrite a selected source audio file or give WAV data an
        # audio-container extension that Blender's decoder may misinterpret.
        raw_path += ".wav"
        settings.output_path = raw_path
    path = os.path.abspath(bpy.path.abspath(raw_path))
    source_paths = _source_file_paths(
        [
            obj
            for obj in scene.objects
            if hasattr(obj, "blend_acoustics_emitter")
        ]
    )
    if os.path.normcase(os.path.realpath(path)) in source_paths:
        # A WAV source can have the same extension and path as the destination.
        # Choose a separate render name instead of replacing the source file.
        base, _ = os.path.splitext(raw_path)
        candidate_base = base + "_acoustic"
        raw_path = candidate_base + ".wav"
        counter = 2
        while os.path.normcase(
            os.path.realpath(os.path.abspath(bpy.path.abspath(raw_path)))
        ) in source_paths:
            raw_path = f"{candidate_base}_{counter}.wav"
            counter += 1
        settings.output_path = raw_path
        path = os.path.abspath(bpy.path.abspath(raw_path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _write_wav(path, output, sample_rate)

    # Playback uses aud.Sound.file(path) directly. Do not add the render to
    # bpy.data.sounds: Blender's Sound selector should continue to show the
    # user's source audio rather than the generated acoustic render.

    if getattr(settings, "show_sound_visualization", False):
        from .visualization import update_sound_visualization

        update_sound_visualization(scene)

    return {
        "path": path,
        "sample_rate": sample_rate,
        "channels": channels,
        "channel_layout": settings.channel_layout,
        "duration": settings.duration,
        "speakers": len(speakers),
        "surfaces": len(surfaces),
        "warnings": warnings,
    }

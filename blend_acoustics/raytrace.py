"""Independent BVH ray-traced acoustics with an echogram late field.

This module is an original geometric-acoustics implementation.  It does not use
Vercidium code, assets, binaries, or licensing.  A bounding-volume hierarchy
accelerates triangle intersection for direct occlusion, transmission, validated
image-source early reflections, and stochastic source rays.  Source rays are
cached independently of the listener; listener-only preview updates reuse those
rays and recompute only receiver-dependent paths and echogram bins.

The late field is an approximation, not a wave-equation solution.  Diffuse
returns are accumulated into frequency-band energy bins and converted to
band-limited noise.  Open worlds do not receive a diffuse tail: enclosure is
checked explicitly, while localized early/diffracted arrivals remain available.
"""

from __future__ import annotations

import hashlib
import math
import threading
from dataclasses import dataclass, field

import numpy as np

from .properties import audio_channel_count, effective_beam_angle
from .renderer import (
    _EPSILON,
    _MAX_TAIL_RATIO,
    _add_impulse,
    _air_factor,
    _band_masks,
    _bounded_reflection_request,
    _diffraction_paths,
    _directivity,
    _enclosure_factor,
    _evaluate_image_path,
    _fft_convolve,
    _reflect_point,
    _speaker_forward,
    _speaker_gain_and_distance_floor,
    _spatial_channel_response,
)


# Defensive limits keep malformed scenes or direct API calls from allocating
# unbounded BVH nodes, ray-trace state, or GPU buffers.  Normal settings stay
# well below these ceilings.
_MAX_BVH_TRIANGLES = 65536
_MAX_TRACE_RAYS = 8192
_MAX_TRACE_BOUNCES = 64
_MAX_TRANSMISSION_EVENTS = 128
_MAX_BEAM_POLYGON_VERTICES = 32
_BEAM_EPSILON = 1.0e-8


def _finite_vertices(value):
    try:
        vertices = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if vertices.shape != (3, 3) or not np.all(np.isfinite(vertices)):
        return None
    return vertices


def _finite_vector(value, size=3):
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if vector.shape != (size,) or not np.all(np.isfinite(vector)):
        return None
    return vector


def _render_uses_gpu(settings):
    return bool(getattr(settings, "realtime_gpu", False))


@dataclass
class BVHHit:
    """A nearest triangle hit, with distance measured in world units."""

    distance: float
    point: np.ndarray
    normal: np.ndarray
    index: int


@dataclass
class _BVHNode:
    minimum: np.ndarray
    maximum: np.ndarray
    left: int = -1
    right: int = -1
    indices: tuple[int, ...] = ()


@dataclass
class RayHitRecord:
    """One cached source-ray bounce.

    ``reflection`` is the amplitude coefficient after this bounce and
    ``surface_indices`` contains the path prefix used to suppress self-hits.
    All arrays are immutable snapshots suitable for the preview worker.
    """

    point: np.ndarray
    normal: np.ndarray
    surface_index: int
    travel_distance: float
    reflection: np.ndarray
    outgoing: np.ndarray
    surface_indices: tuple[int, ...]
    transmitted: bool = False
    # Cumulative expected energy multiplier for the selected Monte Carlo
    # branch.  It is band-dependent because absorption is frequency dependent.
    weight: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float64))
    # Whether this event took the diffuse-reflection branch.  Specular and
    # transmitted events remain available to subsequent bounces, but only
    # diffuse events are accumulated into the late echogram.
    diffuse: bool = False


@dataclass
class TracedRay:
    initial_direction: np.ndarray
    hits: tuple[RayHitRecord, ...]
    # Monte Carlo branch weights are vectors, not a single scalar: a ray can
    # have different expected energy in the low, mid, and high bands.
    weight: np.ndarray = field(default_factory=lambda: np.ones(3, dtype=np.float64))


def _triangle_distance(origin, direction, surface):
    """Return the positive ray/triangle distance, or ``None``.

    ``direction`` is normalized.  This is the standard Möller–Trumbore
    intersection, kept scalar to avoid allocating a temporary array for every
    candidate triangle in a BVH traversal.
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
    if abs(determinant) <= 1.0e-12:
        return None
    inverse = 1.0 / determinant
    sx, sy, sz = ox - ax, oy - ay, oz - az
    u = inverse * (sx * hx + sy * hy + sz * hz)
    if u < -1.0e-6 or u > 1.0 + 1.0e-6:
        return None
    qx = sy * e1z - sz * e1y
    qy = sz * e1x - sx * e1z
    qz = sx * e1y - sy * e1x
    v = inverse * (dx * qx + dy * qy + dz * qz)
    if v < -1.0e-6 or u + v > 1.0 + 1.0e-6:
        return None
    distance = inverse * (e2x * qx + e2y * qy + e2z * qz)
    # Keep the near-hit threshold much smaller than a millimetre.  A fixed
    # 0.1 mm advance in segment_transmission used to skip closely spaced
    # walls; intersection itself must remain precise enough to see them.
    if distance <= 1.0e-9:
        return None
    return float(distance)


def _node_entry(node, origin, direction, maximum):
    """Return the entry distance for a ray/AABB slab test."""
    near = 0.0
    far = float(maximum)
    for axis in range(3):
        component = float(direction[axis])
        if abs(component) <= 1.0e-12:
            if origin[axis] < node.minimum[axis] or origin[axis] > node.maximum[axis]:
                return None
            continue
        first = (float(node.minimum[axis]) - float(origin[axis])) / component
        second = (float(node.maximum[axis]) - float(origin[axis])) / component
        if first > second:
            first, second = second, first
        near = max(near, first)
        far = min(far, second)
        if far < near:
            return None
    return near


class RayTraceBVH:
    """A median-split bounding-volume hierarchy over acoustic triangles.

    Construction is iterative and geometry is sanitized first so non-finite
    vertices, degenerate triangles, or unusually large meshes cannot drive
    recursion depth or allocate unbounded node arrays.  Valid triangle indices
    always refer to the original ``surfaces`` tuple, keeping material lookups
    aligned even when a malformed triangle is skipped.
    """

    def __init__(self, surfaces, leaf_size=4):
        self.surfaces = tuple(surfaces)
        try:
            self.leaf_size = max(1, min(64, int(leaf_size)))
        except (TypeError, ValueError, OverflowError):
            self.leaf_size = 4
        self.nodes = []
        self._gpu_payload = None
        self._valid_indices = ()
        valid = []
        for index, surface in enumerate(self.surfaces):
            vertices = _finite_vertices(getattr(surface, "vertices", None))
            normal = _finite_vector(getattr(surface, "normal", None))
            if vertices is None or normal is None:
                continue
            if float(np.linalg.norm(normal)) <= 1.0e-12:
                continue
            cross = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
            if not np.all(np.isfinite(cross)):
                continue
            if float(np.linalg.norm(cross)) <= 1.0e-12:
                continue
            try:
                absorption = np.asarray(surface.absorption, dtype=np.float64)
            except (AttributeError, TypeError, ValueError):
                continue
            if absorption.shape != (3,) or not np.all(np.isfinite(absorption)):
                continue
            coefficients = []
            for name in ("scattering", "transmission"):
                try:
                    value = float(getattr(surface, name))
                except (AttributeError, TypeError, ValueError):
                    value = float("nan")
                if not math.isfinite(value):
                    break
                coefficients.append(value)
            if len(coefficients) != 2:
                continue
            valid.append(index)
            if len(valid) >= _MAX_BVH_TRIANGLES:
                break
        self._valid_indices = tuple(valid)
        if valid:
            self._build(self._valid_indices)

    def _new_node(self, indices):
        points = np.concatenate(
            [
                np.asarray(self.surfaces[index].vertices, dtype=np.float64)
                for index in indices
            ],
            axis=0,
        )
        minimum = points.min(axis=0)
        maximum = points.max(axis=0)
        node_index = len(self.nodes)
        self.nodes.append(_BVHNode(minimum, maximum))
        return node_index

    def _build(self, indices):
        root = self._new_node(indices)
        stack = [(root, tuple(indices))]
        while stack:
            node_index, group = stack.pop()
            if len(group) <= self.leaf_size:
                self.nodes[node_index].indices = tuple(group)
                continue
            node = self.nodes[node_index]
            extent = node.maximum - node.minimum
            axis = int(np.argmax(extent)) if extent.size else 0
            ordered = sorted(
                group,
                key=lambda index: float(
                    np.mean(
                        np.asarray(
                            self.surfaces[index].vertices, dtype=np.float64
                        )[:, axis]
                    )
                ),
            )
            middle = len(ordered) // 2
            if middle <= 0 or middle >= len(ordered):
                self.nodes[node_index].indices = tuple(group)
                continue
            left_group = tuple(ordered[:middle])
            right_group = tuple(ordered[middle:])
            left_index = self._new_node(left_group)
            right_index = self._new_node(right_group)
            self.nodes[node_index].left = left_index
            self.nodes[node_index].right = right_index
            # Process left first without Python recursion.
            stack.append((right_index, right_group))
            stack.append((left_index, left_group))

    def gpu_triangles(self, max_triangles=4096):
        """Return a triangle payload for the GPU broad-phase, or None.

        Invalid or over-limit triangles stay degenerate so the GPU batch never
        returns a surface index that the sanitized CPU BVH would skip.
        """
        if self._gpu_payload is not None:
            return self._gpu_payload
        if (
            not self._valid_indices
            or len(self.surfaces) > max_triangles
            or max_triangles <= 0
        ):
            return None
        triangles = np.zeros((len(self.surfaces), 3, 3), dtype=np.float64)
        for index in self._valid_indices:
            triangles[index] = np.asarray(
                self.surfaces[index].vertices, dtype=np.float64
            )
        self._gpu_payload = triangles
        return triangles

    def ray_cast(self, origin, direction, max_distance=None, ignore=()):
        """Return the nearest hit within ``max_distance`` world units."""
        if not self.nodes:
            return None
        try:
            origin = np.asarray(origin, dtype=np.float64)
            direction = np.asarray(direction, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return None
        if origin.shape != (3,) or direction.shape != (3,):
            return None
        if not (np.all(np.isfinite(origin)) and np.all(np.isfinite(direction))):
            return None
        length = float(np.linalg.norm(direction))
        if length <= _EPSILON or not math.isfinite(length):
            return None
        direction = direction / length
        if max_distance is None:
            maximum = float("inf")
        else:
            try:
                maximum = float(max_distance)
            except (TypeError, ValueError, OverflowError):
                return None
            if math.isnan(maximum):
                return None
        if maximum <= 1.0e-9:
            return None
        try:
            ignored = set(int(index) for index in ignore)
        except (TypeError, ValueError, OverflowError):
            ignored = set()
        best = maximum
        best_index = None
        stack = [(0, 0.0)]
        while stack:
            node_index, entry = stack.pop()
            if entry > best:
                continue
            node = self.nodes[node_index]
            if node.left < 0:
                for index in node.indices:
                    if index in ignored:
                        continue
                    distance = _triangle_distance(
                        origin, direction, self.surfaces[index]
                    )
                    if (
                        distance is not None
                        and distance > 1.0e-9
                        and distance < best - 1.0e-10
                    ):
                        best = distance
                        best_index = index
                continue

            child_entries = []
            for child in (node.left, node.right):
                child_entry = _node_entry(
                    self.nodes[child], origin, direction, best
                )
                if child_entry is not None and child_entry <= best:
                    child_entries.append((child_entry, child))
            # Push the far child first so the near child is visited first.
            # Keep the original entry distances: recomputing them after a nearer
            # hit can incorrectly turn a rejected node into entry zero.
            for entry, child in sorted(child_entries, reverse=True):
                stack.append((child, entry))

        if best_index is None:
            return None
        surface = self.surfaces[best_index]
        normal = _finite_vector(getattr(surface, "normal", None))
        if normal is None:
            normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return BVHHit(
            best,
            origin + direction * best,
            normal.copy(),
            best_index,
        )

    def segment_transmission(self, start, end, max_transmissions=32, ignore=()):
        """Trace a segment through transmissive surfaces.

        Returns ``(amplitude, hits)``.  An opaque surface, or exceeding the
        transmission-event limit, returns zero amplitude.  The hit list is
        useful to callers that need to diagnose occlusion without repeating the
        BVH traversal.
        """
        try:
            start = np.asarray(start, dtype=np.float64)
            end = np.asarray(end, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return 0.0, []
        if start.shape != (3,) or end.shape != (3,):
            return 0.0, []
        if not (np.all(np.isfinite(start)) and np.all(np.isfinite(end))):
            return 0.0, []
        segment = end - start
        length = float(np.linalg.norm(segment))
        if not math.isfinite(length):
            return 0.0, []
        if length <= _EPSILON:
            return 1.0, []
        direction = segment / length
        current = start.copy()
        remaining = length
        try:
            ignored = set(int(index) for index in ignore)
        except (TypeError, ValueError, OverflowError):
            ignored = set()
        transmission = 1.0
        hits = []
        try:
            maximum_events = max(
                0,
                min(_MAX_TRANSMISSION_EVENTS, int(max_transmissions)),
            )
        except (TypeError, ValueError, OverflowError):
            maximum_events = 32

        for event in range(maximum_events + 1):
            hit = self.ray_cast(
                current,
                direction,
                max_distance=max(0.0, remaining),
                ignore=ignored,
            )
            if hit is None:
                return transmission, hits
            hits.append(hit)
            if event >= maximum_events:
                return 0.0, hits
            surface = self.surfaces[hit.index]
            transmission *= math.sqrt(
                max(0.0, min(1.0, float(surface.transmission)))
            )
            if transmission <= 1.0e-8:
                return 0.0, hits
            ignored.add(hit.index)
            # Restart at the exact hit point and suppress only that triangle.
            # Advancing by an arbitrary epsilon can jump over a second wall
            # only 0.05 mm away.  The ignored triangle cannot be hit again on
            # this straight segment, so no artificial advance is necessary.
            current = hit.point.copy()
            remaining -= hit.distance
            if remaining <= 1.0e-9:
                return transmission, hits
        return 0.0, hits


@dataclass(frozen=True)
class _BeamNode:
    """One listener-independent convex reflection solution.

    ``apex`` is the image source after reflecting across ``sequence`` and
    ``polygon`` is the convex patch on the final surface clipped by the parent
    beam.  ``planes`` are normalized side-plane normals bounding the outgoing
    cone from ``apex`` through that patch.
    """

    apex: np.ndarray
    sequence: tuple[int, ...]
    polygon: np.ndarray
    planes: tuple[np.ndarray, ...]


def _clean_beam_polygon(points):
    if len(points) < 3:
        return None
    cleaned = []
    for point in points:
        point = np.asarray(point, dtype=np.float64)
        if not np.all(np.isfinite(point)):
            return None
        if not cleaned or float(np.linalg.norm(point - cleaned[-1])) > 1.0e-7:
            cleaned.append(point)
    if len(cleaned) > 1 and float(np.linalg.norm(cleaned[0] - cleaned[-1])) <= 1.0e-7:
        cleaned.pop()
    if len(cleaned) < 3:
        return None
    # Remove nearly collinear intermediate vertices produced by clipping.
    simplified = []
    count = len(cleaned)
    for index in range(count):
        previous = cleaned[(index - 1) % count]
        current = cleaned[index]
        following = cleaned[(index + 1) % count]
        first = current - previous
        second = following - current
        cross = np.cross(first, second)
        scale = max(
            float(np.linalg.norm(first) * np.linalg.norm(second)), 1.0e-12
        )
        if float(np.linalg.norm(cross)) <= 1.0e-8 * scale:
            cosine = float(np.dot(first, second)) / scale
            if cosine >= 0.0:
                continue
        simplified.append(current)
    if len(simplified) < 3 or len(simplified) > _MAX_BEAM_POLYGON_VERTICES:
        return None
    polygon = np.asarray(simplified, dtype=np.float64)
    # Triangle-fan area magnitude rejects collapsed or wrap-around polygons.
    area = 0.0
    origin = polygon[0]
    for index in range(1, len(polygon) - 1):
        area += float(
            np.linalg.norm(
                np.cross(
                    polygon[index] - origin,
                    polygon[index + 1] - origin,
                )
            )
        )
    if not math.isfinite(area) or area <= 1.0e-12:
        return None
    return polygon


def _beam_planes(apex, polygon):
    """Build inward side-plane normals for a convex beam cone."""
    apex = np.asarray(apex, dtype=np.float64)
    polygon = np.asarray(polygon, dtype=np.float64)
    if not (np.all(np.isfinite(apex)) and np.all(np.isfinite(polygon))):
        return None
    centroid = polygon.mean(axis=0)
    if float(np.linalg.norm(centroid - apex)) <= 1.0e-9:
        return None
    planes = []
    count = len(polygon)
    for index in range(count):
        start = polygon[index]
        end = polygon[(index + 1) % count]
        normal = np.cross(start - apex, end - apex)
        length = float(np.linalg.norm(normal))
        if length <= 1.0e-12:
            return None
        normal = normal / length
        if float(np.dot(normal, centroid - apex)) < 0.0:
            normal = -normal
        if float(np.dot(normal, centroid - apex)) <= 1.0e-10:
            return None
        if any(float(np.dot(normal, existing)) >= 1.0 - 1.0e-10 for existing in planes):
            continue
        planes.append(normal)
    if not planes:
        return None
    return tuple(planes)


def _clip_polygon_to_beam(points, apex, planes):
    """Clip a convex polygon to the half-spaces n . (p - apex) >= 0."""
    output = [np.asarray(point, dtype=np.float64) for point in points]
    if len(output) < 3:
        return None
    for normal in planes:
        if len(output) < 3:
            return None
        clipped = []
        previous = output[-1]
        previous_distance = float(np.dot(normal, previous - apex))
        previous_inside = previous_distance >= -_BEAM_EPSILON
        for current in output:
            current_distance = float(np.dot(normal, current - apex))
            current_inside = current_distance >= -_BEAM_EPSILON
            if current_inside != previous_inside:
                denominator = previous_distance - current_distance
                if abs(denominator) > 1.0e-15:
                    fraction = previous_distance / denominator
                    fraction = max(0.0, min(1.0, fraction))
                    clipped.append(previous + fraction * (current - previous))
            if current_inside:
                clipped.append(current)
            previous = current
            previous_distance = current_distance
            previous_inside = current_inside
        output = clipped
    return _clean_beam_polygon(output)


def _point_in_beam(apex, planes, point):
    offset = np.asarray(point, dtype=np.float64) - np.asarray(apex, dtype=np.float64)
    if not np.all(np.isfinite(offset)):
        return False
    tolerance = 1.0e-7 * max(1.0, float(np.linalg.norm(offset)))
    for normal in planes:
        if float(np.dot(normal, offset)) < -tolerance:
            return False
    return True


def _surface_reflects_energy(surface):
    try:
        absorption = np.asarray(surface.absorption, dtype=np.float64)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return False
    if absorption.shape != (3,) or not np.all(np.isfinite(absorption)):
        return False
    try:
        transmission = float(surface.transmission)
        scattering = float(surface.scattering)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return False
    if not (math.isfinite(transmission) and math.isfinite(scattering)):
        return False
    energy = np.clip(1.0 - absorption - transmission, 0.0, 1.0)
    return bool(np.any(energy > 0.0))


def _trace_reflection_beams(
    source,
    surfaces,
    bvh,
    max_depth,
    max_paths,
    seed=17,
):
    """Trace a bounded tree of convex reflection beams from ``source``.

    This is an original beam-clipped image-source solver.  Unlike sampling a
    fixed list of surface sequences, each child polygon is clipped to the
    parent beam cone, so the cached tree contains only geometrically reachable
    reflection branches.  Listener updates can reuse the tree and validate
    only beams that contain the new receiver.
    """
    surface_count, max_depth, max_paths = _bounded_reflection_request(
        len(surfaces), max_depth, max_paths
    )
    if surface_count == 0 or max_depth <= 0 or max_paths <= 0:
        return ()
    # Use the sanitized BVH index list when available so non-finite or
    # degenerate triangles never enter a reflection sequence.
    valid_indices = tuple(
        int(index)
        for index in getattr(bvh, "_valid_indices", ())
        if 0 <= int(index) < surface_count
        and _surface_reflects_energy(surfaces[int(index)])
    )
    if not valid_indices:
        return ()
    source = np.asarray(source, dtype=np.float64)
    if not np.all(np.isfinite(source)):
        return ()

    rng = np.random.default_rng(int(seed))
    root_candidates = list(valid_indices)
    if len(root_candidates) > max_paths:
        chosen = rng.choice(len(root_candidates), max_paths, replace=False)
        root_candidates = [root_candidates[int(index)] for index in chosen]

    nodes = []
    frontier = []
    for index in root_candidates:
        if len(nodes) >= max_paths:
            break
        surface = surfaces[index]
        polygon = _clean_beam_polygon(surface.vertices)
        if polygon is None:
            continue
        apex = _reflect_point(source, surface)
        planes = _beam_planes(apex, polygon)
        if planes is None:
            continue
        node = _BeamNode(
            np.asarray(apex, dtype=np.float64),
            (index,),
            polygon,
            planes,
        )
        nodes.append(node)
        frontier.append(node)

    depth = 1
    while frontier and depth < max_depth and len(nodes) < max_paths:
        next_frontier = []
        for parent in frontier:
            if len(nodes) >= max_paths:
                break
            last_surface = surfaces[parent.sequence[-1]]
            last_plane_offset = float(
                np.dot(last_surface.normal, last_surface.vertices[0])
            )
            parent_side = float(
                np.dot(last_surface.normal, parent.apex)
            ) - last_plane_offset
            for index in valid_indices:
                if len(nodes) >= max_paths:
                    break
                if index == parent.sequence[-1]:
                    continue
                surface = surfaces[index]
                # A coplanar adjacent triangle is the same acoustic plane; a
                # zero-length double reflection on it is degenerate.
                if (
                    abs(float(np.dot(last_surface.normal, surface.normal)))
                    >= 1.0 - 1.0e-6
                    and abs(
                        float(
                            np.dot(
                                last_surface.normal,
                                surface.vertices[0] - last_surface.vertices[0],
                            )
                        )
                    )
                    <= 1.0e-5
                ):
                    continue
                polygon = _clip_polygon_to_beam(
                    surface.vertices, parent.apex, parent.planes
                )
                if polygon is None:
                    continue
                # The next reflection must lie on the physical outgoing side
                # of the previous mirror plane, opposite the image source.
                distances = (
                    polygon @ last_surface.normal
                ) - last_plane_offset
                tolerance = 1.0e-6
                if parent_side > 0.0:
                    if float(np.max(distances)) > tolerance:
                        continue
                elif parent_side < 0.0:
                    if float(np.min(distances)) < -tolerance:
                        continue
                else:
                    continue
                apex = _reflect_point(parent.apex, surface)
                if not np.all(np.isfinite(apex)):
                    continue
                planes = _beam_planes(apex, polygon)
                if planes is None:
                    continue
                node = _BeamNode(
                    np.asarray(apex, dtype=np.float64),
                    parent.sequence + (index,),
                    polygon,
                    planes,
                )
                nodes.append(node)
                next_frontier.append(node)
        frontier = next_frontier
        depth += 1
    return tuple(nodes)


def _reflection_tree_for(
    cache,
    obj,
    surfaces,
    bvh,
    settings,
    seed=17,
):
    max_depth = getattr(settings, "max_reflections", 2)
    max_paths = getattr(settings, "max_reflection_paths", 512)
    if max_depth <= 0 or max_paths <= 0 or not surfaces:
        return ()
    if cache is None:
        source = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
        return _trace_reflection_beams(
            source, surfaces, bvh, max_depth, max_paths, seed
        )
    return cache.get_reflections(
        obj, surfaces, max_depth, max_paths, seed=seed, bvh=bvh
    )


def _random_unit(rng):
    z = float(rng.uniform(-1.0, 1.0))
    phi = float(rng.uniform(0.0, 2.0 * math.pi))
    radius = math.sqrt(max(0.0, 1.0 - z * z))
    return np.array([radius * math.cos(phi), radius * math.sin(phi), z])


def _sample_directions(obj, count, rng):
    """Sample a full sphere or the speaker's cone with uniform solid angle."""
    props = obj.blend_acoustics_emitter
    forward = _speaker_forward(obj)
    full_angle = float(effective_beam_angle(props))
    if full_angle >= 2.0 * math.pi - 1.0e-6:
        return [_random_unit(rng) for _ in range(count)]

    outer = max(0.5 * full_angle, 1.0e-5)
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(forward, helper))) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, helper)
    right /= max(float(np.linalg.norm(right)), _EPSILON)
    up = np.cross(right, forward)
    up /= max(float(np.linalg.norm(up)), _EPSILON)
    cosine_min = math.cos(min(math.pi, outer))
    directions = []
    for _ in range(count):
        cosine = float(rng.uniform(cosine_min, 1.0))
        sine = math.sqrt(max(0.0, 1.0 - cosine * cosine))
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        direction = (
            forward * cosine
            + (right * math.cos(phi) + up * math.sin(phi)) * sine
        )
        direction /= max(float(np.linalg.norm(direction)), _EPSILON)
        directions.append(direction)
    return directions


def _batch_ray_cast(bvh, states, active_indices, max_distance, gpu_triangles):
    """Cast one bounce step for active rays, batching GPU work when possible."""
    count = len(active_indices)
    origins = np.empty((count, 3), dtype=np.float64)
    directions = np.empty((count, 3), dtype=np.float64)
    maximum = np.empty(count, dtype=np.float64)
    ignored = np.full(count, -1, dtype=np.int64)
    for position, state_index in enumerate(active_indices):
        state = states[state_index]
        origins[position] = state["current"]
        directions[position] = state["direction"]
        maximum[position] = max(0.0, max_distance - state["travelled"])
        if state["ignored"] is not None:
            ignored[position] = int(state["ignored"])
    results = [None] * count
    if gpu_triangles is not None:
        try:
            from .gpu_accel import ray_cast_batch

            gpu_result = ray_cast_batch(
                origins, directions, maximum, ignored, gpu_triangles
            )
        except Exception:
            gpu_result = None
        if gpu_result is not None:
            distances, indices = gpu_result
            for position in range(count):
                index = int(indices[position])
                if index < 0 or index >= len(bvh.surfaces):
                    continue
                if index == int(ignored[position]):
                    continue
                surface = bvh.surfaces[index]
                # Refine the float32 GPU broad-phase result in float64 with the
                # same Möller–Trumbore test used by the CPU traversal.
                distance = _triangle_distance(
                    origins[position], directions[position], surface
                )
                if (
                    distance is None
                    or distance <= 1.0e-9
                    or distance >= maximum[position] - 1.0e-10
                ):
                    continue
                normal = _finite_vector(getattr(surface, "normal", None))
                if normal is None:
                    normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                results[position] = BVHHit(
                    distance,
                    origins[position] + directions[position] * distance,
                    normal.copy(),
                    index,
                )
        # A GPU broad-phase miss or an unresolved refinement must not turn a
        # valid CPU hit into an empty ray.  Cast every unresolved entry through
        # the exact CPU BVH path before returning the batch.
        for position, state_index in enumerate(active_indices):
            if results[position] is not None:
                continue
            state = states[state_index]
            ignore = (
                (state["ignored"],) if state["ignored"] is not None else ()
            )
            results[position] = bvh.ray_cast(
                state["current"],
                state["direction"],
                max_distance=maximum[position],
                ignore=ignore,
            )
        return results
    for position, state_index in enumerate(active_indices):
        state = states[state_index]
        ignore = (
            (state["ignored"],) if state["ignored"] is not None else ()
        )
        results[position] = bvh.ray_cast(
            state["current"],
            state["direction"],
            max_distance=maximum[position],
            ignore=ignore,
        )
    return results


def _trace_source_rays(
    bvh, obj, ray_count, bounces, max_distance, seed, use_gpu=True
):
    """Trace bounded Monte Carlo reflection/transmission source rays.

    Each surface event chooses reflection, transmission, or absorption.  The
    selected branch carries an energy weight divided by its choice probability;
    this keeps the expected band energy proportional to the material
    coefficients without spawning an exponential tree of rays.  Diffuse
    reflection direction sampling is also probabilistic, while specular and
    transmitted branches continue to later bounces.

    Rays advance in lockstep per bounce so each step can be submitted as one
    GPU compute batch when Blender's main-thread GPU context is available.  The
    CPU BVH path uses the same per-step loop and random stream, so results are
    deterministic whether or not GPU acceleration succeeds.
    """
    try:
        ray_count = int(ray_count)
        bounces = int(bounces)
    except (TypeError, ValueError, OverflowError):
        return []
    ray_count = max(0, min(_MAX_TRACE_RAYS, ray_count))
    bounces = max(0, min(_MAX_TRACE_BOUNCES, bounces))
    if not bvh.surfaces or bounces <= 0 or ray_count <= 0:
        return []
    try:
        max_distance = float(max_distance)
    except (TypeError, ValueError, OverflowError):
        return []
    if not math.isfinite(max_distance) or max_distance <= 1.0e-9:
        return []
    rng = np.random.default_rng(int(seed))
    source = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    if source.shape != (3,) or not np.all(np.isfinite(source)):
        return []
    directions = _sample_directions(obj, ray_count, rng)
    states = [
        {
            "initial": direction.copy(),
            "current": source.copy(),
            "direction": direction.copy(),
            "travelled": 0.0,
            "weight": np.ones(3, dtype=np.float64),
            "ignored": None,
            "hits": [],
            "surface_indices": [],
            "active": True,
        }
        for direction in directions
    ]
    gpu_triangles = bvh.gpu_triangles() if use_gpu else None
    for _ in range(bounces):
        active_indices = [
            index
            for index, state in enumerate(states)
            if state["active"] and max_distance - state["travelled"] > 1.0e-9
        ]
        if not active_indices:
            break
        hits = _batch_ray_cast(
            bvh, states, active_indices, max_distance, gpu_triangles
        )
        for state_index, hit in zip(active_indices, hits):
            state = states[state_index]
            if hit is None:
                state["active"] = False
                continue
            travelled = state["travelled"] + hit.distance
            direction = state["direction"]
            weight = state["weight"]
            surface = bvh.surfaces[hit.index]
            transmission_energy = float(
                np.clip(surface.transmission, 0.0, 1.0)
            )
            reflection_energy = np.clip(
                1.0 - surface.absorption - transmission_energy, 0.0, 1.0
            )
            mean_reflection = float(np.mean(reflection_energy))
            # Usually absorption + reflection + transmission == 1.  Normalize
            # defensively if a caller supplies coefficients outside that range.
            total = mean_reflection + transmission_energy
            if total > 1.0:
                probability_reflection = mean_reflection / total
                probability_transmission = transmission_energy / total
            else:
                probability_reflection = mean_reflection
                probability_transmission = transmission_energy
            choice = float(rng.uniform(0.0, 1.0))
            transmitted = False
            diffuse = False
            if choice < probability_reflection:
                # Reflection branch.  The weight is an energy estimator; the
                # later echogram squares the geometric amplitude separately.
                weight = weight * reflection_energy / max(
                    probability_reflection, _EPSILON
                )
                normal = hit.normal.copy()
                if float(np.dot(direction, normal)) > 0.0:
                    normal = -normal
                outgoing = direction - 2.0 * float(np.dot(direction, normal)) * normal
                scattering = float(np.clip(surface.scattering, 0.0, 1.0))
                if scattering > 0.0 and float(rng.uniform()) < scattering:
                    # Sample the outgoing hemisphere, never the wall's interior.
                    outgoing = _random_unit(rng)
                    if float(np.dot(outgoing, normal)) < 0.0:
                        outgoing = -outgoing
                    diffuse = True
                outgoing /= max(float(np.linalg.norm(outgoing)), _EPSILON)
            elif choice < probability_reflection + probability_transmission:
                # Transmission branch: continue through the surface.  A later
                # wall can still produce a diffuse return, so fully transmissive
                # geometry is not incorrectly treated as a dead end.
                weight = weight * (
                    transmission_energy / max(probability_transmission, _EPSILON)
                )
                outgoing = direction.copy()
                transmitted = True
            else:
                # The remaining probability is absorption; this branch ends.
                state["active"] = False
                continue

            state["surface_indices"].append(hit.index)
            # Suppress only the immediately preceding triangle.  A ray may hit
            # the same wall again after another bounce (parallel walls are the
            # simplest example), so retaining every previous index is wrong.
            state["ignored"] = hit.index
            state["hits"].append(
                RayHitRecord(
                    point=hit.point.copy(),
                    normal=hit.normal.copy(),
                    surface_index=hit.index,
                    travel_distance=travelled,
                    reflection=np.sqrt(np.maximum(weight, 0.0)),
                    outgoing=outgoing.copy(),
                    surface_indices=tuple(state["surface_indices"]),
                    transmitted=transmitted,
                    weight=weight.copy(),
                    diffuse=diffuse,
                )
            )
            # A tiny numerical offset avoids self-intersection without the old
            # 0.1 mm jump that could skip a nearby second wall.
            state["current"] = hit.point + outgoing * 1.0e-9
            state["travelled"] = travelled + 1.0e-9
            state["direction"] = outgoing
            state["weight"] = weight

    return [
        TracedRay(
            state["initial"].copy(),
            tuple(state["hits"]),
            state["weight"].copy(),
        )
        for state in states
    ]


def _world_signature(surfaces):
    """Hash geometry and materials without byte-stream shape aliases."""
    digest = hashlib.blake2b(digest_size=16)
    surface_list = tuple(surfaces)
    digest.update(b"blend-acoustics-world-v2\0")
    digest.update(len(surface_list).to_bytes(8, "little", signed=False))
    for surface in surface_list:
        for value in (
            getattr(surface, "vertices", None),
            getattr(surface, "normal", None),
            getattr(surface, "absorption", None),
            np.array(
                [
                    getattr(surface, "area", 0.0),
                    getattr(surface, "scattering", 0.0),
                    getattr(surface, "transmission", 0.0),
                ]
            ),
        ):
            try:
                array = np.ascontiguousarray(value, dtype=np.float64)
            except (TypeError, ValueError, OverflowError):
                data = repr(value).encode("utf-8", "replace")
                digest.update(b"repr\0")
                digest.update(len(data).to_bytes(8, "little", signed=False))
                digest.update(data)
            else:
                # Include shape and a delimiter: reshaping the same float bytes
                # must not produce the same world signature.
                digest.update(b"array\0")
                digest.update(repr(array.shape).encode("ascii"))
                digest.update(b"\0")
                data = array.tobytes()
                digest.update(len(data).to_bytes(8, "little", signed=False))
                digest.update(data)
    return digest.digest()


def _emitter_key(obj):
    props = obj.blend_acoustics_emitter
    # Do not quantize small emitter edits into the same cache key.  A listener
    # move is intentionally absent; a sub-micron source move is not.
    matrix = tuple(float(value) for row in obj.matrix_world for value in row)
    forward = tuple(float(value) for value in _speaker_forward(obj))
    names = (
        "mode",
        "power_db",
        "beam_angle",
        "blend",
        "area_shape",
        "area_size",
        "area_size_y",
        "divergence",
    )
    return (
        matrix,
        forward,
        tuple((name, getattr(props, name)) for name in names),
    )


class RayTraceCache:
    """Thread-safe BVH and source-ray cache for offline/preview snapshots.

    Expensive BVH, ray, and beam construction happens outside the lock.  A
    Blender timer must never wait for a worker's multi-second ray trace just to
    read the cache; dictionary lookups and publication remain locked.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._world_signature = None
        self._world = None
        self._world_valid = False
        # Publication order, not dictionary order, protects against a slow
        # builder overwriting a newer world while it was tracing.
        self._world_epoch = 0
        # Only the currently published world has a generation.  An in-flight
        # older world therefore cannot publish rays into a newer generation.
        self._world_generations = {}
        self._rays = {}
        self._reflections = {}

    @staticmethod
    def _signature(surfaces):
        try:
            return _world_signature(surfaces)
        except Exception:
            return None

    def get_world(self, surfaces):
        surface_list = tuple(surfaces)
        signature = self._signature(surface_list)
        with self._lock:
            if self._world_valid and signature == self._world_signature:
                return self._world
            epoch = self._world_epoch

        valid = True
        try:
            world = RayTraceBVH(surface_list)
        except Exception:
            # A malformed or memory-heavy scene must not poison the cache with
            # a half-built hierarchy.  Keep the signature unset so a later call
            # retries a repaired scene.
            valid = False
            try:
                world = RayTraceBVH(())
            except Exception:
                world = object.__new__(RayTraceBVH)
                world.surfaces = ()
                world.leaf_size = 4
                world.nodes = []
                world._gpu_payload = None
                world._valid_indices = ()

        with self._lock:
            # Another thread may have published while this world was built.
            # Reuse a matching result, but never overwrite a newer publication
            # with this slower, potentially stale construction.
            if self._world_valid and signature == self._world_signature:
                return self._world
            if epoch != self._world_epoch:
                return world
            self._world_epoch += 1
            old_world = self._world
            if old_world is not None and old_world is not world:
                self._world_generations.pop(id(old_world), None)
            self._world_signature = signature if valid else None
            self._world = world
            self._world_valid = valid
            self._world_generations[id(world)] = self._world_epoch
            self._rays.clear()
            self._reflections.clear()
            return world

    def get_rays(
        self, obj, surfaces, ray_count, bounces, max_distance, seed, use_gpu=True
    ):
        surface_list = tuple(surfaces)
        signature = self._signature(surface_list)
        world = self.get_world(surface_list)
        try:
            ray_count = int(ray_count)
            bounces = int(bounces)
            max_distance = float(max_distance)
            seed = int(seed)
            emitter_key = _emitter_key(obj)
        except (TypeError, ValueError, OverflowError, AttributeError):
            return []
        use_gpu = bool(use_gpu)
        with self._lock:
            epoch = self._world_generations.get(id(world))
            cacheable = (
                epoch is not None
                and self._world is world
                and self._world_valid
                and self._world_signature == signature
            )
            key = (
                id(world),
                epoch,
                signature,
                emitter_key,
                ray_count,
                bounces,
                max_distance,
                seed,
                use_gpu,
            )
            cached = self._rays.get(key) if cacheable else None
        if cached is not None:
            return cached
        try:
            # Do not hold the cache lock during this potentially long trace.
            traced = _trace_source_rays(
                world,
                obj,
                ray_count,
                bounces,
                max_distance,
                seed,
                use_gpu,
            )
        except Exception:
            # Leave the entry uncached so a later call can recover after
            # transient failures instead of replaying a broken trace.
            return []
        with self._lock:
            # Recheck both the generation and the key after tracing.  Another
            # caller may have published the same request while this one ran;
            # return that immutable result instead of overwriting it.
            cacheable = (
                cacheable
                and epoch is not None
                and self._world_generations.get(id(world)) == epoch
                and self._world is world
                and self._world_valid
                and self._world_signature == signature
            )
            if cacheable:
                existing = self._rays.get(key)
                if existing is not None:
                    return existing
                # Bound memory during long interactive sessions.  The BVH remains
                # valid and will be reused; only old source-ray traces are dropped.
                if len(self._rays) >= 32:
                    self._rays.clear()
                self._rays[key] = traced
        return traced

    def get_reflections(
        self, obj, surfaces, max_depth, max_paths, seed=17, bvh=None
    ):
        """Return a cached listener-independent beam reflection tree."""
        surface_list = tuple(surfaces)
        signature = self._signature(surface_list)
        world = self.get_world(surface_list)
        if bvh is None:
            bvh = world
        # A BVH built for another world must never contribute polygons or
        # surface indices to this world's reflection tree.
        bvh_signature = self._signature(getattr(bvh, "surfaces", ()))
        if bvh_signature != signature:
            return ()
        _, depth, paths = _bounded_reflection_request(
            len(surface_list), max_depth, max_paths
        )
        if depth <= 0 or paths <= 0:
            return ()
        try:
            source = tuple(
                float(value) for value in obj.matrix_world.translation
            )
            seed = int(seed)
        except (AttributeError, TypeError, ValueError, OverflowError):
            return ()
        if not all(math.isfinite(value) for value in source):
            return ()
        with self._lock:
            epoch = self._world_generations.get(id(world))
            cacheable = (
                epoch is not None
                and bvh is world
                and self._world is world
                and self._world_valid
                and self._world_signature == signature
            )
            key = (
                id(bvh),
                bvh_signature,
                epoch if cacheable else None,
                source,
                depth,
                paths,
                seed,
            )
            cached = self._reflections.get(key) if cacheable else None
        if cached is not None:
            return cached
        try:
            # Beam construction can be substantial on dense scenes.  Keep the
            # cache lock free while tracing and publish only after rechecking.
            nodes = _trace_reflection_beams(
                np.asarray(source, dtype=np.float64),
                surface_list,
                bvh,
                depth,
                paths,
                seed,
            )
        except Exception:
            return ()
        with self._lock:
            cacheable = (
                cacheable
                and epoch is not None
                and self._world_generations.get(id(world)) == epoch
                and self._world is world
                and self._world_valid
                and self._world_signature == signature
                and bvh is world
            )
            if cacheable:
                existing = self._reflections.get(key)
                if existing is not None:
                    return existing
                if len(self._reflections) >= 32:
                    self._reflections.clear()
                self._reflections[key] = nodes
        return nodes


def warm_source_rays(
    cache,
    obj,
    surfaces,
    bounds,
    settings,
    sample_rate,
    output_length,
    speed_of_sound,
    seed=17,
    ray_count=None,
    bounces=None,
):
    """Trace and cache listener-independent source rays on the main thread.

    Realtime preview workers cannot create a GPU context.  Warming the shared
    cache on Blender's main thread lets the source-ray batch use GPU compute
    once, while the worker still reuses the immutable cached result.
    """
    if cache is None or not surfaces:
        return None
    try:
        rate = max(1, int(sample_rate))
        length = max(1, int(output_length))
        speed = max(float(speed_of_sound), _EPSILON)
        if ray_count is None:
            ray_count = getattr(settings, "raytrace_rays", 256)
        if bounces is None:
            bounces = getattr(settings, "raytrace_bounces", 4)
        ray_count = max(1, min(_MAX_TRACE_RAYS, int(ray_count)))
        bounces = max(0, min(_MAX_TRACE_BOUNCES, int(bounces)))
    except (TypeError, ValueError, OverflowError):
        return None
    if bounces <= 0:
        return None
    if bounds is None:
        extent = 8.0
    else:
        extent = max(1.0, float(np.linalg.norm(bounds[1] - bounds[0])))
    max_distance = max(1.0, speed * (length / rate) + 4.0 * extent + 16.0)
    return cache.get_rays(
        obj,
        surfaces,
        ray_count,
        bounces,
        max_distance,
        seed,
        use_gpu=_render_uses_gpu(settings),
    )


def _direct_response(obj, listener_position, surfaces, settings, bvh):
    source = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    listener = np.asarray(listener_position, dtype=np.float64)
    to_listener = listener - source
    distance = float(np.linalg.norm(to_listener))
    forward = _speaker_forward(obj)
    direction = to_listener / distance if distance > _EPSILON else forward
    props = obj.blend_acoustics_emitter
    directivity = _directivity(props, forward, direction)
    transmission, _ = bvh.segment_transmission(
        source,
        listener,
        max_transmissions=getattr(settings, "max_transmission_bounces", 4),
    )
    gain, distance_floor = _speaker_gain_and_distance_floor(props)
    denominator = max(distance, distance_floor, _EPSILON)
    amplitudes = np.array(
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
    return amplitudes, transmission, distance, source - listener


def direct_band_amplitudes(obj, listener_position, surfaces, settings, bvh=None):
    """Public snapshot helper for realtime clock/metadata updates."""
    if bvh is None:
        bvh = RayTraceBVH(surfaces)
    return _direct_response(obj, listener_position, surfaces, settings, bvh)[0]


def _path_amplitudes(
    obj,
    path,
    listener_position,
    surfaces,
    settings,
    bvh,
    sequence=(),
    diffraction=False,
):
    source = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    listener = np.asarray(listener_position, dtype=np.float64)
    points = [source] + [np.asarray(point, dtype=np.float64) for point in path.points] + [listener]
    transmission = 1.0
    for index in range(len(points) - 1):
        if diffraction:
            # Diffraction candidates have already been checked for clear legs;
            # suppress only the surfaces meeting at the edge contact.
            ignored = set(path.edge_surfaces)
        else:
            # Suppress the intended reflective endpoint and the surface at the
            # start of this leg.  Earlier sequence surfaces must remain in the
            # BVH: a later leg can cross one again, and an opaque re-crossing
            # must still block the path.
            ignored = set()
            if index < len(path.points) and index < len(sequence):
                ignored.add(sequence[index])
            if index > 0 and index - 1 < len(sequence):
                ignored.add(sequence[index - 1])
        value, _ = bvh.segment_transmission(
            points[index],
            points[index + 1],
            max_transmissions=getattr(settings, "max_transmission_bounces", 4),
            ignore=ignored,
        )
        transmission *= value
        if transmission <= 1.0e-8:
            return None

    props = obj.blend_acoustics_emitter
    forward = _speaker_forward(obj)
    initial_direction = path.points[0] - source
    directivity = _directivity(props, forward, initial_direction)
    gain, distance_floor = _speaker_gain_and_distance_floor(props)
    if diffraction:
        source_distance = float(np.linalg.norm(path.points[0] - source))
        listener_distance = float(np.linalg.norm(listener - path.points[-1]))
        denominator = math.sqrt(
            max(source_distance * listener_distance, distance_floor * distance_floor, _EPSILON)
        )
    else:
        denominator = max(path.distance, distance_floor, _EPSILON)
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


def _arrivals(obj, listener_position, surfaces, settings, bvh, cache=None):
    """Return direct, beam-validated early, and localized edge arrivals."""
    source = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    listener = np.asarray(listener_position, dtype=np.float64)
    direct, direct_transmission, distance, direction = _direct_response(
        obj, listener, surfaces, settings, bvh
    )
    result = [(distance, direct, direction)]

    beams = _reflection_tree_for(cache, obj, surfaces, bvh, settings, seed=17)
    for beam in beams:
        if not _point_in_beam(beam.apex, beam.planes, listener):
            continue
        sequence = beam.sequence
        path = _evaluate_image_path(
            source, listener, sequence, surfaces, allow_transmission=True
        )
        if path is None:
            continue
        amplitudes = _path_amplitudes(
            obj,
            path,
            listener,
            surfaces,
            settings,
            bvh,
            sequence=sequence,
        )
        if amplitudes is None or not np.any(amplitudes):
            continue
        result.append(
            (path.distance, amplitudes, path.points[-1] - listener)
        )

    # Preserve the localized corner behavior of the geometric backends when an
    # opaque wall shadows the direct ray.  This is not a diffuse open-world tail.
    if direct_transmission <= 1.0e-8 and surfaces:
        for path in _diffraction_paths(source, listener, surfaces):
            amplitudes = _path_amplitudes(
                obj,
                path,
                listener,
                surfaces,
                settings,
                bvh,
                diffraction=True,
            )
            if amplitudes is None or not np.any(amplitudes):
                continue
            result.append(
                (path.distance, amplitudes, path.points[-1] - listener)
            )
    return result


def _echogram_energies(
    obj,
    listener_position,
    surfaces,
    bounds,
    settings,
    bvh,
    traced_rays,
    sample_rate,
    output_length,
    speed_of_sound,
):
    """Accumulate diffuse returns into a time-bin by frequency-band energy map."""
    if (
        not getattr(settings, "diffuse_reverb", True)
        or not surfaces
        or not traced_rays
    ):
        return None
    source = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    listener = np.asarray(listener_position, dtype=np.float64)
    enclosure = _enclosure_factor(source, listener, surfaces, bounds)
    if enclosure <= 0.0:
        return None

    length = max(1, int(output_length))
    rate = max(1, int(sample_rate))
    duration = length / float(rate)
    speed = max(float(speed_of_sound), _EPSILON)
    bin_width = max(
        0.0005, float(getattr(settings, "raytrace_bin_ms", 5.0)) / 1000.0
    )
    bin_count = max(1, int(math.ceil(duration / bin_width)) + 1)
    energies = np.zeros((bin_count, 3), dtype=np.float64)
    props = obj.blend_acoustics_emitter
    forward = _speaker_forward(obj)
    gain, distance_floor = _speaker_gain_and_distance_floor(props)
    ray_count = max(1, len(traced_rays))

    for traced in traced_rays:
        directivity = _directivity(props, forward, traced.initial_direction)
        if directivity <= 0.0:
            continue
        for hit in traced.hits:
            # Only diffuse reflection events contribute to the late field.
            # Specular events are represented by the validated image-source
            # arrivals, while transmitted events continue to later bounces.
            if not hit.diffuse:
                continue
            to_listener = listener - hit.point
            listener_distance = float(np.linalg.norm(to_listener))
            total_distance = hit.travel_distance + listener_distance
            if total_distance <= _EPSILON or total_distance >= speed * duration:
                continue
            transmission, _ = bvh.segment_transmission(
                hit.point,
                listener,
                max_transmissions=getattr(settings, "max_transmission_bounces", 4),
                # The ray starts on this triangle.  Suppress only that immediate
                # self-hit; earlier walls may still occlude or attenuate the
                # return path and must remain in the BVH traversal.
                ignore=(hit.surface_index,),
            )
            if transmission <= 1.0e-8:
                continue
            delay = total_distance / speed
            bin_index = int(delay / bin_width)
            if bin_index < 0 or bin_index >= bin_count:
                continue
            denominator = max(total_distance, distance_floor, _EPSILON)
            for band in range(3):
                amplitude = (
                    gain
                    * directivity
                    * transmission
                    * _air_factor(settings, total_distance, band)
                    / denominator
                )
                # hit.weight is the cumulative expected energy multiplier for
                # this selected reflection/transmission branch.  In particular,
                # do not multiply by scattering again: the diffuse branch was
                # already sampled with probability ``surface.scattering``.
                energies[bin_index, band] += (
                    amplitude
                    * amplitude
                    * max(0.0, float(hit.weight[band]))
                    / ray_count
                )

    energies *= enclosure
    # Bound pathological zero-absorption rooms without tying the tail to the
    # current listener's direct-path amplitude.
    for band in range(3):
        cap = _MAX_TAIL_RATIO * (gain / max(distance_floor, 1.0)) ** 2
        total = float(np.sum(energies[:, band]))
        if total > cap and total > 0.0:
            energies[:, band] *= cap / total
    return energies


def _echogram_fields(
    obj,
    listener_position,
    surfaces,
    bounds,
    settings,
    bvh,
    traced_rays,
    sample_rate,
    output_length,
    speed_of_sound,
    seed,
    channels,
    noise_factory=None,
    tail_cache=None,
    noise_id=None,
):
    """Convert cached source-ray returns into binned, band-limited noise."""
    if (
        not getattr(settings, "diffuse_reverb", True)
        or not surfaces
        or not traced_rays
    ):
        return None
    length = int(output_length)
    rate = max(1, int(sample_rate))
    duration = length / float(rate)
    bin_width = max(
        0.0005, float(getattr(settings, "raytrace_bin_ms", 5.0)) / 1000.0
    )
    energies = _echogram_energies(
        obj,
        listener_position,
        surfaces,
        bounds,
        settings,
        bvh,
        traced_rays,
        rate,
        length,
        speed_of_sound,
    )
    if energies is None:
        return None
    # ``tail_cache`` is reserved for listener-independent Sabine tails; the
    # echogram itself depends on the receiver position and must not be reused
    # from that cache.  ``noise_id`` is accepted for call-site parity with the
    # other backends.
    _ = tail_cache, noise_id
    source = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    listener = np.asarray(listener_position, dtype=np.float64)

    masks = _band_masks(length, rate)
    bin_count = int(energies.shape[0])
    fields = [[None for _ in range(channels)] for _ in range(3)]
    for band in range(3):
        if not np.any(energies[:, band] > 0.0):
            continue
        for channel in range(channels):
            noise_seed = int(seed) + 1009 * band + 9176 * channel + 17
            noise = None
            if noise_factory is not None:
                try:
                    noise = noise_factory(
                        length,
                        rate,
                        max(duration, 1.0e-3),
                        noise_seed,
                    )
                except Exception:
                    noise = None
            if noise is None:
                rng = np.random.default_rng(noise_seed)
                noise = rng.standard_normal(length)
            else:
                noise = np.asarray(noise, dtype=np.float64).reshape(-1)
                if noise.size != length or not np.all(np.isfinite(noise)):
                    rng = np.random.default_rng(noise_seed)
                    noise = rng.standard_normal(length)
            noise = np.fft.irfft(np.fft.rfft(noise) * masks[band], n=length)
            field = np.zeros(length, dtype=np.float64)
            for bin_index in range(bin_count):
                energy = float(energies[bin_index, band])
                if energy <= 1.0e-20:
                    continue
                start = int(math.floor(bin_index * bin_width * rate))
                end = min(length, int(math.ceil((bin_index + 1) * bin_width * rate)))
                if end <= start:
                    continue
                start = max(0, start)
                segment = noise[start:end].copy()
                count = len(segment)
                if count == 0:
                    continue
                # Short raised-cosine fades avoid clicks at bin boundaries;
                # normalization below preserves the requested bin energy.
                window = np.ones(count, dtype=np.float64)
                fade = min(8, count // 4)
                if fade > 0:
                    ramp = 0.5 - 0.5 * np.cos(
                        np.linspace(0.0, math.pi, fade)
                    )
                    window[:fade] = ramp
                    window[-fade:] = ramp[::-1]
                segment *= window
                segment_energy = float(np.dot(segment, segment))
                if segment_energy <= 1.0e-20:
                    continue
                field[start:end] += (
                    segment
                    * math.sqrt(energy / segment_energy)
                    / math.sqrt(max(1, channels))
                )
            fields[band][channel] = field

    # A bin can start just before the exact direct arrival because bins are
    # discretized.  Gate only the diffuse field, not the direct impulse.
    direct_delay = float(np.linalg.norm(listener - source)) / max(
        speed_of_sound, _EPSILON
    )
    cutoff = max(0, min(length, int(math.ceil(direct_delay * rate))))
    for band in range(3):
        for channel in range(channels):
            field = fields[band][channel]
            if field is not None:
                field[:cutoff] = 0.0
    return fields


def reference_echogram_band_energies(
    obj,
    surfaces,
    bounds,
    settings,
    sample_rate,
    speed_of_sound,
    seed=17,
    cache=None,
):
    """Return reference-band diffuse energy for listener-independent normalization.

    The normalization reference is evaluated at the source position so moving
    the listener cannot change the gain.  Only an active diffuse echogram adds
    headroom; if scattering, bounces, enclosure, or the backend's diffuse
    switch removes the late field, this returns zero energies and normalization
    stays at the direct-path reference instead of applying a Sabine tail that
    RAYTRACE does not render.
    """
    if (
        not getattr(settings, "diffuse_reverb", False)
        or not surfaces
        or bounds is None
    ):
        return None
    bounces = max(
        0,
        min(_MAX_TRACE_BOUNCES, int(getattr(settings, "raytrace_bounces", 4))),
    )
    if bounces <= 0:
        return None
    ray_count = max(
        1,
        min(
            _MAX_TRACE_RAYS,
            int(getattr(settings, "raytrace_rays", 256)),
        ),
    )
    rate = max(1, int(sample_rate))
    # Both offline and preview normalization use the same bounded reference
    # horizon, so preview's 12-second impulse cap cannot change its gain.
    seconds = min(12.0, max(0.05, float(getattr(settings, "duration", 4.0))))
    length = max(16, int(round(seconds * rate)))
    speed = max(float(speed_of_sound), _EPSILON)
    extent = max(1.0, float(np.linalg.norm(bounds[1] - bounds[0])))
    max_distance = max(1.0, speed * seconds + 4.0 * extent + 16.0)
    if cache is None:
        cache = RayTraceCache()
    bvh = cache.get_world(surfaces)
    # Use the offline quality counts for the reference so real-time preview's
    # reduced ray count cannot make its normalization gain drift from WAV.
    traced_rays = cache.get_rays(
        obj,
        surfaces,
        ray_count,
        bounces,
        max_distance,
        int(seed),
        use_gpu=_render_uses_gpu(settings),
    )
    source = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    energies = _echogram_energies(
        obj,
        source,
        surfaces,
        bounds,
        settings,
        bvh,
        traced_rays,
        rate,
        length,
        speed,
    )
    if energies is None:
        return None
    return np.sum(energies, axis=0)


def render_raytrace_speaker(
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
    convolve_source=True,
    channels=None,
    cache=None,
    ray_count=None,
    bounces=None,
    noise_factory=None,
    tail_cache=None,
    noise_id=None,
    **_ignored,
):
    """Render one speaker through the independent BVH/echogram backend.

    The return contract matches the other backends: three band impulse arrays
    when ``convolve_source`` is false, otherwise one convolved multichannel
    buffer.  ``cache`` may be shared by all speakers in a scene and by preview
    jobs; it contains no live Blender RNA.
    """
    listener_position = np.asarray(listener_position, dtype=np.float64)
    listener_forward = np.asarray(listener_forward, dtype=np.float64)
    listener_right = np.asarray(listener_right, dtype=np.float64)
    listener_up = np.asarray(listener_up, dtype=np.float64)
    if channels is None:
        channels = audio_channel_count(settings)
    channels = max(1, int(channels))
    rate = max(1, int(sample_rate))
    length = max(1, int(output_length))
    speed = max(float(speed_of_sound), _EPSILON)
    if cache is None:
        cache = RayTraceCache()
    bvh = cache.get_world(surfaces)
    if ray_count is None:
        ray_count = getattr(settings, "raytrace_rays", 256)
    if bounces is None:
        bounces = getattr(settings, "raytrace_bounces", 4)
    ray_count = max(1, min(_MAX_TRACE_RAYS, int(ray_count)))
    bounces = max(0, min(_MAX_TRACE_BOUNCES, int(bounces)))

    source = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    if bounds is None:
        extent = 8.0
    else:
        extent = max(1.0, float(np.linalg.norm(bounds[1] - bounds[0])))
    # Keep this independent of the listener.  Listener-only preview moves
    # must reuse the same source-ray traces; the direct and early paths are
    # still recomputed for each receiver below.
    max_distance = max(1.0, speed * (length / rate) + 4.0 * extent + 16.0)
    traced_rays = cache.get_rays(
        obj,
        surfaces,
        ray_count,
        bounces,
        max_distance,
        seed,
        use_gpu=_render_uses_gpu(settings),
    )

    impulses = [
        np.zeros((length, channels), dtype=np.float64) for _ in range(3)
    ]
    arrivals = _arrivals(
        obj, listener_position, surfaces, settings, bvh, cache=cache
    )
    for distance, amplitudes, arrival_direction in arrivals:
        channel_gains, channel_delays = _spatial_channel_response(
            arrival_direction,
            listener_forward,
            listener_right,
            listener_up,
            channels,
            0,
            speed_of_sound=speed,
        )
        for band in range(3):
            # Spatial response is band-dependent for stereo head shadow.  The
            # direct/early path gains are otherwise shared across bands.
            if band != 0:
                channel_gains, channel_delays = _spatial_channel_response(
                    arrival_direction,
                    listener_forward,
                    listener_right,
                    listener_up,
                    channels,
                    band,
                    speed_of_sound=speed,
                )
            _add_impulse(
                impulses[band],
                distance / speed,
                float(amplitudes[band]),
                0.0,
                rate,
                channel_gains=channel_gains,
                channel_delays=channel_delays,
            )

    tail_fields = _echogram_fields(
        obj,
        listener_position,
        surfaces,
        bounds,
        settings,
        bvh,
        traced_rays,
        rate,
        length,
        speed,
        seed,
        channels,
        noise_factory=noise_factory,
        # The echogram depends on listener and source-ray geometry, so it is
        # intentionally not stored in the listener-independent Sabine cache.
        tail_cache=tail_cache,
        noise_id=noise_id,
    )
    if tail_fields is not None:
        for band in range(3):
            for channel in range(channels):
                field = tail_fields[band][channel]
                if field is not None:
                    impulses[band][:, channel] += field

    if not convolve_source:
        return impulses
    output = np.zeros((length, channels), dtype=np.float64)
    for band in range(3):
        for channel in range(channels):
            output[:, channel] += _fft_convolve(
                source_bands[band], impulses[band][:, channel], length
            )
    return output


def raytrace_impulse_response(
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
    cache=None,
    ray_count=None,
    bounces=None,
    noise_factory=None,
    tail_cache=None,
    noise_id=None,
):
    """Return the shared three-band impulse response for the RAYTRACE backend.

    Keeping this entry point separate from source convolution lets the offline
    renderer and preview both route through ``renderer._speaker_impulse_response``
    while retaining the same BVH and listener-independent source-ray cache.
    """
    return render_raytrace_speaker(
        obj,
        listener_position,
        listener_forward,
        listener_right,
        listener_up,
        surfaces,
        bounds,
        settings,
        None,
        sample_rate,
        output_length,
        speed_of_sound,
        seed,
        convolve_source=False,
        channels=channels,
        cache=cache,
        ray_count=ray_count,
        bounces=bounces,
        noise_factory=noise_factory,
        tail_cache=tail_cache,
        noise_id=noise_id,
    )

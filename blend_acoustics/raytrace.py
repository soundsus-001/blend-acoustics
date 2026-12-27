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
    _diffraction_paths,
    _directivity,
    _enclosure_factor,
    _evaluate_image_path,
    _fft_convolve,
    _reflection_sequences,
    _speaker_forward,
    _speaker_gain_and_distance_floor,
    _spatial_channel_response,
)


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
    """A median-split bounding-volume hierarchy over acoustic triangles."""

    def __init__(self, surfaces, leaf_size=4):
        self.surfaces = tuple(surfaces)
        self.leaf_size = max(1, int(leaf_size))
        self.nodes = []
        if self.surfaces:
            self._build(tuple(range(len(self.surfaces))))

    def _build(self, indices):
        points = np.concatenate(
            [self.surfaces[index].vertices for index in indices], axis=0
        )
        minimum = points.min(axis=0)
        maximum = points.max(axis=0)
        node_index = len(self.nodes)
        self.nodes.append(_BVHNode(minimum, maximum))
        if len(indices) <= self.leaf_size:
            self.nodes[node_index].indices = tuple(indices)
            return node_index

        axis = int(np.argmax(maximum - minimum))
        ordered = sorted(
            indices,
            key=lambda index: float(np.mean(self.surfaces[index].vertices[:, axis])),
        )
        middle = len(ordered) // 2
        left = self._build(tuple(ordered[:middle]))
        right = self._build(tuple(ordered[middle:]))
        self.nodes[node_index].left = left
        self.nodes[node_index].right = right
        return node_index

    def ray_cast(self, origin, direction, max_distance=None, ignore=()):
        """Return the nearest hit within ``max_distance`` world units."""
        if not self.nodes:
            return None
        origin = np.asarray(origin, dtype=np.float64)
        direction = np.asarray(direction, dtype=np.float64)
        length = float(np.linalg.norm(direction))
        if length <= _EPSILON:
            return None
        direction = direction / length
        maximum = float("inf") if max_distance is None else float(max_distance)
        if maximum <= 1.0e-9:
            return None
        ignored = set(ignore)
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
        return BVHHit(
            best,
            origin + direction * best,
            np.asarray(surface.normal, dtype=np.float64).copy(),
            best_index,
        )

    def segment_transmission(self, start, end, max_transmissions=32, ignore=()):
        """Trace a segment through transmissive surfaces.

        Returns ``(amplitude, hits)``.  An opaque surface, or exceeding the
        transmission-event limit, returns zero amplitude.  The hit list is
        useful to callers that need to diagnose occlusion without repeating the
        BVH traversal.
        """
        start = np.asarray(start, dtype=np.float64)
        end = np.asarray(end, dtype=np.float64)
        segment = end - start
        length = float(np.linalg.norm(segment))
        if length <= _EPSILON:
            return 1.0, []
        direction = segment / length
        current = start.copy()
        remaining = length
        ignored = set(ignore)
        transmission = 1.0
        hits = []
        maximum_events = max(0, int(max_transmissions))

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


def _trace_source_rays(bvh, obj, ray_count, bounces, max_distance, seed):
    """Trace bounded Monte Carlo reflection/transmission source rays.

    Each surface event chooses reflection, transmission, or absorption.  The
    selected branch carries an energy weight divided by its choice probability;
    this keeps the expected band energy proportional to the material
    coefficients without spawning an exponential tree of rays.  Diffuse
    reflection direction sampling is also probabilistic, while specular and
    transmitted branches continue to later bounces.
    """
    if not bvh.surfaces or bounces <= 0 or ray_count <= 0:
        return []
    rng = np.random.default_rng(int(seed))
    source = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    directions = _sample_directions(obj, int(ray_count), rng)
    traced = []
    for initial_direction in directions:
        current = source.copy()
        direction = initial_direction.copy()
        travelled = 0.0
        weight = np.ones(3, dtype=np.float64)
        ignored = set()
        hits = []
        surface_indices = []
        for _ in range(int(bounces)):
            remaining = max_distance - travelled
            if remaining <= 1.0e-9:
                break
            hit = bvh.ray_cast(
                current, direction, max_distance=remaining, ignore=ignored
            )
            if hit is None:
                break
            travelled += hit.distance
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
                break

            surface_indices.append(hit.index)
            # Suppress only the immediately preceding triangle.  A ray may hit
            # the same wall again after another bounce (parallel walls are the
            # simplest example), so retaining every previous index is wrong.
            ignored = {hit.index}
            hits.append(
                RayHitRecord(
                    point=hit.point.copy(),
                    normal=hit.normal.copy(),
                    surface_index=hit.index,
                    travel_distance=travelled,
                    reflection=np.sqrt(np.maximum(weight, 0.0)),
                    outgoing=outgoing.copy(),
                    surface_indices=tuple(surface_indices),
                    transmitted=transmitted,
                    weight=weight.copy(),
                    diffuse=diffuse,
                )
            )
            # A tiny numerical offset avoids self-intersection without the old
            # 0.1 mm jump that could skip a nearby second wall.
            current = hit.point + outgoing * 1.0e-9
            travelled += 1.0e-9
            direction = outgoing
        traced.append(
            TracedRay(initial_direction.copy(), tuple(hits), weight.copy())
        )
    return traced


def _world_signature(surfaces):
    digest = hashlib.blake2b(digest_size=16)
    for surface in surfaces:
        for value in (
            surface.vertices,
            surface.normal,
            surface.absorption,
            np.array([surface.area, surface.scattering, surface.transmission]),
        ):
            digest.update(np.ascontiguousarray(value, dtype=np.float64).tobytes())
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
    """Thread-safe BVH and source-ray cache for offline/preview snapshots."""

    def __init__(self):
        self._lock = threading.RLock()
        self._world_signature = None
        self._world = None
        self._rays = {}

    def get_world(self, surfaces):
        with self._lock:
            signature = _world_signature(surfaces)
            if signature != self._world_signature:
                self._world_signature = signature
                self._world = RayTraceBVH(surfaces)
                self._rays.clear()
            return self._world

    def get_rays(self, obj, surfaces, ray_count, bounces, max_distance, seed):
        with self._lock:
            world = self.get_world(surfaces)
            key = (
                self._world_signature,
                _emitter_key(obj),
                int(ray_count),
                int(bounces),
                float(max_distance),
                int(seed),
            )
            cached = self._rays.get(key)
            if cached is not None:
                return cached
            traced = _trace_source_rays(
                world, obj, ray_count, bounces, max_distance, seed
            )
            # Bound memory during long interactive sessions.  The BVH remains
            # valid and will be reused; only old source-ray traces are dropped.
            if len(self._rays) >= 32:
                self._rays.clear()
            self._rays[key] = traced
            return traced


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


def _arrivals(obj, listener_position, surfaces, settings, bvh):
    """Return direct, validated early, and localized edge arrivals."""
    source = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    listener = np.asarray(listener_position, dtype=np.float64)
    direct, direct_transmission, distance, direction = _direct_response(
        obj, listener, surfaces, settings, bvh
    )
    result = [(distance, direct, direction)]

    sequences = _reflection_sequences(
        len(surfaces),
        getattr(settings, "max_reflections", 2),
        getattr(settings, "max_reflection_paths", 512),
        seed=17,
    )
    for sequence in sequences:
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
    bounces = max(0, int(getattr(settings, "raytrace_bounces", 4)))
    if bounces <= 0:
        return None
    ray_count = max(1, int(getattr(settings, "raytrace_rays", 256)))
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
        obj, surfaces, ray_count, bounces, max_distance, int(seed)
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
    ray_count = max(1, int(ray_count))
    bounces = max(0, int(bounces))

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
        obj, surfaces, ray_count, bounces, max_distance, seed
    )

    impulses = [
        np.zeros((length, channels), dtype=np.float64) for _ in range(3)
    ]
    arrivals = _arrivals(obj, listener_position, surfaces, settings, bvh)
    for distance, amplitudes, arrival_direction in arrivals:
        channel_gains, channel_delays = _spatial_channel_response(
            arrival_direction,
            listener_forward,
            listener_right,
            listener_up,
            channels,
            0,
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

"""Focused regressions for the independent BVH RAYTRACE backend."""

import itertools
import math
import os
import sys
import threading
import time
import wave as wavfile
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Matrix


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics import raytrace, renderer, realtime


def _quad(vertices, absorption=(0.1, 0.1, 0.1), scattering=0.1, transmission=0.0):
    """Make two acoustic triangles for a quad, in world coordinates."""
    a, b, c, d = (np.asarray(vertex, dtype=np.float64) for vertex in vertices)
    result = []
    for points in ((a, b, c), (a, c, d)):
        cross = np.cross(points[1] - points[0], points[2] - points[0])
        result.append(
            renderer.Surface(
                np.asarray(points),
                cross / np.linalg.norm(cross),
                0.5 * np.linalg.norm(cross),
                np.asarray(absorption, dtype=np.float64),
                scattering,
                transmission,
            )
        )
    return result


def _settings(**overrides):
    values = dict(
        acoustic_backend="RAYTRACE",
        air_absorption=False,
        air_absorption_strength=1.0,
        diffuse_reverb=False,
        max_reflections=0,
        max_transmission_bounces=4,
        max_reflection_paths=512,
        raytrace_bin_ms=5.0,
        raytrace_rays=32,
        realtime_raytrace_rays=32,
        raytrace_bounces=3,
        realtime_raytrace_bounces=3,
        channel_layout="STEREO",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _speaker(position=(0.0, 0.0, 0.0)):
    """A worker-safe emitter snapshot; no live Blender RNA is needed here."""
    return SimpleNamespace(
        matrix_world=Matrix.Translation(position),
        blend_acoustics_emitter=SimpleNamespace(
            mode="POINT",
            power_db=80.0,
            beam_angle=math.radians(45.0),
            blend=0.25,
            area_shape="RECTANGLE",
            area_size=1.0,
            area_size_y=1.0,
            divergence=math.radians(3.0),
        ),
    )


def _frame(position):
    return (
        np.asarray(position, dtype=np.float64),
        np.array([0.0, 0.0, -1.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    )


def _render_impulses(obj, listener, surfaces, bounds, settings, speed=343.0, **kwargs):
    frame = _frame(listener)
    return raytrace.raytrace_impulse_response(
        obj,
        frame[0],
        frame[1],
        frame[2],
        frame[3],
        surfaces,
        bounds,
        settings,
        48000,
        kwargs.pop("length", 9600),
        speed,
        17,
        **kwargs,
    )


def _trace_fixed_directions(obj, surfaces, directions, bounces, seed=17, max_distance=100.0):
    """Trace deterministic source rays by replacing the direction sampler."""
    original = raytrace._sample_directions
    fixed = [np.asarray(direction, dtype=np.float64) for direction in directions]
    raytrace._sample_directions = lambda *_args, **_kwargs: [
        direction.copy() for direction in fixed
    ]
    try:
        bvh = raytrace.RayTraceBVH(surfaces)
        return raytrace._trace_source_rays(
            bvh, obj, len(fixed), bounces, max_distance, seed
        )
    finally:
        raytrace._sample_directions = original


def _check_bvh_and_transmission():
    walls = _quad(
        [(0, -2, -2), (0, 2, -2), (0, 2, 2), (0, -2, 2)],
        transmission=0.0,
    )
    walls += _quad(
        [(2, -2, -2), (2, 2, -2), (2, 2, 2), (2, -2, 2)],
        transmission=0.25,
    )
    bvh = raytrace.RayTraceBVH(walls)
    hit = bvh.ray_cast((-1, 0, 0), (1, 0, 0), max_distance=5.0)
    assert hit is not None and abs(hit.distance - 1.0) < 1.0e-8
    later = bvh.ray_cast((-1, 0, 0), (1, 0, 0), max_distance=5.0, ignore=(0, 1))
    assert later is not None and abs(later.distance - 3.0) < 1.0e-8

    # Compare BVH traversal with a brute-force triangle scan on arbitrary rays.
    rng = np.random.default_rng(41)
    for _ in range(100):
        origin = rng.uniform(-3.0, 3.0, 3)
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        expected = [
            raytrace._triangle_distance(origin, direction, surface)
            for surface in walls
        ]
        expected = [value for value in expected if value is not None and value <= 5.0]
        actual = bvh.ray_cast(origin, direction, max_distance=5.0)
        if not expected:
            assert actual is None
        else:
            assert actual is not None
            assert abs(actual.distance - min(expected)) < 1.0e-7

    opaque = bvh.segment_transmission((-1, 0, 0), (3, 0, 0))
    assert opaque[0] == 0.0
    transmissive = _quad(
        [(0, -2, -2), (0, 2, -2), (0, 2, 2), (0, -2, 2)],
        transmission=0.25,
    ) + _quad(
        [(2, -2, -2), (2, 2, -2), (2, 2, 2), (2, -2, 2)],
        transmission=0.25,
    )
    amplitude, hits = raytrace.RayTraceBVH(transmissive).segment_transmission(
        (-1, 0, 0), (3, 0, 0)
    )
    assert len(hits) == 2 and abs(amplitude - 0.25) < 1.0e-8

    obj = _speaker((-1.0, 0.0, 0.0))
    settings = _settings()
    listener = np.array([1.0, 0.0, 0.0])
    unobstructed = raytrace.direct_band_amplitudes(obj, listener, [], settings)
    blocked = raytrace.direct_band_amplitudes(obj, listener, walls[:2], settings)
    partial = raytrace.direct_band_amplitudes(
        obj, listener, transmissive[:2], settings
    )
    clear = raytrace.direct_band_amplitudes(
        obj, listener, _quad(
            [(0, -2, -2), (0, 2, -2), (0, 2, 2), (0, -2, 2)],
            transmission=1.0,
        ), settings
    )
    assert np.all(blocked == 0.0)
    assert np.allclose(partial, 0.5 * unobstructed)
    assert np.allclose(clear, unobstructed)


def _check_material_and_air():
    # A single reflected image path exercises frequency-dependent wall energy.
    surface = _quad(
        [(-5, -5, 0), (5, -5, 0), (5, 5, 0), (-5, 5, 0)],
        absorption=(0.1, 0.2, 0.3),
        scattering=0.2,
        transmission=0.1,
    )[0]
    path = renderer._evaluate_image_path(
        np.array([-1.0, -1.0, 1.0]),
        np.array([1.0, -1.0, 1.0]),
        [0],
        [surface],
        allow_transmission=True,
    )
    assert path is not None
    expected = np.sqrt(np.clip(1.0 - surface.absorption - surface.transmission, 0.0, 1.0))
    expected *= 1.0 - 0.5 * surface.scattering
    assert np.allclose(path.reflection, expected)

    obj = _speaker()
    listener = np.array([0.0, -20.0, 0.0])
    dry = _settings(air_absorption=False)
    wet = _settings(air_absorption=True, air_absorption_strength=10.0)
    dry_impulses = _render_impulses(obj, listener, [], None, dry, length=9600, channels=2)
    wet_impulses = _render_impulses(obj, listener, [], None, wet, length=9600, channels=2)
    dry_energy = [float(np.sum(trace * trace)) for trace in dry_impulses]
    wet_energy = [float(np.sum(trace * trace)) for trace in wet_impulses]
    assert all(value > 0.0 for value in wet_energy)
    assert wet_energy[0] > wet_energy[1] > wet_energy[2]
    assert all(wet_energy[band] < dry_energy[band] for band in range(3))

    # The shared backend preserves all requested surround channel shapes.
    for channels in (6, 8):
        impulses = _render_impulses(
            obj, np.array([1.0, 0.0, 0.0]), [], None, dry,
            length=4800, channels=channels,
        )
        for trace in impulses:
            assert trace.shape == (4800, channels)
            assert np.all(np.isfinite(trace))
        assert any(np.any(trace) for trace in impulses)


def _room_surfaces():
    surfaces = []
    surfaces += _quad([(-5, -5, -5), (5, -5, -5), (5, 5, -5), (-5, 5, -5)], scattering=1.0)
    surfaces += _quad([(-5, -5, 5), (5, -5, 5), (5, 5, 5), (-5, 5, 5)], scattering=1.0)
    surfaces += _quad([(-5, -5, -5), (5, -5, -5), (5, -5, 5), (-5, -5, 5)], scattering=1.0)
    surfaces += _quad([(-5, 5, -5), (5, 5, -5), (5, 5, 5), (-5, 5, 5)], scattering=1.0)
    surfaces += _quad([(-5, -5, -5), (-5, 5, -5), (-5, 5, 5), (-5, -5, 5)], scattering=1.0)
    surfaces += _quad([(5, -5, -5), (5, 5, -5), (5, 5, 5), (5, -5, 5)], scattering=1.0)
    return surfaces


def _check_echogram_and_causality():
    surfaces = _room_surfaces()
    bounds = (np.array([-5.0, -5.0, -5.0]), np.array([5.0, 5.0, 5.0]))
    settings = _settings(diffuse_reverb=True)
    obj = _speaker((0.0, -2.0, 0.0))
    listener = np.array([0.0, 0.0, 0.0])
    enclosed = _render_impulses(
        obj, listener, surfaces, bounds, settings,
        length=48000, channels=2, ray_count=64, bounces=6,
    )
    late = int(0.05 * 48000)
    assert any(float(np.sum(trace[late:] ** 2)) > 1.0e-12 for trace in enclosed)
    direct_delay = 2.0 / 343.0
    first_expected = int(math.floor(direct_delay * 48000))
    for trace in enclosed:
        assert np.all(np.isfinite(trace))
        assert not np.any(trace[:first_expected])

    # The same source/listener in an empty world gets no diffuse late field.
    open_world = _render_impulses(
        obj, listener, [], None, settings,
        length=48000, channels=2, ray_count=64, bounces=6,
    )
    for trace in open_world:
        assert not np.any(trace[late:])
        assert not np.any(trace[:first_expected])


def _check_cache_reuse_and_invalidation():
    surfaces = _room_surfaces()
    bounds = (np.array([-5.0, -5.0, -5.0]), np.array([5.0, 5.0, 5.0]))
    settings = _settings(diffuse_reverb=False)
    obj = _speaker((0.0, -2.0, 0.0))
    cache = raytrace.RayTraceCache()
    original = raytrace._trace_source_rays
    calls = []

    def counting_trace(*args):
        calls.append(args)
        return original(*args)

    raytrace._trace_source_rays = counting_trace
    try:
        first = _render_impulses(
            obj, np.array([0.0, 0.0, 0.0]), surfaces, bounds, settings,
            length=4800, channels=2, cache=cache, ray_count=16, bounces=2,
        )
        second = _render_impulses(
            obj, np.array([1.0, 0.0, 0.0]), surfaces, bounds, settings,
            length=4800, channels=2, cache=cache, ray_count=16, bounces=2,
        )
        assert len(calls) == 1, "listener-only update retraced source rays"
        assert not np.allclose(first[0], second[0]), "listener response did not change"

        changed = []
        for index, surface in enumerate(surfaces):
            absorption = surface.absorption.copy()
            if index == 0:
                absorption[:] = 0.8
            changed.append(
                renderer.Surface(
                    surface.vertices.copy(), surface.normal.copy(), surface.area,
                    absorption, surface.scattering, surface.transmission,
                )
            )
        _render_impulses(
            obj, np.array([0.0, 0.0, 0.0]), changed, bounds, settings,
            length=4800, channels=2, cache=cache, ray_count=16, bounces=2,
        )
        assert len(calls) == 2, "material edit did not invalidate the ray cache"
    finally:
        raytrace._trace_source_rays = original


def _check_concurrent_cache_publication():
    """Barrier-controlled tests for lock-free cache construction/publication."""
    surfaces = _room_surfaces()
    obj = _speaker((0.0, -2.0, 0.0))

    # Two identical requests may trace concurrently, but the first published
    # result must win rather than being overwritten by a slower caller.
    cache = raytrace.RayTraceCache()
    cache.get_world(surfaces)
    original_trace = raytrace._trace_source_rays
    first_started = threading.Event()
    allow_first = threading.Event()

    def racing_trace(*args, **kwargs):
        if threading.current_thread().name == "ray-first":
            first_started.set()
            allow_first.wait(5.0)
            return "first"
        return "second"

    raytrace._trace_source_rays = racing_trace
    first_result = []
    second_result = []
    try:
        first = threading.Thread(
            name="ray-first",
            target=lambda: first_result.append(
                cache.get_rays(obj, surfaces, 4, 1, 100.0, 17, use_gpu=False)
            ),
        )
        second = threading.Thread(
            name="ray-second",
            target=lambda: second_result.append(
                cache.get_rays(obj, surfaces, 4, 1, 100.0, 17, use_gpu=False)
            ),
        )
        first.start()
        assert first_started.wait(5.0)
        second.start()
        second.join(5.0)
        assert not second.is_alive(), "second ray trace did not finish"
        with cache._lock:
            assert list(cache._rays.values()) == ["second"]
        allow_first.set()
        first.join(5.0)
        assert not first.is_alive(), "first ray trace did not finish"
        assert first_result == ["second"] and second_result == ["second"]
        with cache._lock:
            assert list(cache._rays.values()) == ["second"]
    finally:
        allow_first.set()
        raytrace._trace_source_rays = original_trace

    # CPU and GPU traces are different requests and must have separate entries.
    backend_cache = raytrace.RayTraceCache()
    backend_calls = []

    def backend_trace(*args, **kwargs):
        use_gpu = args[-1]
        backend_calls.append(use_gpu)
        return "gpu" if use_gpu else "cpu"

    raytrace._trace_source_rays = backend_trace
    try:
        assert backend_cache.get_rays(
            obj, surfaces, 4, 1, 100.0, 17, use_gpu=False
        ) == "cpu"
        assert backend_cache.get_rays(
            obj, surfaces, 4, 1, 100.0, 17, use_gpu=True
        ) == "gpu"
        assert backend_cache.get_rays(
            obj, surfaces, 4, 1, 100.0, 17, use_gpu=False
        ) == "cpu"
        assert backend_calls == [False, True]
        with backend_cache._lock:
            assert len(backend_cache._rays) == 2
    finally:
        raytrace._trace_source_rays = original_trace

    # Reflection beams use the same first-publication-wins rule.
    reflection_cache = raytrace.RayTraceCache()
    world = reflection_cache.get_world(surfaces)
    original_beams = raytrace._trace_reflection_beams
    beam_started = threading.Event()
    allow_beam = threading.Event()

    def racing_beams(*args, **kwargs):
        if threading.current_thread().name == "beam-first":
            beam_started.set()
            allow_beam.wait(5.0)
            return "first-beams"
        return "second-beams"

    raytrace._trace_reflection_beams = racing_beams
    first_beams = []
    second_beams = []
    try:
        first = threading.Thread(
            name="beam-first",
            target=lambda: first_beams.append(
                reflection_cache.get_reflections(
                    obj, surfaces, 1, 512, bvh=world
                )
            ),
        )
        second = threading.Thread(
            name="beam-second",
            target=lambda: second_beams.append(
                reflection_cache.get_reflections(
                    obj, surfaces, 1, 512, bvh=world
                )
            ),
        )
        first.start()
        assert beam_started.wait(5.0)
        second.start()
        second.join(5.0)
        assert not second.is_alive(), "second reflection trace did not finish"
        with reflection_cache._lock:
            assert list(reflection_cache._reflections.values()) == ["second-beams"]
        allow_beam.set()
        first.join(5.0)
        assert not first.is_alive(), "first reflection trace did not finish"
        assert first_beams == ["second-beams"]
        assert second_beams == ["second-beams"]

        other_surfaces = _quad(
            [(20, -2, -2), (20, 2, -2), (20, 2, 2), (20, -2, 2)]
        )
        other_bvh = raytrace.RayTraceBVH(other_surfaces)
        assert reflection_cache.get_reflections(
            obj, surfaces, 1, 512, bvh=other_bvh
        ) == (), "mismatched surfaces/BVH produced a reflection tree"
    finally:
        allow_beam.set()
        raytrace._trace_reflection_beams = original_beams


def _check_edge_cases():
    # Closely spaced transmissive walls must not be skipped by a fixed advance.
    gap = 5.0e-5
    walls = _quad(
        [(0, -2, -2), (0, 2, -2), (0, 2, 2), (0, -2, 2)], transmission=0.25
    )
    walls += _quad(
        [(gap, -2, -2), (gap, 2, -2), (gap, 2, 2), (gap, -2, 2)],
        transmission=0.25,
    )
    amplitude, hits = raytrace.RayTraceBVH(walls).segment_transmission(
        (-1.0, 0.3, 0.2), (1.0, 0.3, 0.2)
    )
    assert len(hits) == 2 and abs(amplitude - 0.25) < 1.0e-8
    assert abs(hits[1].distance - gap) < 1.0e-7

    # Parallel walls must permit returning to the same surface after a bounce.
    parallel = _quad(
        [(0, -2, -2), (0, 2, -2), (0, 2, 2), (0, -2, 2)],
        absorption=(0, 0, 0), scattering=0.0, transmission=0.0,
    )
    parallel += _quad(
        [(1, -2, -2), (1, 2, -2), (1, 2, 2), (1, -2, 2)],
        absorption=(0, 0, 0), scattering=0.0, transmission=0.0,
    )
    traced = _trace_fixed_directions(
        _speaker((0.5, 0.3, 0.2)), parallel, [[1, 0, 0]], bounces=5
    )
    assert len(traced[0].hits) == 5
    points = [hit.point[0] for hit in traced[0].hits]
    assert np.allclose(points, [1.0, 0.0, 1.0, 0.0, 1.0], atol=1.0e-6)

    # A diffuse reflection must stay on the side the ray arrived from.
    wall = _quad(
        [(0, -2, -2), (0, 2, -2), (0, 2, 2), (0, -2, 2)],
        absorption=(0, 0, 0), scattering=1.0, transmission=0.0,
    )
    scattered = _trace_fixed_directions(
        _speaker((-1.0, 0.3, 0.2)), wall, [[1, 0, 0]] * 32, bounces=1, seed=23
    )
    for ray in scattered:
        hit = ray.hits[0]
        assert hit.diffuse and not hit.transmitted
        assert abs(float(np.linalg.norm(hit.outgoing)) - 1.0) < 1.0e-8
        assert hit.outgoing[0] <= 1.0e-12

    # Reflection/transmission branches conserve expected band energy and
    # transmitted rays continue to later surfaces.
    branch_wall = _quad(
        [(0, -2, -2), (0, 2, -2), (0, 2, 2), (0, -2, 2)],
        absorption=(0.1, 0.2, 0.3), scattering=0.0, transmission=0.2,
    )
    branches = _trace_fixed_directions(
        _speaker((-1.0, 0.3, 0.2)), branch_wall, [[1, 0, 0]] * 400,
        bounces=1, seed=99,
    )
    transmitted = [ray.hits[0] for ray in branches if ray.hits and ray.hits[0].transmitted]
    reflected = [ray.hits[0] for ray in branches if ray.hits and not ray.hits[0].transmitted]
    absorbed = [ray for ray in branches if not ray.hits]
    assert 40 <= len(transmitted) <= 120
    assert 190 <= len(reflected) <= 290
    assert 40 <= len(absorbed) <= 120
    expected_reflection = np.array([0.7, 0.6, 0.5]) / 0.6
    for hit in transmitted:
        assert np.allclose(hit.weight, 1.0)
        assert np.allclose(hit.outgoing, [1.0, 0.0, 0.0])
    for hit in reflected:
        assert np.allclose(hit.weight, expected_reflection)
        assert np.allclose(hit.outgoing, [-1.0, 0.0, 0.0])
    transparent = _quad(
        [(0, -2, -2), (0, 2, -2), (0, 2, 2), (0, -2, 2)],
        absorption=(0, 0, 0), scattering=0.0, transmission=1.0,
    ) + _quad(
        [(1, -2, -2), (1, 2, -2), (1, 2, 2), (1, -2, 2)],
        absorption=(0, 0, 0), scattering=1.0, transmission=0.0,
    )
    continued = _trace_fixed_directions(
        _speaker((-1.0, 0.3, 0.2)), transparent, [[1, 0, 0]], bounces=2
    )
    assert len(continued[0].hits) == 2
    assert continued[0].hits[0].transmitted
    assert continued[0].hits[1].diffuse

    # An opaque re-crossing of an earlier bounce surface blocks the final leg.
    opaque_a = _quad(
        [(0, -2, -2), (0, 2, -2), (0, 2, 2), (0, -2, 2)],
        absorption=(0.1, 0.1, 0.1), scattering=0.0, transmission=0.0,
    )
    opaque_b = _quad(
        [(-1, -2, -2), (-1, 2, -2), (-1, 2, 2), (-1, -2, 2)],
        absorption=(0.1, 0.1, 0.1), scattering=0.0, transmission=0.0,
    )
    source = np.array([-0.5, 0.3, 0.2])
    listener = np.array([0.5, 0.3, 0.2])
    sequence = (0, 2)
    path = renderer._evaluate_image_path(
        source, listener, sequence, opaque_a + opaque_b, allow_transmission=True
    )
    assert path is not None and len(path.points) == 2
    settings = _settings(max_reflections=2)
    blocked = raytrace._path_amplitudes(
        _speaker(source), path, listener, opaque_a + opaque_b, settings,
        raytrace.RayTraceBVH(opaque_a + opaque_b), sequence=sequence,
    )
    assert blocked is None, "opaque final-leg re-crossing was ignored"
    clear_a = _quad(
        [(0, -2, -2), (0, 2, -2), (0, 2, 2), (0, -2, 2)],
        absorption=(0.1, 0.1, 0.1), scattering=0.0, transmission=0.25,
    )
    clear_surfaces = clear_a + opaque_b
    clear_path = renderer._evaluate_image_path(
        source, listener, sequence, clear_surfaces, allow_transmission=True
    )
    clear = raytrace._path_amplitudes(
        _speaker(source), clear_path, listener, clear_surfaces, settings,
        raytrace.RayTraceBVH(clear_surfaces), sequence=sequence,
    )
    assert clear is not None and np.all(np.isfinite(clear))


def _check_cache_keys_speed_and_noise():
    surfaces = _room_surfaces()
    reshaped = [
        renderer.Surface(
            surface.vertices.reshape(-1),
            surface.normal,
            surface.area,
            surface.absorption,
            surface.scattering,
            surface.transmission,
        )
        for surface in surfaces
    ]
    assert raytrace._world_signature(surfaces) != raytrace._world_signature(reshaped)
    bounds = (np.array([-5.0, -5.0, -5.0]), np.array([5.0, 5.0, 5.0]))
    cache = raytrace.RayTraceCache()
    original = raytrace._trace_source_rays
    calls = []
    raytrace._trace_source_rays = lambda *args: (calls.append(args) or original(*args))
    try:
        base = _speaker((0.0, -2.0, 0.0))
        cache.get_rays(base, surfaces, 4, 1, 100.0, 17)
        assert len(calls) == 1
        cache.get_rays(_speaker((0.0, -2.0, 0.0)), surfaces, 4, 1, 100.0, 17)
        assert len(calls) == 1
        cache.get_rays(_speaker((1.0e-7, -2.0, 0.0)), surfaces, 4, 1, 100.0, 17)
        assert len(calls) == 2, "tiny emitter translation reused a quantized key"
        nudged = _speaker((0.0, -2.0, 0.0))
        nudged.blend_acoustics_emitter.power_db += 1.0e-7
        cache.get_rays(nudged, surfaces, 4, 1, 100.0, 17)
        assert len(calls) == 3, "tiny emitter property edit reused a quantized key"
        cache.get_rays(nudged, surfaces, 4, 1, 100.0 + 1.0e-6, 17)
        assert len(calls) == 4, "tiny max-distance edit reused a quantized key"
    finally:
        raytrace._trace_source_rays = original

    assert renderer._speed_of_sound(
        SimpleNamespace(sound_speed=310.0, temperature_c=25.0)
    ) == 310.0
    assert abs(
        renderer._speed_of_sound(SimpleNamespace(temperature_c=25.0))
        - (331.3 + 0.606 * 25.0)
    ) < 1.0e-12
    assert abs(
        renderer._speed_of_sound(
            SimpleNamespace(sound_speed=None, temperature_c=25.0)
        )
        - (331.3 + 0.606 * 25.0)
    ) < 1.0e-12
    slow = _render_impulses(
        _speaker(), np.array([0.0, 0.0, 3.0]), [], None, _settings(),
        speed=300.0, length=4800, channels=2,
    )
    fast = _render_impulses(
        _speaker(), np.array([0.0, 0.0, 3.0]), [], None, _settings(),
        speed=600.0, length=4800, channels=2,
    )
    slow_first = int(np.flatnonzero(np.any(np.abs(slow[0]) > 0.0, axis=1))[0])
    fast_first = int(np.flatnonzero(np.any(np.abs(fast[0]) > 0.0, axis=1))[0])
    assert slow_first > fast_first

    # Noise factories passed through the shared renderer reach echogram fields.
    settings = _settings(diffuse_reverb=True)
    factory_calls = []

    def noise_factory(length, sample_rate, decay, seed):
        factory_calls.append((length, sample_rate, decay, seed))
        t = np.arange(length, dtype=np.float64) / sample_rate
        return np.sin(2.0 * math.pi * 1000.0 * t + seed * 1.0e-3)

    frame = _frame(np.zeros(3))
    _render_impulses(
        _speaker((0.0, -2.0, 0.0)), np.zeros(3), surfaces, bounds, settings,
        length=4800, channels=2, ray_count=32, bounces=3,
        noise_factory=noise_factory,
    )
    renderer._speaker_impulse_response(
        _speaker((0.0, -2.0, 0.0)), frame[0], frame[1], frame[2], frame[3],
        surfaces, bounds, settings, 48000, 4800, 343.0, 17,
        channels=2, noise_factory=noise_factory,
    )
    assert len(factory_calls) == 12, factory_calls
    assert all(call[0] == 4800 and call[1] == 48000 for call in factory_calls)
    first_seeds = {call[3] for call in factory_calls[:6]}
    assert len(first_seeds) == 6, first_seeds


def _check_normalization_alignment():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_cube_add(size=10.0)
    room = bpy.context.object
    material = bpy.data.materials.new("Raytrace Normalization Material")
    room.data.materials.append(material)
    material.blend_acoustics.absorption_low = 0.1
    material.blend_acoustics.absorption_mid = 0.1
    material.blend_acoustics.absorption_high = 0.1
    material.blend_acoustics.scattering = 1.0
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, -2.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = "RAYTRACE"
    settings.duration = 0.1
    settings.sound_speed = 300.0
    settings.sample_rate = "48000"
    settings.channel_layout = "STEREO"
    settings.max_reflections = 0
    settings.diffuse_reverb = True
    settings.air_absorption = False
    settings.normalize = True
    settings.realtime_loop = False
    settings.realtime_gpu = False
    settings.raytrace_rays = 32
    settings.realtime_raytrace_rays = 32
    settings.raytrace_bounces = 3
    settings.realtime_raytrace_bounces = 3
    settings.output_path = "/tmp/opencode/raytrace_normalization.wav"

    source = renderer._generated_signal(48000)
    assert len(source) > 4800
    assert float(np.max(np.abs(source[:4800]))) < 0.8 * float(np.max(np.abs(source)))
    surfaces, bounds = renderer._scene_surfaces(bpy.context.scene, settings.max_surfaces)
    settings.diffuse_reverb = False
    direct_reference = renderer._normalization_reference_peak(
        source, speaker, settings, surfaces, bounds, 48000, seed=17
    )
    settings.diffuse_reverb = True
    energies = raytrace.reference_echogram_band_energies(
        speaker, surfaces, bounds, settings, 48000, 300.0, seed=17
    )
    assert energies is not None and np.any(energies > 0.0)
    masks = renderer._band_masks(len(source), 48000)
    bands = renderer._split_bands(source, masks)
    variance = sum(
        float(np.mean(bands[band] ** 2)) * max(0.0, float(energies[band]))
        for band in range(3)
    )
    expected = max(direct_reference, 4.0 * math.sqrt(max(0.0, variance)))
    actual = renderer._normalization_reference_peak(
        source, speaker, settings, surfaces, bounds, 48000, seed=17
    )
    assert abs(actual - expected) < 1.0e-12, (actual, expected)

    # Offline uses the full decoded source and preview must match its gain.
    result = renderer.render_scene(bpy.context.scene)
    assert not result["warnings"], result["warnings"]
    with wavfile.open(result["path"], "rb") as handle:
        channels = handle.getnchannels()
        frames = handle.getnframes()
        raw = handle.readframes(frames)
    assert channels == 2 and frames == 4800, (channels, frames)
    offline = np.frombuffer(raw, dtype="<i2").reshape(-1, channels).astype(
        np.float64
    ) / 32767.0
    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    assert state is not None and state.active
    deadline = time.monotonic() + 30.0
    while state._convolution_future is not None and time.monotonic() < deadline:
        state.update()
        time.sleep(0.01)
    state.update()
    assert state._convolution_future is None
    record = state._convolution_records[0]
    assert "error" not in record, record
    preview = np.asarray(record["sound"].data(), dtype=np.float64)
    assert preview.shape[1] == 2 and len(preview) >= len(offline)
    difference = float(np.sqrt(np.mean((preview[: len(offline)] - offline) ** 2)))
    assert difference < 0.001, difference
    assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}


def _check_beam_reflection_tree():
    surfaces = _room_surfaces()
    source = np.array([0.3, -2.0, 0.2])
    listener = np.array([1.7, 1.4, 0.9])
    bvh = raytrace.RayTraceBVH(surfaces)
    beams = raytrace._trace_reflection_beams(
        source, surfaces, bvh, 2, 512, 17
    )
    assert beams, "beam reflection tree was empty"
    sequences = {beam.sequence for beam in beams}
    assert len(sequences) == len(beams)
    assert any(len(sequence) == 2 for sequence in sequences)
    for beam in beams:
        assert beam.sequence
        assert np.all(np.isfinite(beam.apex))
        assert np.all(np.isfinite(beam.polygon))
        assert 3 <= len(beam.polygon) <= raytrace._MAX_BEAM_POLYGON_VERTICES
        assert beam.planes
        assert np.all(np.isfinite(np.asarray(beam.planes)))
        plane_normal = surfaces[beam.sequence[-1]].normal
        offsets = beam.polygon @ plane_normal
        assert np.max(np.abs(offsets - offsets[0])) < 1.0e-6

    # Every validated image path in a two-bounce cube must be represented by
    # a beam cone containing the listener.  The beam tree is a strict subset
    # of the full sequence product and rejects non-geometric branches early.
    brute = set()
    for depth in (1, 2):
        for sequence in itertools.product(
            range(len(surfaces)), repeat=depth
        ):
            if any(
                sequence[index] == sequence[index + 1]
                for index in range(depth - 1)
            ):
                continue
            path = renderer._evaluate_image_path(
                source, listener, sequence, surfaces, allow_transmission=True
            )
            if path is not None:
                brute.add(sequence)
    assert brute
    selected = set()
    for beam in beams:
        if raytrace._point_in_beam(beam.apex, beam.planes, listener):
            path = renderer._evaluate_image_path(
                source, listener, beam.sequence, surfaces,
                allow_transmission=True,
            )
            if path is not None:
                selected.add(beam.sequence)
    assert brute <= selected, brute - selected
    assert len(beams) < sum(
        1
        for depth in (1, 2)
        for sequence in itertools.product(
            range(len(surfaces)), repeat=depth
        )
        if not any(
            sequence[index] == sequence[index + 1]
            for index in range(depth - 1)
        )
    )

    # Malformed surfaces must never enter a reflection sequence, and the
    # work budget bounds node count.
    malformed = renderer.Surface(
        np.full((3, 3), np.nan),
        np.array([1.0, 0.0, 0.0]),
        1.0,
        np.array([0.1, 0.1, 0.1]),
        0.1,
        0.0,
    )
    mixed = [malformed] + surfaces
    mixed_bvh = raytrace.RayTraceBVH(mixed)
    mixed_beams = raytrace._trace_reflection_beams(
        source, mixed, mixed_bvh, 2, 64, 17
    )
    assert len(mixed_beams) <= 64
    assert all(0 not in beam.sequence for beam in mixed_beams)
    assert raytrace._trace_reflection_beams(
        source, surfaces, bvh, 0, 512, 17
    ) == ()
    assert raytrace._trace_reflection_beams(
        source, surfaces, bvh, 2, 0, 17
    ) == ()

    # The cached solution tree is reused across listener-only renders, but
    # invalidated by world geometry/material or reflection-setting changes.
    cache = raytrace.RayTraceCache()
    obj = _speaker(tuple(source))
    settings = _settings(
        max_reflections=2, max_reflection_paths=512, diffuse_reverb=False
    )
    original_trace = raytrace._trace_reflection_beams
    calls = []

    def counting_trace(*args, **kwargs):
        calls.append(args)
        return original_trace(*args, **kwargs)

    raytrace._trace_reflection_beams = counting_trace
    try:
        arrivals_a = raytrace._arrivals(
            obj, listener, surfaces, settings, cache.get_world(surfaces),
            cache=cache,
        )
        assert len(calls) == 1
        assert len(arrivals_a) > 1
        raytrace._arrivals(
            obj, np.array([-2.0, 1.5, -1.0]), surfaces, settings,
            cache.get_world(surfaces), cache=cache,
        )
        assert len(calls) == 1, "listener-only update rebuilt reflection tree"
        raytrace._arrivals(
            _speaker((0.4, -2.0, 0.2)), listener, surfaces, settings,
            cache.get_world(surfaces), cache=cache,
        )
        assert len(calls) == 2, "source move reused stale reflection tree"

        changed = []
        for index, surface in enumerate(surfaces):
            absorption = surface.absorption.copy()
            if index == 0:
                absorption[:] = 0.8
            changed.append(
                renderer.Surface(
                    surface.vertices.copy(), surface.normal.copy(),
                    surface.area, absorption, surface.scattering,
                    surface.transmission,
                )
            )
        raytrace._arrivals(
            obj, listener, changed, settings, cache.get_world(changed),
            cache=cache,
        )
        assert len(calls) == 3, "material edit reused stale reflection tree"
        cache.get_reflections(obj, changed, 1, 512, bvh=cache.get_world(changed))
        assert len(calls) == 4, "reflection depth edit reused stale tree"
    finally:
        raytrace._trace_reflection_beams = original_trace


def _check_bvh_hardening_and_gpu():
    from blend_acoustics import gpu_accel

    good = _quad(
        [(0, -2, -2), (0, 2, -2), (0, 2, 2), (0, -2, 2)],
        absorption=(0.1, 0.1, 0.1), scattering=0.0, transmission=0.0,
    )
    malformed = [
        renderer.Surface(
            np.full((3, 3), np.nan),
            np.array([1.0, 0.0, 0.0]),
            1.0,
            np.array([0.1, 0.1, 0.1]),
            0.0,
            0.0,
        ),
        renderer.Surface(
            np.array([[0.0, 2.0, -2.0], [0.0, 2.0, 2.0], [0.0, 4.0, 2.0]]),
            np.array([np.inf, 0.0, 0.0]),
            1.0,
            np.array([0.1, 0.1, 0.1]),
            0.0,
            0.0,
        ),
        renderer.Surface(
            np.zeros((3, 3)),
            np.array([1.0, 0.0, 0.0]),
            0.0,
            np.array([0.1, 0.1, 0.1]),
            0.0,
            0.0,
        ),
        renderer.Surface(
            np.array([[0.0, -2.0, -2.0], [0.0, 2.0, -2.0], [0.0, 2.0, 2.0]]),
            np.array([1.0, 0.0, 0.0]),
            1.0,
            np.array([np.nan, 0.1, 0.1]),
            0.0,
            0.0,
        ),
        renderer.Surface(
            np.array([[0.0, -2.0, -2.0], [0.0, 2.0, -2.0], [0.0, 2.0, 2.0]]),
            np.array([1.0, 0.0, 0.0]),
            1.0,
            np.array([0.1, 0.1, 0.1]),
            float("inf"),
            0.0,
        ),
    ]
    surfaces = malformed + good
    bvh = raytrace.RayTraceBVH(surfaces)
    assert len(bvh.nodes) > 0
    hit = bvh.ray_cast((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), max_distance=5.0)
    assert hit is not None and hit.index >= len(malformed)
    assert hit.index < len(surfaces)
    assert abs(hit.distance - 1.0) < 1.0e-8
    assert bvh.ray_cast((np.nan, 0.0, 0.0), (1.0, 0.0, 0.0)) is None
    assert bvh.ray_cast((-1.0, 0.0, 0.0), (0.0, 0.0, 0.0)) is None
    assert bvh.ray_cast((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), np.nan) is None
    assert bvh.segment_transmission((np.nan, 0.0, 0.0), (1.0, 0.0, 0.0)) == (0.0, [])
    amplitude, hits = bvh.segment_transmission(
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), float("inf")
    )
    assert amplitude == 0.0 and len(hits) == 1

    # The GPU triangle stream must not expose triangles the CPU BVH skipped.
    triangles = bvh.gpu_triangles()
    assert triangles is not None and triangles.shape == (len(surfaces), 3, 3)
    assert np.all(triangles[: len(malformed)] == 0.0)
    assert np.allclose(triangles[len(malformed)], good[0].vertices)

    origins = np.array([[-1.0, 0.0, 0.0]] * 4)
    directions = np.array([[1.0, 0.0, 0.0]] * 4)
    maximum = np.full(4, 5.0)
    ignored = np.full(4, -1, dtype=np.int64)
    gpu_result = gpu_accel.ray_cast_batch(
        origins, directions, maximum, ignored, triangles
    )
    if gpu_result is not None:
        distances, indices = gpu_result
        assert np.all(indices >= len(malformed))
        assert np.all(np.abs(distances - 1.0) < 1.0e-5)
    assert gpu_accel.ray_cast_batch(
        origins, directions, maximum, ignored, triangles[:0]
    ) is None
    assert gpu_accel.ray_cast_batch(
        origins, np.full_like(directions, np.nan), maximum, ignored, triangles
    ) is None
    worker_result = {}

    def worker():
        worker_result["value"] = gpu_accel.ray_cast_batch(
            origins, directions, maximum, ignored, triangles
        )

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert worker_result["value"] is None

    # A GPU broad-phase hit must agree with the CPU BVH on a simple surface.
    if gpu_result is not None:
        fixed = [[1.0, 0.0, 0.0]] * 4
        original_sampler = raytrace._sample_directions
        raytrace._sample_directions = lambda *_args, **_kwargs: [
            np.asarray(value, dtype=np.float64).copy() for value in fixed
        ]
        try:
            obj = _speaker((-1.0, 0.0, 0.0))
            cpu_rays = raytrace._trace_source_rays(
                bvh, obj, 4, 1, 100.0, 17, use_gpu=False
            )
            gpu_rays = raytrace._trace_source_rays(
                bvh, obj, 4, 1, 100.0, 17, use_gpu=True
            )
        finally:
            raytrace._sample_directions = original_sampler
        assert len(cpu_rays) == len(gpu_rays) == 4
        for cpu_ray, gpu_ray in zip(cpu_rays, gpu_rays):
            assert len(cpu_ray.hits) == len(gpu_ray.hits) == 1
            assert cpu_ray.hits[0].surface_index == gpu_ray.hits[0].surface_index
            assert abs(
                cpu_ray.hits[0].travel_distance - gpu_ray.hits[0].travel_distance
            ) < 1.0e-8

    # A forced GPU miss must fall back to the valid CPU BVH hit.
    original_ray_cast_batch = gpu_accel.ray_cast_batch
    gpu_accel.ray_cast_batch = lambda origins, directions, maximum, ignored, triangles: (
        np.zeros(len(origins)), np.full(len(origins), -1, dtype=np.int64)
    )
    try:
        states = [{
            "current": np.array([-1.0, 0.0, 0.0]),
            "direction": np.array([1.0, 0.0, 0.0]),
            "travelled": 0.0,
            "ignored": None,
        }]
        hits = raytrace._batch_ray_cast(
            bvh, states, [0], 5.0, bvh.gpu_triangles()
        )
        assert hits[0] is not None and hits[0].index >= len(malformed)
        assert abs(hits[0].distance - 1.0) < 1.0e-8
    finally:
        gpu_accel.ray_cast_batch = original_ray_cast_batch

    # Invalid limits must return empty/bounded results instead of allocating.
    obj = _speaker((-1.0, 0.0, 0.0))
    assert raytrace._trace_source_rays(bvh, obj, 0, 1, 100.0, 17) == []
    assert raytrace._trace_source_rays(bvh, obj, 4, 0, 100.0, 17) == []
    assert raytrace._trace_source_rays(bvh, obj, 4, 1, np.inf, 17) == []
    assert renderer._bounded_reflection_request(
        10**9, 10**9, 10**9
    ) == (
        renderer._MAX_REFLECTION_SURFACES,
        renderer._MAX_REFLECTION_DEPTH,
        renderer._MAX_REFLECTION_PATHS,
    )
    assert renderer._reflection_sequences(-4, 4, 8) == []
    assert renderer._reflection_sequences(4, 0, 8) == []
    assert renderer._reflection_sequences(4, 4, 0) == []

    # A failed BVH construction or trace must leave the cache recoverable.
    original_bvh = raytrace.RayTraceBVH
    state = {"fail": True}

    class FlakyBVH(original_bvh):
        def __init__(self, *args, **kwargs):
            if state["fail"]:
                raise RuntimeError("simulated BVH failure")
            super().__init__(*args, **kwargs)

    raytrace.RayTraceBVH = FlakyBVH
    try:
        cache = raytrace.RayTraceCache()
        empty_world = cache.get_world(good)
        assert empty_world.nodes == []
        state["fail"] = False
        repaired = cache.get_world(good)
        assert repaired.nodes
        assert repaired.ray_cast((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), 5.0) is not None
    finally:
        raytrace.RayTraceBVH = original_bvh

    original_trace = raytrace._trace_source_rays
    trace_calls = []

    def flaky_trace(*args, **kwargs):
        trace_calls.append(1)
        if len(trace_calls) == 1:
            raise RuntimeError("simulated trace failure")
        return original_trace(*args, **kwargs)

    raytrace._trace_source_rays = flaky_trace
    try:
        cache = raytrace.RayTraceCache()
        obj = _speaker((-1.0, 0.0, 0.0))
        assert cache.get_rays(obj, good, 4, 1, 100.0, 17, use_gpu=False) == []
        assert len(trace_calls) == 1
        cache.get_rays(obj, good, 4, 1, 100.0, 17, use_gpu=False)
        assert len(trace_calls) == 2
        cache.get_rays(obj, good, 4, 1, 100.0, 17, use_gpu=False)
        assert len(trace_calls) == 2
    finally:
        raytrace._trace_source_rays = original_trace


def _check_offline_preview_integration():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, -2.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = "RAYTRACE"
    settings.duration = 0.35
    settings.sample_rate = "48000"
    settings.channel_layout = "STEREO"
    settings.max_reflections = 0
    settings.diffuse_reverb = False
    settings.air_absorption = False
    settings.normalize = True
    settings.realtime_loop = False
    settings.realtime_gpu = False
    settings.raytrace_rays = 16
    settings.realtime_raytrace_rays = 16
    settings.raytrace_bounces = 2
    settings.realtime_raytrace_bounces = 2
    settings.output_path = "/tmp/opencode/raytrace_integration.wav"

    result = renderer.render_scene(bpy.context.scene)
    assert not result["warnings"], result["warnings"]
    with wavfile.open(result["path"], "rb") as handle:
        channels = handle.getnchannels()
        frames = handle.getnframes()
        raw = handle.readframes(frames)
    assert channels == 2 and frames == 16800, (channels, frames)
    offline = np.frombuffer(raw, dtype="<i2").reshape(-1, channels).astype(
        np.float64
    ) / 32767.0
    assert np.any(offline)

    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    assert state is not None and state.active
    deadline = time.monotonic() + 30.0
    while state._convolution_future is not None and time.monotonic() < deadline:
        state.update()
        time.sleep(0.01)
    state.update()
    assert state._convolution_future is None, "RAYTRACE preview worker did not finish"
    assert state._convolution_records, "RAYTRACE preview produced no graph"
    record = state._convolution_records[0]
    assert "error" not in record, record
    preview = np.asarray(record["sound"].data(), dtype=np.float64)
    assert preview.shape[1] == 2 and len(preview) >= len(offline)
    difference = float(np.sqrt(np.mean((preview[: len(offline)] - offline) ** 2)))
    assert difference < 0.001, difference
    assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}


def main():
    blend_acoustics.register()
    try:
        _check_bvh_and_transmission()
        _check_material_and_air()
        _check_echogram_and_causality()
        _check_cache_reuse_and_invalidation()
        _check_edge_cases()
        _check_cache_keys_speed_and_noise()
        _check_concurrent_cache_publication()
        _check_normalization_alignment()
        _check_beam_reflection_tree()
        _check_bvh_hardening_and_gpu()
        _check_offline_preview_integration()
        print("RAYTRACE BVH, ECHOGRAM, CACHE, AND RENDER TEST PASSED")
    finally:
        if realtime._state is not None:
            try:
                bpy.ops.blend_acoustics.stop()
            except Exception:
                pass
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

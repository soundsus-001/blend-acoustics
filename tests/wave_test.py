"""Focused regressions for the experimental 3D WAVE backend."""

import math
import os
import sys
import time
import wave as wavfile
from types import SimpleNamespace

import bpy
import numpy as np


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics import renderer, realtime, wave


def _check_grid_and_materials():
    origin, dx, dimensions = wave._fit_grid(
        np.array([-2.0, -3.0, -1.0]),
        np.array([4.0, 5.0, 2.0]),
        1024,
    )
    assert math.prod(dimensions) <= 1024
    assert all(size >= 8 for size in dimensions)
    assert np.all(origin <= np.array([-2.0, -3.0, -1.0]))
    assert np.all(origin + np.asarray(dimensions) * dx >= np.array([4.0, 5.0, 2.0]))

    coupling = wave._transmission_coupling(np.array([0.0, 0.01, 0.25, 1.0]))
    assert coupling[0] == 0.0 and coupling[-1] == 1.0
    assert np.all(np.diff(coupling) >= 0.0)

    settings = SimpleNamespace(air_absorption=True, air_absorption_strength=1.0)
    rates = [wave._air_damping_rate(settings, 343.0, band) for band in range(3)]
    assert rates[0] < rates[1] < rates[2]


def _check_wall_transmission():
    """A sound-hard wall blocks; increasing transmission admits energy."""
    c = 343.0
    dx = 1.0
    origin = np.zeros(3)
    dimensions = (16, 8, 8)
    base_min = np.zeros(3)
    base_max = np.array([16.0, 8.0, 8.0])
    source = np.array([2.0, 4.0, 4.0])
    listener = np.array([8.0, 4.0, 4.0])
    dt = wave._CFL * dx / c
    steps = int(
        math.ceil(6.0 / c / dt + 8.0 * wave._PULSE_SIGMA_STEPS + 30)
    ) + 1
    settings = SimpleNamespace(air_absorption=False, air_absorption_strength=0.0)

    def surfaces(transmission):
        a = np.array([5.0, 0.0, 0.0])
        b = np.array([5.0, 8.0, 0.0])
        c1 = np.array([5.0, 8.0, 8.0])
        d = np.array([5.0, 0.0, 8.0])
        result = []
        for points in ((a, b, c1), (a, c1, d)):
            cross = np.cross(points[1] - points[0], points[2] - points[0])
            result.append(
                renderer.Surface(
                    np.asarray(points),
                    cross / np.linalg.norm(cross),
                    0.5 * np.linalg.norm(cross),
                    np.array([0.1] * 3),
                    0.0,
                    transmission,
                )
            )
        return result

    def peak(transmission):
        wall, absorption, wall_transmission, _ = wave._voxelize_surfaces(
            surfaces(transmission), origin, dx, dimensions
        )
        sponge = wave._sponge_rates(origin, dx, dimensions, base_min, base_max, c)
        trace = wave._simulate_band(
            origin, dx, dimensions, dt, steps, wall, absorption,
            wall_transmission, 1, c, settings, source, listener, sponge,
        )
        trace = wave._compensate_source_pulse_delay(trace)
        trace[np.arange(len(trace)) * dt < 6.0 / c] = 0.0
        assert np.all(np.isfinite(trace))
        return float(np.max(np.abs(trace)))

    blocked = peak(0.0)
    partial = peak(0.25)
    transparent = peak(1.0)
    assert blocked <= 1.0e-12, blocked
    assert partial > 0.0, partial
    assert transparent > partial, (partial, transparent)


def _check_distance_calibration():
    """Check calibrated spreading on several explicitly coarse grids."""
    c = 343.0
    settings = SimpleNamespace(air_absorption=False, air_absorption_strength=0.0)
    for dx in (0.5, 1.0, 2.0):
        calibration = wave._free_space_calibration(dx, c, c)
        values = []
        for distance in (2.0, 4.0, 8.0):
            dt = wave._CFL * dx / c
            side = 64
            origin = np.zeros(3)
            dimensions = (side, side, side)
            source = np.array([side * dx * 0.25] * 3)
            listener = source + np.array([distance, 0.0, 0.0])
            steps = int(
                math.ceil(distance / c / dt + 8.0 * wave._PULSE_SIGMA_STEPS + 24)
            ) + 1
            wall = np.zeros(dimensions, dtype=bool)
            absorption = np.zeros((3,) + dimensions)
            transmission = np.zeros(dimensions)
            sponge = np.zeros(dimensions)
            trace = wave._simulate_band(
                origin, dx, dimensions, dt, steps, wall, absorption,
                transmission, 1, c, settings, source, listener, sponge,
            )
            pulse_center = 4.0 * wave._PULSE_SIGMA_STEPS * dt
            arrival = distance / c + pulse_center
            tolerance = (4.0 * wave._PULSE_SIGMA_STEPS + 4.0) * dt
            time_values = np.arange(steps) * dt
            window = (time_values >= arrival - tolerance) & (
                time_values <= arrival + tolerance
            )
            peak = float(np.max(np.abs(trace[window])))
            values.append(calibration * distance * peak)
        # This is a calibration sanity check, not full-bandwidth accuracy.
        # Coarse grids retain a wider tolerance than resolved grids.
        assert all(0.65 < value < 1.05 for value in values), (dx, values)
        print("WAVE DISTANCE CALIBRATION", dx, values, flush=True)


def _check_directivity_parity():
    forward = np.array([0.0, 0.0, -1.0])
    for mode in ("POINT", "SPOT", "AREA", "LASER"):
        props = SimpleNamespace(
            mode=mode,
            beam_angle=math.radians(60.0),
            blend=0.25,
            divergence=math.radians(3.0),
        )
        if mode in {"AREA", "SPOT"}:
            # Exercise the zero-angle laser special case as well as a cone.
            props.beam_angle = 0.0
        for degrees in (0.0, 1.0, 10.0, 30.0, 60.0, 90.0, 180.0):
            angle = math.radians(degrees)
            direction = np.array([math.sin(angle), 0.0, -math.cos(angle)])
            expected = renderer._directivity(props, forward, direction)
            actual = wave._directivity_gain(props, forward, direction)
            assert abs(expected - actual) < 1.0e-12, (mode, degrees, expected, actual)
        if mode != "POINT":
            assert wave._directivity_gain(props, forward, np.zeros(3)) == 0.0
            assert renderer._directivity(props, forward, np.zeros(3)) == 0.0


def _check_public_render():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    settings = bpy.context.scene.blend_acoustics
    settings.acoustic_backend = "WAVE"
    settings.sample_rate = "48000"
    settings.channel_layout = "STEREO"
    settings.duration = 0.1
    settings.wave_max_seconds = 0.1
    settings.air_absorption = False
    settings.diffuse_reverb = False
    settings.max_reflections = 0
    settings.normalize = False

    # Keep the grid fixed while changing distance.  This isolates the physical
    # spreading test from the intentional grid-size changes in open scenes.
    bounds = (
        np.array([-16.0, -16.0, -16.0]),
        np.array([16.0, 16.0, 16.0]),
    )
    source_bands = [np.zeros(16, dtype=np.float64) for _ in range(3)]
    forward = np.array([0.0, 0.0, -1.0])
    right = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, 1.0, 0.0])
    peaks = []
    rate = 48000
    for distance in (1.0, 2.0, 4.0):
        listener = np.array([distance, 0.0, 0.0])
        impulses = wave.render_wave_speaker(
            speaker,
            listener,
            forward,
            right,
            up,
            [],
            bounds,
            settings,
            source_bands,
            rate,
            4800,
            343.0,
            17,
            convolve_source=False,
            channels=2,
            max_cells=16384,
            max_seconds=0.1,
        )
        arrival = distance / 343.0
        first_expected = int(math.floor(arrival * rate))
        distance_peaks = []
        for trace in impulses:
            assert trace.shape == (4800, 2)
            assert np.all(np.isfinite(trace))
            # The public renderer, not merely the internal simulation, must
            # suppress every sample before the physical direct arrival.
            assert not np.any(trace[:first_expected]), distance
            active = np.any(np.abs(trace) > 1.0e-12, axis=1)
            indices = np.flatnonzero(active)
            assert len(indices), (distance, trace.shape)
            assert abs(int(indices[0]) / rate - arrival) <= 3.0 / rate
            distance_peaks.append(float(np.max(np.abs(trace))))
        peaks.append(max(distance_peaks))

    # A resolved, fixed grid should retain approximate spherical spreading.
    # Coarse grids are deliberately not asserted to be full-bandwidth accurate.
    assert 0.35 < peaks[1] / peaks[0] < 0.65, peaks
    assert 0.15 < peaks[2] / peaks[0] < 0.35, peaks

    # Frequency-dependent air damping must affect the band impulse responses.
    # Use a high strength and a longer path to make the effect numerically clear.
    settings.air_absorption = True
    settings.air_absorption_strength = 10.0
    band_impulses = wave.render_wave_speaker(
        speaker,
        np.array([8.0, 0.0, 0.0]),
        forward,
        right,
        up,
        [],
        bounds,
        settings,
        source_bands,
        rate,
        9600,
        343.0,
        17,
        convolve_source=False,
        channels=2,
        max_cells=16384,
        max_seconds=0.2,
    )
    band_energy = [float(np.sum(trace * trace)) for trace in band_impulses]
    assert band_energy[0] > band_energy[1] > band_energy[2] > 0.0, band_energy

    # The shared impulse contract must preserve every requested output channel.
    settings.air_absorption = False
    for channels in (6, 8):
        multichannel = wave.render_wave_speaker(
            speaker,
            np.array([1.0, 0.0, 0.0]),
            forward,
            right,
            up,
            [],
            bounds,
            settings,
            source_bands,
            rate,
            4800,
            343.0,
            17,
            convolve_source=False,
            channels=channels,
            max_cells=16384,
            max_seconds=0.1,
        )
        for trace in multichannel:
            assert trace.shape == (4800, channels)
            assert np.all(np.isfinite(trace))
        assert any(np.any(trace) for trace in multichannel)


def _check_corner_response():
    """WAVE remains causal and produces a response around a shadowing corner."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (-2.0, 3.0, 0.0)
    bpy.context.view_layer.update()
    settings = bpy.context.scene.blend_acoustics
    settings.air_absorption = False
    settings.diffuse_reverb = False
    settings.max_reflections = 0
    settings.normalize = False

    def quad(vertices):
        a, b, c, d = (np.asarray(vertex, dtype=np.float64) for vertex in vertices)
        result = []
        for points in ((a, b, c), (a, c, d)):
            cross = np.cross(points[1] - points[0], points[2] - points[0])
            result.append(
                renderer.Surface(
                    np.asarray(points), cross / np.linalg.norm(cross),
                    0.5 * np.linalg.norm(cross), np.array([0.1] * 3), 0.1, 0.0,
                )
            )
        return result

    surfaces = quad([(0, 0, -2), (0, 4, -2), (0, 4, 2), (0, 0, 2)])
    surfaces += quad([(0, 0, -2), (4, 0, -2), (4, 0, 2), (0, 0, 2)])
    source = np.array(tuple(speaker.matrix_world.translation))
    listener = np.array([3.0, -2.0, 0.0])
    paths = renderer._diffraction_paths(source, listener, surfaces)
    assert paths, "the geometric reference must identify the corner edge"
    edge_arrival = min(path.distance for path in paths) / 343.0
    direct_arrival = float(np.linalg.norm(listener - source)) / 343.0
    bounds = (np.array([-2.0, -2.0, -2.0]), np.array([4.0, 4.0, 2.0]))
    start = time.monotonic()
    impulses = wave.render_wave_speaker(
        speaker, listener, np.array([0.0, 0.0, -1.0]),
        np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
        surfaces, bounds, settings, [np.zeros(16) for _ in range(3)],
        48000, 4800, 343.0, 17, convolve_source=False, channels=2,
        max_cells=16384, max_seconds=0.1,
    )
    print("WAVE CORNER SECONDS", time.monotonic() - start, flush=True)
    # FDTD has a grid-dependent pulse width.  Require causality and energy in
    # the expected edge-arrival neighbourhood, not an exact delta arrival.
    window = slice(max(0, int((edge_arrival - 0.005) * 48000)),
                   int((edge_arrival + 0.01) * 48000))
    for trace in impulses:
        assert np.all(np.isfinite(trace))
        assert not np.any(trace[:int(direct_arrival * 48000)])
        assert np.any(trace[window]), (edge_arrival, trace.shape)


def _check_offline_preview_integration():
    """Exercise WAVE through WAV rendering and asynchronous preview."""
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
    settings.acoustic_backend = "WAVE"
    settings.wave_max_cells = 4096
    # Offline rendering deliberately retains the requested output duration;
    # this smaller value only limits the subsequent preview simulation.
    settings.wave_max_seconds = 0.05
    settings.duration = 0.35
    settings.sample_rate = "48000"
    settings.channel_layout = "STEREO"
    settings.max_reflections = 0
    settings.diffuse_reverb = False
    settings.air_absorption = False
    # Exercise the same fixed-reference normalization in both public paths.
    settings.normalize = True
    settings.realtime_loop = False
    settings.realtime_gpu = False
    settings.output_path = "/tmp/opencode/wave_integration_permanent.wav"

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

    settings.wave_max_seconds = 0.35
    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    assert state is not None and state.active
    deadline = time.monotonic() + 30.0
    while state._convolution_future is not None and time.monotonic() < deadline:
        state.update()
        time.sleep(0.01)
    state.update()
    assert state._convolution_future is None, "WAVE preview worker did not finish"
    assert state._convolution_records, "WAVE preview produced no graph"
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
        _check_grid_and_materials()
        _check_wall_transmission()
        _check_distance_calibration()
        _check_directivity_parity()
        _check_public_render()
        _check_corner_response()
        _check_offline_preview_integration()
        print("WAVE PHYSICS AND RENDER TEST PASSED")
    finally:
        if realtime._state is not None:
            try:
                bpy.ops.blend_acoustics.stop()
            except Exception:
                pass
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

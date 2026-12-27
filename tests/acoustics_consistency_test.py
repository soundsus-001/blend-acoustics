"""Regression tests for shared WAV/preview acoustics and listener controls."""

import math
import os
import sys
import time
import wave

import bpy
import numpy as np


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics import cycles, realtime
import blend_acoustics.renderer as renderer


def _clear_objects():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def _read_wav(path):
    with wave.open(path, "rb") as handle:
        channels = handle.getnchannels()
        raw = handle.readframes(handle.getnframes())
    return np.frombuffer(raw, dtype="<i2").reshape(-1, channels).astype(np.float64) / 32767.0


def _settle_preview(state, timeout=30.0):
    """Drain queued physics work before inspecting the audible graph."""
    deadline = time.monotonic() + timeout
    while (
        state._deferred_rebuild is not None
        or state._convolution_future is not None
        or state._pending_convolution is not None
    ):
        if time.monotonic() > deadline:
            raise AssertionError("preview worker did not settle")
        state.update()
        time.sleep(0.003)
    state.update()
    time.sleep(0.12)
    state._update_convolution_fades()


def _check_surround_and_render_match():
    _clear_objects()
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (1.0, 0.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.duration = 0.5
    settings.max_reflections = 0
    settings.diffuse_reverb = False
    settings.normalize = False
    settings.realtime_loop = False
    settings.realtime_gpu = False
    settings.air_absorption = False

    for layout, expected in (("STEREO", 2), ("SURROUND_5_1", 6), ("SURROUND_7_1", 8)):
        settings.channel_layout = layout
        assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
        state = realtime._state
        assert state.channels == expected
        assert state.convolution_sounds
        sound = state.convolution_sounds[0]
        assert sound.specs[1] == expected
        data = np.asarray(sound.data())
        assert data.ndim == 2 and data.shape[1] == expected
        rms = np.sqrt(np.mean(data * data, axis=0))
        # Adjacent-speaker panning intentionally leaves unused channels silent.
        # A source on the right must feed the right/rear-right pair, not just
        # become two separated stereo channels.
        assert np.count_nonzero(rms > 1.0e-8) >= min(2, expected - 1), (layout, rms)
        if expected > 2:
            assert rms[3] > 1.0e-8, "LFE must contain low-band energy"
            assert rms[1] + rms[5] + (rms[7] if expected == 8 else 0.0) > 0.0
        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}

    # Compare native preview convolution with the actual WAV renderer, not just
    # with a second copy of the same Python calculation.
    settings.channel_layout = "SURROUND_5_1"
    settings.output_path = "/tmp/opencode/blend_acoustics_consistency.wav"
    result = renderer.render_scene(bpy.context.scene)
    offline = _read_wav(result["path"])
    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    preview = np.asarray(state.convolution_sounds[0].data())[: len(offline)]
    assert preview.shape == offline.shape
    difference = np.sqrt(np.mean((preview - offline) ** 2))
    assert difference < 0.001, difference
    assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}


def _check_listener_distance_and_air():
    _clear_objects()
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (1.0, 0.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.duration = 0.2
    settings.max_reflections = 0
    settings.diffuse_reverb = False
    settings.normalize = False
    settings.realtime_loop = True
    settings.realtime_gpu = False
    settings.channel_layout = "STEREO"
    settings.air_absorption = False
    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    direct_handle = state.voices[0][1]
    initial_volume = direct_handle.volume
    assert initial_volume > 0.0

    listener.location = (0.0, -200.0, 0.0)
    state.update()
    assert state.voices[0][1] == direct_handle
    assert np.allclose(state.device.listener_location, (0.0, -200.0, 0.0))
    assert 0.0 < direct_handle.volume < initial_volume * 0.02

    # An enabled explicit listener wins even when viewport listening is enabled.
    original_viewport = renderer._viewport_listener_transform
    try:
        settings.use_viewport_listener = True
        renderer._viewport_listener_transform = lambda: (
            (0.0, 0.0, 0.0),
            listener.matrix_world.to_quaternion(),
        )
        state.update()
        assert np.allclose(state.device.listener_location, (0.0, -200.0, 0.0))
    finally:
        renderer._viewport_listener_transform = original_viewport

    # With no explicit listener or viewport, the scene camera is the listener.
    settings.listener_object = None
    settings.use_viewport_listener = False
    camera_data = bpy.data.cameras.new("Consistency Test Camera")
    camera = bpy.data.objects.new("Consistency Test Camera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    camera.location = (0.0, -300.0, 0.0)
    bpy.context.scene.camera = camera
    state.update()
    assert np.allclose(state.device.listener_location, (0.0, -300.0, 0.0))

    # Return to an explicit listener and verify both air settings end to end.
    bpy.context.scene.camera = None
    settings.listener_object = listener
    listener.location = (0.0, 0.0, 0.0)
    speaker.location = (0.0, -200.0, 0.0)
    settings.air_absorption = False
    state.update()
    _settle_preview(state)
    air_off = direct_handle.volume
    settings.air_absorption = True
    settings.air_absorption_strength = 1.0
    state.update()
    _settle_preview(state)
    air_on = direct_handle.volume
    assert 0.0 < air_on < air_off
    settings.air_absorption_strength = 0.0
    state.update()
    _settle_preview(state)
    assert abs(direct_handle.volume - air_off) < 1.0e-6
    assert not state.reverb_voices, "An open world must not create a diffuse tail"
    assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}


def _check_reverb_air_absorption():
    _clear_objects()
    bpy.ops.mesh.primitive_cube_add(size=10.0)
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, -2.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.max_reflections = 0
    settings.diffuse_reverb = True
    settings.air_absorption = False
    settings.air_absorption_strength = 1.0
    surfaces, bounds = renderer._scene_surfaces(bpy.context.scene, 64)
    frame = renderer._listener_frame(bpy.context.scene)
    arguments = (
        speaker,
        frame[0],
        frame[1],
        frame[2],
        frame[3],
        surfaces,
        bounds,
        settings,
        48000,
        48000,
        343.0,
        17,
    )
    off = renderer._speaker_impulse_response(*arguments, channels=2)
    settings.air_absorption = True
    on = renderer._speaker_impulse_response(*arguments, channels=2)
    # The direct impulse is at the beginning; this region isolates the tail.
    late = slice(24000, None)
    off_energy = sum(float(np.sum(band[late] ** 2)) for band in off)
    on_energy = sum(float(np.sum(band[late] ** 2)) for band in on)
    assert on_energy < off_energy * 0.99, (off_energy, on_energy)


def _check_tail_boundedness():
    _clear_objects()
    bpy.ops.mesh.primitive_cube_add(size=10.0)
    room = bpy.context.object
    room.data.materials.append(bpy.data.materials.new("Tail Test Material"))
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, -2.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.duration = 0.5
    settings.max_reflections = 0
    settings.max_transmission_bounces = 0
    settings.diffuse_reverb = True
    settings.air_absorption = False
    settings.normalize = False
    settings.air_absorption = False

    surfaces, bounds = renderer._scene_surfaces(bpy.context.scene, 256)
    decay, tail_ratio = renderer._tail_parameters(surfaces, bounds, 1)
    assert 0.0 < tail_ratio <= renderer._MAX_TAIL_RATIO, tail_ratio
    # Lower absorption must raise the diffuse-field energy ratio.
    material = room.material_slots[0].material
    for name in ("absorption_low", "absorption_mid", "absorption_high"):
        setattr(material.blend_acoustics, name, 0.05)
    surfaces, bounds = renderer._scene_surfaces(bpy.context.scene, 256)
    _, low_absorption_ratio = renderer._tail_parameters(surfaces, bounds, 1)
    for name in ("absorption_low", "absorption_mid", "absorption_high"):
        setattr(material.blend_acoustics, name, 0.9)
    surfaces, bounds = renderer._scene_surfaces(bpy.context.scene, 256)
    _, high_absorption_ratio = renderer._tail_parameters(surfaces, bounds, 1)
    assert 0.0 < high_absorption_ratio < low_absorption_ratio <= renderer._MAX_TAIL_RATIO, (
        high_absorption_ratio,
        low_absorption_ratio,
    )
    for length in (48000, 240000):
        mask = renderer._band_masks(length, 48000)[1]
        tail = renderer._make_tail(
            length, 48000, decay, mask, np.random.default_rng(17)
        )
        energy = float(np.sum(tail * tail))
        assert abs(energy - 1.0) < 0.05, (length, energy)

    frame = renderer._listener_frame(bpy.context.scene)
    energies = []
    for duration in (0.5, 2.0):
        length = int(duration * 48000)
        impulses = renderer._speaker_impulse_response(
            speaker,
            frame[0], frame[1], frame[2], frame[3],
            surfaces, bounds, settings,
            48000, length, 343.0, 17, channels=2,
        )
        energies.append(sum(float(np.sum(band * band)) for band in impulses))
    # A longer requested tail must not increase the tail amplitude or energy.
    assert energies[1] < energies[0] * 1.3, energies


def _check_cycles_and_preview_absorption():
    _clear_objects()
    bpy.ops.mesh.primitive_cube_add(size=10.0)
    room = bpy.context.object
    material = bpy.data.materials.new("Cycles Absorption Material")
    room.data.materials.append(material)
    material.blend_acoustics.scattering = 0.1
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, -2.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = "CYCLES"
    settings.cycles_device = "CPU"
    settings.cycles_resolution = 32
    settings.realtime_cycles_resolution = 32
    settings.realtime_cycles_samples = 1
    settings.duration = 0.25
    settings.max_reflections = 2
    settings.max_reflection_paths = 128
    settings.max_transmission_bounces = 0
    settings.diffuse_reverb = False
    settings.air_absorption = False
    settings.normalize = False
    settings.realtime_loop = False
    settings.realtime_gpu = False
    settings.channel_layout = "STEREO"
    settings.sample_rate = "48000"

    def set_absorption(value):
        for name in ("absorption_low", "absorption_mid", "absorption_high"):
            setattr(material.blend_acoustics, name, value)
        bpy.context.view_layer.update()

    def wav_rms():
        path = (
            "/tmp/opencode/blend_acoustics_cycles_absorption_"
            f"{material.blend_acoustics.absorption_mid:.2f}.wav"
        )
        settings.output_path = path
        result = renderer.render_scene(bpy.context.scene)
        assert not result["warnings"], result["warnings"]
        data = _read_wav(result["path"])
        return float(np.sqrt(np.mean(data * data)))

    set_absorption(0.0)
    reflective_wav = wav_rms()
    set_absorption(0.9)
    absorbed_wav = wav_rms()
    assert absorbed_wav < reflective_wav * 0.9, (reflective_wav, absorbed_wav)

    for backend in ("IMAGE_SOURCE", "CYCLES"):
        settings.acoustic_backend = backend
        set_absorption(0.0)
        assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
        state = realtime._state
        assert state is not None and state.active

        def active_rms():
            records = [
                record
                for record in state._convolution_records
                if not record["fading_out"]
            ]
            assert len(records) == 1, records
            data = np.asarray(records[0]["sound"].data(), dtype=np.float64)
            return float(np.sqrt(np.mean(data * data)))

        reflective_preview = active_rms()
        set_absorption(0.9)
        state.update()
        assert state.active
        time.sleep(0.12)
        state._update_convolution_fades()
        absorbed_preview = active_rms()
        assert absorbed_preview < reflective_preview * 0.9, (
            backend,
            reflective_preview,
            absorbed_preview,
        )
        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}

    # Cycles reflected energy must decrease monotonically with absorption and
    # must be stable when the preview/offline panorama resolution changes.
    frame = renderer._listener_frame(bpy.context.scene)
    source_bands = [np.zeros(16, dtype=np.float64) for _ in range(3)]
    energies = {}
    original_resolution = settings.cycles_resolution
    try:
        for resolution in (32, 64):
            settings.cycles_resolution = resolution
            for absorption in (0.0, 0.5, 0.9):
                set_absorption(absorption)
                surfaces, bounds = renderer._scene_surfaces(
                    bpy.context.scene, settings.max_surfaces
                )
                impulses = cycles.render_cycles_speaker(
                    speaker,
                    bpy.context.scene,
                    frame[0],
                    frame[1],
                    frame[2],
                    frame[3],
                    surfaces,
                    bounds,
                    settings,
                    source_bands,
                    48000,
                    12000,
                    343.0,
                    17,
                    resolution=resolution,
                    samples=1,
                    convolve_source=False,
                )
                energies[(resolution, absorption)] = sum(
                    float(np.sum(band * band)) for band in impulses
                )
    finally:
        settings.cycles_resolution = original_resolution

    for resolution in (32, 64):
        values = [energies[(resolution, value)] for value in (0.0, 0.5, 0.9)]
        assert values[0] > values[1] > values[2] > 0.0, (resolution, values)
    for absorption in (0.0, 0.5, 0.9):
        low = energies[(32, absorption)]
        high = energies[(64, absorption)]
        assert abs(low - high) <= max(low, high) * 0.15, (
            absorption,
            low,
            high,
        )


def _check_baked_multi_speaker_and_tail_stability():
    _clear_objects()
    bpy.ops.mesh.primitive_cube_add(size=10.0)
    room = bpy.context.object
    room.data.materials.append(bpy.data.materials.new("Baked Stack Test Material"))
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker1 = bpy.context.object
    speaker1.location = (0.0, -2.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker2 = bpy.context.object
    speaker2.location = (2.0, -2.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.duration = 0.4
    settings.max_reflections = 2
    settings.max_reflection_paths = 128
    settings.max_transmission_bounces = 0
    settings.diffuse_reverb = True
    settings.air_absorption = False
    settings.normalize = True
    settings.sample_rate = "48000"
    settings.channel_layout = "STEREO"

    def render_and_read(duration):
        settings.duration = duration
        settings.output_path = (
            f"/tmp/opencode/blend_acoustics_baked_stack_{duration:.2f}.wav"
        )
        result = renderer.render_scene(bpy.context.scene)
        assert not result["warnings"], result["warnings"]
        return _read_wav(result["path"])

    first = render_and_read(0.4)
    second = render_and_read(0.4)
    assert np.allclose(first, second, atol=1.0e-9), "Baked renders accumulated output"
    peak_two = float(np.max(np.abs(first)))
    assert 0.05 < peak_two <= 1.0, peak_two

    speaker2.blend_acoustics_emitter.enabled = False
    one = render_and_read(0.4)
    peak_one = float(np.max(np.abs(one)))
    assert 0.05 < peak_one <= 1.0, peak_one
    # Two normalized speakers must stay within the same headroom, not double
    # the level by stacking each speaker independently at full scale.
    assert peak_two <= max(peak_one, 0.95) * 1.35, (peak_one, peak_two)

    speaker2.blend_acoustics_emitter.enabled = True
    short = render_and_read(0.5)
    long = render_and_read(2.0)
    short_peak = float(np.max(np.abs(short)))
    long_peak = float(np.max(np.abs(long)))
    assert long_peak <= short_peak * 1.15, (short_peak, long_peak)
    short_energy = float(np.sum(short * short))
    long_energy = float(np.sum(long * long))
    # The diffuse tail is normalized by energy rather than duration, so a
    # requested 2 s bake must not contain 4x the reverb energy.
    assert long_energy < short_energy * 1.5, (short_energy, long_energy)


def _check_absorption_and_distance_gain():
    _clear_objects()
    bpy.ops.mesh.primitive_cube_add(size=10.0)
    room = bpy.context.object
    material = bpy.data.materials.new("Absorption Test Material")
    room.data.materials.append(material)
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, -2.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.duration = 0.2
    settings.max_reflections = 2
    settings.max_reflection_paths = 128
    settings.diffuse_reverb = False
    settings.normalize = False
    settings.air_absorption = False

    def impulse_energy():
        surfaces, bounds = renderer._scene_surfaces(bpy.context.scene, 256)
        frame = renderer._listener_frame(bpy.context.scene)
        impulses = renderer._speaker_impulse_response(
            speaker, frame[0], frame[1], frame[2], frame[3],
            surfaces, bounds, settings, 48000, 9600, 343.0, 17, channels=2,
        )
        return sum(float(np.sum(band * band)) for band in impulses)

    for name in ("absorption_low", "absorption_mid", "absorption_high"):
        setattr(material.blend_acoustics, name, 0.0)
    reflective_energy = impulse_energy()
    for name in ("absorption_low", "absorption_mid", "absorption_high"):
        setattr(material.blend_acoustics, name, 1.0)
    absorbed_energy = impulse_energy()
    assert absorbed_energy < reflective_energy * 0.8, (reflective_energy, absorbed_energy)

    surfaces, _ = renderer._scene_surfaces(bpy.context.scene, 256)
    speaker.location = (0.0, -0.5, 0.0)
    bpy.context.view_layer.update()
    near = float(np.max(renderer._direct_band_amplitudes(
        speaker, np.zeros(3), surfaces, settings
    )))
    speaker.location = (0.0, -2.0, 0.0)
    bpy.context.view_layer.update()
    far = float(np.max(renderer._direct_band_amplitudes(
        speaker, np.zeros(3), surfaces, settings
    )))
    assert near > far * 1.5, (near, far)


def _check_surround_panning():
    forward = np.array([0.0, 0.0, -1.0])
    right = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, 1.0, 0.0])
    for channels in (6, 8):
        front = renderer._surround_gains(forward, forward, right, up, channels, 1)
        assert front[2] > 0.999
        assert np.count_nonzero(np.abs(front) > 1.0e-6) == 1
        back = renderer._surround_gains(-forward, forward, right, up, channels, 1)
        assert back[2] < 1.0e-6
        assert np.sum(back[4:] ** 2) > 0.99
        side = renderer._surround_gains(right, forward, right, up, channels, 1)
        assert side[1] + side[5] + (side[7] if channels == 8 else 0.0) > 0.99
        assert side[0] + side[4] + (side[6] if channels == 8 else 0.0) < 0.01


def _check_normalized_distance_loudness():
    _clear_objects()
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, -1.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.duration = 0.3
    settings.max_reflections = 0
    settings.max_transmission_bounces = 0
    settings.diffuse_reverb = False
    settings.air_absorption = False
    settings.normalize = True
    settings.realtime_loop = True
    settings.realtime_gpu = False
    settings.channel_layout = "STEREO"
    settings.cycles_resolution = 32
    settings.cycles_device = "CPU"  # Offline determinism; default GPU is tested separately.
    settings.sample_rate = "48000"

    # Normalization must provide headroom without cancelling physical 1/d
    # attenuation. A listener 1 m from the speaker versus 10 m away should keep
    # roughly a 10x level difference in both offline backends.
    peaks = {}
    for backend in ("IMAGE_SOURCE", "CYCLES"):
        settings.acoustic_backend = backend
        for label, y in (("near", 0.0), ("far", 9.0)):
            listener.location = (0.0, y, 0.0)
            bpy.context.view_layer.update()
            settings.output_path = (
                f"/tmp/opencode/blend_acoustics_normalized_{backend}_{label}.wav"
            )
            result = renderer.render_scene(bpy.context.scene)
            assert not result["warnings"], result["warnings"]
            peaks[(backend, label)] = float(
                np.max(np.abs(_read_wav(result["path"])))
            )
        near = peaks[(backend, "near")]
        far = peaks[(backend, "far")]
        assert near > 0.05, (backend, near, far)
        assert far < near * 0.25, (backend, near, far)

    # The preview normalization gain must stay fixed while the listener moves;
    # rising gain would silently cancel the distance attenuation.
    settings.acoustic_backend = "IMAGE_SOURCE"
    listener.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state

    def settle():
        deadline = time.monotonic() + 10.0
        while state._convolution_future is not None:
            if state._convolution_future.done():
                state.update()
                break
            if time.monotonic() > deadline:
                raise AssertionError("Preview worker did not finish")
            time.sleep(0.01)
        state.update()
        time.sleep(0.12)
        state._update_convolution_fades()

    def active_record():
        records = [
            record for record in state._convolution_records if not record["fading_out"]
        ]
        assert len(records) == 1, records
        return records[0]

    settle()
    near_record = active_record()
    near_peak = float(near_record["peak"])
    near_gain = float(near_record["gain"])
    assert near_peak > 1.0e-6 and near_gain > 0.0
    assert abs(float(near_record["fade_to"]) - 1.0) < 1.0e-6

    listener.location = (0.0, 9.0, 0.0)
    state.update()
    settle()
    far_record = active_record()
    far_peak = float(far_record["peak"])
    far_gain = float(far_record["gain"])
    assert abs(far_peak - near_peak) <= max(1.0e-9, near_peak * 1.0e-4), (
        near_peak,
        far_peak,
    )
    assert abs(far_gain - near_gain) <= max(1.0e-9, near_gain * 1.0e-4), (
        near_gain,
        far_gain,
    )
    assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}


def _check_live_room_distance_and_corner():
    """Zero-absorption rooms must not silence distant or corner listeners."""
    for backend in ("IMAGE_SOURCE", "CYCLES"):
        _clear_objects()
        bpy.ops.mesh.primitive_cube_add(size=10.0)
        room = bpy.context.object
        material = bpy.data.materials.new("Live Room Material")
        room.data.materials.append(material)
        for name in ("absorption_low", "absorption_mid", "absorption_high"):
            setattr(material.blend_acoustics, name, 0.0)
        material.blend_acoustics.scattering = 0.1
        bpy.ops.blend_acoustics.add_listener()
        listener = bpy.context.object
        listener.location = (0.0, -1.0, 0.0)
        bpy.ops.blend_acoustics.add_speaker(mode="POINT")
        speaker = bpy.context.object
        speaker.location = (0.0, -2.0, 0.0)
        settings = bpy.context.scene.blend_acoustics
        settings.use_viewport_listener = False
        settings.acoustic_backend = backend
        settings.cycles_device = "CPU"
        settings.cycles_resolution = 32
        settings.realtime_cycles_resolution = 32
        settings.realtime_cycles_samples = 1
        settings.duration = 0.5
        settings.max_reflections = 2
        settings.max_reflection_paths = 128
        settings.max_transmission_bounces = 0
        settings.diffuse_reverb = True
        settings.air_absorption = False
        settings.normalize = True
        settings.sample_rate = "48000"
        settings.channel_layout = "STEREO"

        def render_rms(label):
            bpy.context.view_layer.update()
            settings.output_path = (
                f"/tmp/opencode/blend_acoustics_live_{backend}_{label}.wav"
            )
            result = renderer.render_scene(bpy.context.scene)
            assert not result["warnings"], result["warnings"]
            data = _read_wav(result["path"])
            return float(np.sqrt(np.mean(data * data)))

        near = render_rms("near")
        listener.location = (0.0, 4.5, 0.0)
        far = render_rms("far")
        assert near > 0.05 and far > 0.05, (backend, near, far)
        # In a hard-walled live room the diffuse field keeps the far listener
        # close to the near level instead of collapsing by geometric spreading.
        assert far > near * 0.5, (backend, near, far)

        # Put the listener behind an interior wall around a corner.
        bpy.ops.mesh.primitive_cube_add(size=2.0)
        wall = bpy.context.object
        wall.scale = (0.2, 5.0, 5.0)
        wall.data.materials.append(material)
        speaker.location = (-2.0, -2.0, 0.0)
        listener.location = (-2.0, 0.0, 0.0)
        open_level = render_rms("open")
        listener.location = (1.5, -2.0, 0.0)
        corner_level = render_rms("corner")
        assert open_level > 0.05 and corner_level > 0.05, (
            backend,
            open_level,
            corner_level,
        )
        # The diffuse tail is not tied to the blocked direct path, so a
        # listener behind the wall remains clearly audible.
        assert corner_level > open_level * 0.5, (
            backend,
            open_level,
            corner_level,
        )


def _check_animated_listener_preview():
    """Assigning a listener activates it and animation drives preview audio."""
    _clear_objects()
    bpy.ops.mesh.primitive_cube_add(size=10.0)
    room = bpy.context.object
    room.data.materials.append(bpy.data.materials.new("Animated Listener Room"))
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, -2.0, 0.0)
    bpy.ops.object.empty_add()
    listener = bpy.context.object
    listener.name = "Animated Listener"
    settings = bpy.context.scene.blend_acoustics
    settings.listener_object = listener
    assert listener.blend_acoustics_listener.enabled, (
        "Assigning an explicit listener must activate its listener role"
    )
    settings.use_viewport_listener = True
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.duration = 0.2
    settings.max_reflections = 0
    settings.diffuse_reverb = False
    settings.normalize = True
    settings.realtime_loop = False
    settings.realtime_gpu = False
    settings.channel_layout = "STEREO"

    listener.location = (0.0, 0.0, 0.0)
    listener.rotation_euler = (0.0, 0.0, 0.0)
    listener.keyframe_insert(data_path="location", frame=1)
    listener.keyframe_insert(data_path="rotation_euler", frame=1)
    listener.location = (0.0, 4.0, 0.0)
    listener.rotation_euler = (0.0, 0.0, 1.1)
    listener.keyframe_insert(data_path="location", frame=10)
    listener.keyframe_insert(data_path="rotation_euler", frame=10)
    # Same position as frame 10 but rotated the other way.
    listener.location = (0.0, 4.0, 0.0)
    listener.rotation_euler = (0.0, 0.0, -1.1)
    listener.keyframe_insert(data_path="location", frame=20)
    listener.keyframe_insert(data_path="rotation_euler", frame=20)

    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state

    def settle():
        deadline = time.monotonic() + 10.0
        while state._convolution_future is not None or state._pending_convolution is not None:
            if time.monotonic() > deadline:
                raise AssertionError("Preview worker did not finish")
            state.update()
            time.sleep(0.01)
        state.update()
        time.sleep(0.12)
        state._update_convolution_fades()

    def active_record():
        records = [
            record for record in state._convolution_records if not record["fading_out"]
        ]
        assert len(records) == 1, records
        return records[0]

    settle()
    assert np.allclose(state.device.listener_location, (0.0, 0.0, 0.0)), tuple(
        state.device.listener_location
    )
    first_record = active_record()
    first_data = np.asarray(first_record["sound"].data(), dtype=np.float64)
    first_gain = float(first_record["gain"])

    bpy.context.scene.frame_set(10)
    bpy.context.view_layer.update()
    state.update()
    assert state.active
    assert np.allclose(state.device.listener_location, (0.0, 4.0, 0.0)), tuple(
        state.device.listener_location
    )
    moved_orientation = tuple(state.device.listener_orientation)
    assert abs(moved_orientation[3]) > 0.1, moved_orientation
    settle()
    moved_record = active_record()
    assert moved_record is not first_record
    moved_data = np.asarray(moved_record["sound"].data(), dtype=np.float64)
    # Normalization gain stays fixed across listener animation, while the
    # spatial waveform itself changes with the listener transform.
    assert abs(float(moved_record["gain"]) - first_gain) < 1.0e-6, (
        first_gain,
        moved_record["gain"],
    )
    length = min(len(first_data), len(moved_data))
    assert length > 0
    assert np.sqrt(np.mean((first_data[:length] - moved_data[:length]) ** 2)) > 1.0e-5

    bpy.context.scene.frame_set(20)
    bpy.context.view_layer.update()
    state.update()
    assert state.active
    assert np.allclose(state.device.listener_location, (0.0, 4.0, 0.0)), tuple(
        state.device.listener_location
    )
    rotated_orientation = tuple(state.device.listener_orientation)
    assert np.sqrt(
        sum((a - b) ** 2 for a, b in zip(moved_orientation, rotated_orientation))
    ) > 0.2, (moved_orientation, rotated_orientation)
    settle()
    rotated_record = active_record()
    assert rotated_record is not moved_record
    rotated_data = np.asarray(rotated_record["sound"].data(), dtype=np.float64)
    length = min(len(moved_data), len(rotated_data))
    assert np.sqrt(np.mean((moved_data[:length] - rotated_data[:length]) ** 2)) > 1.0e-5
    assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}


def _check_stereo_head_related_response():
    forward = np.array([0.0, 0.0, -1.0])
    right = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, 1.0, 0.0])
    speed = 343.0
    assert abs(renderer._EAR_DISTANCE_M - 0.175) < 1.0e-12
    assert abs(renderer._HEAD_RADIUS_M - 0.5 * renderer._EAR_DISTANCE_M) < 1.0e-12
    expected_itd = (renderer._HEAD_RADIUS_M / speed) * (math.pi * 0.5 + 1.0)
    responses = []
    for band in range(3):
        gains, delays = renderer._spatial_channel_response(
            right, forward, right, up, 2, band, speed_of_sound=speed
        )
        responses.append((gains, delays))
        # A source on the listener's right reaches the right ear first and is
        # partially shadowed at high frequencies on the left.
        assert delays[0] > delays[1] >= 0.0
        assert abs(float(delays[0]) - expected_itd) < 1.0e-9, (band, delays)
        assert gains[0] < gains[1]
        assert abs(float(np.sum(gains * gains)) - 1.0) < 1.0e-9
    low_gains = responses[0][0]
    mid_gains = responses[1][0]
    high_gains = responses[2][0]
    # A realistic head no longer hard-pans lateral sources: low frequencies
    # reach both ears strongly, while higher bands increasingly shadow the far
    # ear. The interaural separation therefore stays moderate at bass/mid.
    assert low_gains[0] > 0.5 and low_gains[1] > 0.5
    assert high_gains[0] / high_gains[1] < 0.5
    assert low_gains[1] / low_gains[0] < 1.5
    assert (
        low_gains[1] / low_gains[0]
        < mid_gains[1] / mid_gains[0]
        < high_gains[1] / high_gains[0]
    )
    assert high_gains[0] < mid_gains[0] < low_gains[0]

    # Centre sources are symmetric and arrive at both ears together.
    centre_gains, centre_delays = renderer._spatial_channel_response(
        forward, forward, right, up, 2, 2, speed_of_sound=speed
    )
    assert np.allclose(centre_gains, 1.0 / math.sqrt(2.0))
    assert np.allclose(centre_delays, 0.0)

    # Slower sound increases the interaural time difference.
    _, slow_delays = renderer._spatial_channel_response(
        right, forward, right, up, 2, 0, speed_of_sound=300.0
    )
    assert slow_delays[0] > responses[0][1][0]

    # Surround layouts keep adjacent-speaker panning unchanged.
    surround, surround_delays = renderer._spatial_channel_response(
        right, forward, right, up, 6, 0
    )
    assert np.allclose(
        surround, renderer._surround_gains(right, forward, right, up, 6, 0)
    )
    assert surround_delays is None

    # The vectorized panorama path must agree with the scalar response.
    directions = np.array([right, forward, -right], dtype=np.float64)
    many_gains, many_delays = renderer._spatial_channel_responses(
        directions, forward, right, up, 2, 2, speed_of_sound=330.0
    )
    for index, direction in enumerate(directions):
        scalar_gains, scalar_delays = renderer._spatial_channel_response(
            direction, forward, right, up, 2, 2, speed_of_sound=330.0
        )
        assert np.allclose(many_gains[index], scalar_gains)
        assert np.allclose(many_delays[index], scalar_delays)


def main():
    blend_acoustics.register()
    try:
        _check_surround_and_render_match()
        _check_listener_distance_and_air()
        _check_reverb_air_absorption()
        _check_tail_boundedness()
        _check_cycles_and_preview_absorption()
        _check_baked_multi_speaker_and_tail_stability()
        _check_absorption_and_distance_gain()
        _check_live_room_distance_and_corner()
        _check_animated_listener_preview()
        _check_surround_panning()
        _check_normalized_distance_loudness()
        _check_stereo_head_related_response()
        print("ACOUSTICS CONSISTENCY TEST PASSED")
    finally:
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

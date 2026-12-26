"""Regression test: real-time preview level matches baked WAV output.

OpenAL clamps playback gain at volume_maximum (1.0), so normalization gains
above 1 must be applied to the preview audio samples instead of handle.volume.
"""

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
from blend_acoustics import realtime, renderer


def _read_wav(path):
    with wave.open(path, "rb") as handle:
        frames = handle.getnframes()
        channels = handle.getnchannels()
        data = np.frombuffer(handle.readframes(frames), dtype="<i2")
    return data.astype(np.float64).reshape(-1, channels) / 32768.0


def _make_open_scene(backend, normalize, listener_y=0.0):
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, listener_y, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    speaker = bpy.context.object
    speaker.location = (0.0, -2.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.use_viewport_listener = False
    settings.acoustic_backend = backend
    settings.cycles_device = "CPU"
    settings.cycles_resolution = 16
    settings.realtime_cycles_resolution = 16
    settings.realtime_cycles_samples = 1
    settings.channel_layout = "STEREO"
    settings.sample_rate = "48000"
    settings.duration = 0.5
    settings.max_reflections = 0
    settings.max_reflection_paths = 64
    settings.max_transmission_bounces = 0
    settings.diffuse_reverb = False
    settings.air_absorption = False
    settings.normalize = normalize
    settings.realtime_loop = False
    settings.realtime_gpu = False
    return listener


def _settle(state):
    deadline = time.monotonic() + 10.0
    while state._convolution_future is not None or state._pending_convolution is not None:
        if time.monotonic() > deadline:
            raise AssertionError("Preview worker did not finish")
        state.update()
        time.sleep(0.005)
    state.update()
    time.sleep(0.12)
    state._update_convolution_fades()


def _active_record(state):
    records = [
        record for record in state._convolution_records if not record["fading_out"]
    ]
    assert len(records) == 1, records
    return records[0]


def _measure_case(backend, normalize, listener_y=0.0):
    _make_open_scene(backend, normalize, listener_y)
    settings = bpy.context.scene.blend_acoustics
    settings.output_path = (
        f"/tmp/opencode/blend_acoustics_volume_{backend}_{normalize}_{listener_y}.wav"
    )
    result = renderer.render_scene(bpy.context.scene)
    assert not result["warnings"], result["warnings"]
    baked = _read_wav(result["path"])
    baked_rms = float(np.sqrt(np.mean(baked * baked)))
    baked_peak = float(np.max(np.abs(baked)))
    assert baked_rms > 1.0e-5, (backend, normalize, baked_rms)

    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    assert state is not None and state.active
    _settle(state)
    record = _active_record(state)
    handle = record["handle"]
    data = np.asarray(record["sound"].data(), dtype=np.float64)
    length = min(len(data), len(baked))
    assert length > 0
    preview = data[:length]
    baked_part = baked[:length]
    preview_rms = float(np.sqrt(np.mean(preview * preview)))
    baked_part_rms = float(np.sqrt(np.mean(baked_part * baked_part)))
    preview_peak = float(np.max(np.abs(preview)))
    baked_part_peak = float(np.max(np.abs(baked_part)))
    assert preview_rms > 0.0 and preview_peak > 0.0

    # The preview waveform must match the baked WAV level once normalization
    # is included.  Before the fix, normalized preview used handle.volume > 1,
    # which OpenAL clamped to 1.0 and made preview ~9.5x quieter in this case.
    rms_ratio = preview_rms / baked_part_rms
    peak_ratio = preview_peak / baked_part_peak
    assert abs(rms_ratio - 1.0) < 0.04, (
        backend,
        normalize,
        listener_y,
        rms_ratio,
        preview_rms,
        baked_part_rms,
    )
    assert abs(peak_ratio - 1.0) < 0.04, (
        backend,
        normalize,
        listener_y,
        peak_ratio,
        preview_peak,
        baked_part_peak,
    )
    # Handle volume is only a crossfade envelope now; OpenAL cannot clamp it
    # below the level needed by the normalized buffer.
    assert 0.0 < float(handle.volume) <= 1.0 + 1.0e-6, handle.volume
    assert abs(float(record["fade_to"]) - 1.0) < 1.0e-6, record["fade_to"]
    if normalize:
        assert float(record["gain"]) > 1.0, record["gain"]
    else:
        assert abs(float(record["gain"]) - 1.0) < 1.0e-6, record["gain"]
    assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
    return preview_rms


def main():
    blend_acoustics.register()
    try:
        # Unnormalized and normalized parity across both rendering backends.
        for backend in ("IMAGE_SOURCE", "CYCLES"):
            for normalize in (False, True):
                _measure_case(backend, normalize)

        # Fixed-reference normalization must still preserve distance attenuation
        # in real-time preview: 2 m versus 10 m is roughly a 5x level drop.
        near = _measure_case("IMAGE_SOURCE", True, 0.0)
        far = _measure_case("IMAGE_SOURCE", True, 8.0)
        assert 0.12 < far / near < 0.32, (near, far, far / near)
        print(
            "REALTIME VOLUME LEVEL TEST PASSED "
            f"(normalized near={near:.6f}, far={far:.6f}, ratio={far / near:.3f})"
        )
    finally:
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

# Blend Acoustics repository notes

## Run and verify

This is a Blender 5.3 Python add-on, not a pytest/package project. Run tests from the repository root with Blender in background mode:

```sh
/home/soundsus/program/blender-5.3.0-linux-x64/blender -b --factory-startup --python-exit-code 1 --python tests/smoke_test.py
```

Replace the final path with `tests/realtime_test.py`, `tests/realtime_surround_wall_test.py`, `tests/realtime_fidelity_test.py`, `tests/realtime_crossfade_test.py`, `tests/cycles_device_test.py`, or `tests/acoustics_consistency_test.py` for a focused check. Compile all Python sources with:

```sh
python3 -m py_compile blend_acoustics/*.py tests/*.py
```

The tests create output under `/tmp/opencode`. FFmpeg fallback, when needed, is `/home/linuxbrew/.linuxbrew/bin/ffmpeg`.

## Architecture and constraints

- `blend_acoustics/renderer.py` owns decoding, listener selection, image-source paths, shared impulse responses, and WAV output. Offline rendering and real-time preview must use `_speaker_impulse_response`; do not maintain separate acoustic physics.
- `blend_acoustics/realtime.py` owns persistent `aud` handles, crossfaded convolution, and the NumPy fallback. Keep multichannel band buffers duplicated across channels: Blender's mono `rechannel()` routes a mono source only to the center channel, while the convolver processes channels independently.
- `blend_acoustics/cycles.py` uses a temporary internal Cycles scene, a tiny emissive cube, and a panoramic camera. It must restore the user's scene and leave Blender's normal render engine unchanged.
- `properties.py`, `operators.py`, `ui.py`, `speaker.py`, and `visualization.py` define the user-facing API and panels. `gpu_accel.py` is optional tail-noise acceleration with a CPU/NumPy fallback.
- Listener priority is explicit enabled listener → viewport camera when enabled → scene camera → fallback. Open worlds must not produce diffuse reverb tails; tails require an enclosure.
- Native Speaker sound is the canonical source. Preserve source files, including when the render destination has the same path; WAV destinations receive a `.wav` suffix or an `_acoustic` alternative.
- Preview impulse responses are capped at 12 seconds; offline renders retain the requested duration. Geometry/material/listener updates may replace convolution graphs but must not restart persistent direct handles. Source and loop-mode changes may rebuild.
- Vercidium and CycleAcoustics are references only. Blend Acoustics is an independent implementation with no Vercidium code, assets, or non-commercial license dependency; prioritize realistic acoustics over arcade-style behavior.

## Packaging

After source edits, synchronize `blend_acoustics.zip` and the installed copy at `~/.config/blender/5.3/scripts/addons/blend_acoustics/`. Tests import the source tree through `sys.path`, so passing source tests does not verify either installed artifact. This directory is not a git repository; do not assume commit/push workflows.

# Blend Acoustics

Blend Acoustics is a Blender 5.3 add-on for real-time preview and offline sound simulation. It adds acoustic properties to materials, adjustable native speakers, listeners, and a stereo/surround WAV renderer. The renderer can use a plugin-local Cycles acoustics pass or an image-source renderer as a fast fallback. Real-time preview can use either backend; Cycles preview keeps a reusable, plugin-owned reduced-resolution, low-sample Cycles scene on Blender's main thread so successive listener and emitter updates reuse compiled kernels and GPU data.

## Acoustic model type

**The baseline implementation in this repository is geometric (ray-based) acoustics, not a full 3D wave-field solver.** It uses image-source paths and Cycles path tracing, which are high-frequency transport approximations. Direct sound, specular reflections, surface absorption, transmission, distance attenuation, and statistical enclosed-room tails are modeled, but ray methods do not solve the wave equation and do not intrinsically capture edge diffraction, wave interference, room modes, or phase-accurate propagation around corners. A 3D wave-equation field solver is a separate backend and is not implied by the ray-traced renderer; see `RESEARCH.md` for the solver taxonomy and validation targets.

## Install

A ready-to-install archive is available at `blend_acoustics.zip`. In Blender, open **Preferences > Add-ons**, choose **Install from Disk**, and select that archive, then enable **Blend Acoustics**.

Alternatively, copy or symlink the `blend_acoustics` folder into Blender's user add-ons directory, usually:

```
~/.config/blender/5.3/scripts/addons/blend_acoustics
```

Then enable **Blend Acoustics** in Blender's Preferences > Add-ons. For a temporary test without installing, Blender can import it from this project directory:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-expr "import sys; sys.path.insert(0, '/home/soundsus/test/blendacoustics'); import blend_acoustics; blend_acoustics.register()"
```

## Use

1. Create room geometry and assign materials. Open **Properties > Material > Acoustic Properties** and adjust low/mid/high absorption, scattering, and transmission.
2. In the 3D View, press **N** to open the sidebar and choose the **Acoustics** tab. Click **Point**, **Spot**, **Area**, or **Laser** under **Add Speaker**, and click **Add Listener**. The same buttons are also at the top of **Properties > Scene > Blend Acoustics**. New speakers are native Blender **Speaker** objects with a wireframe acoustic gizmo. Speaker direction is the object's local **-Z** axis, like a Blender light.
3. Adjust speaker size, power, cone angle, blend, area shape/size, or laser divergence in **Properties > Object > Acoustic Properties**. Beam angle supports **0–360°**: 0° in Spot or Area mode produces a narrow laser cone, while 360° is omnidirectional. For a native Speaker, use **Choose Source File...** in this panel to open a file browser and load an audio file directly. The **Source sound** selector lists sounds already loaded in Blender; it is Blender's native **Speaker > Sound** field and takes priority over older acoustic-source values.
4. Add a listener with the sidebar button, or use the active viewport camera. Listener priority is **explicit enabled listener → viewport camera when enabled → scene camera → fallback**. Disable **Use viewport camera** in Scene properties to use the explicit listener or scene camera instead. An explicit listener can be selected under **Properties > Scene > Blend Acoustics**. The **Object > Acoustic Properties** panel is shown only for objects with an enabled acoustic speaker or listener; ordinary objects do not get an extra acoustic panel.
5. Choose **Acoustic renderer**, **Speed of sound (m/s)**, and, for Cycles, **Cycles device** (CPU or GPU) and **Cycles panorama resolution** in Scene properties or the Acoustics sidebar. Choose an output WAV path and click **Render Acoustic Audio**. If the path does not end in `.wav`, Blend Acoustics appends `.wav` rather than overwriting the selected audio file. If the destination is already a source WAV, it uses an `_acoustic.wav` filename instead. The rendered file is played directly and is not automatically added to Blender's Sound selector. Click **Play Acoustic Audio** to render the current scene and play the resulting WAV through Blender's audio device.

If no source sound is assigned, the renderer uses a short generated chirp. A `bpy.types.Sound` can be assigned as the speaker's source through Blender's native **Speaker > Sound** field or the add-on's acoustic source field for legacy/empty speakers. Native Speaker sound takes priority, so an older rendered WAV cannot override a newly selected original M4A. Blend Acoustics decodes WAV, MP3, FLAC, OGG/Vorbis, M4A/AAC, OPUS, and other codecs supported by Blender's `aud` library. If `aud` cannot decode a file, it tries FFmpeg on `PATH` as a fallback. Packed Blender sounds are decoded through a temporary file. Unsupported or unreadable sources fall back to the generated chirp with a warning.

## Real-time preview

Click **Real-time Preview** in the Acoustics sidebar or Scene properties. The preview uses Blender's native `aud` engine for continuous playback. With **Image source**, it uses the same shared impulse responses as the offline renderer: direct sound, image-source reflections, transmission, frequency-band air absorption, surround panning, and an enclosed Sabine tail. With **Cycles (plugin)**, the same plugin-local Cycles acoustic pass supplies the impulse response, using **Real-time Cycles resolution** and **Real-time Cycles samples** instead of the higher offline quality settings. That preview reuses a persistent plugin-owned Cycles scene with persistent render data, so moving the listener or emitter re-renders the panorama without rebuilding the temporary scene or recompiling GPU kernels; it restores Blender's normal render settings and frees the temporary scene on stop.

Short preview sources are convolved into in-memory `aud.Sound` buffers with a vectorized NumPy FFT instead of rebuilding native `aud` convolver graphs on every listener movement. Non-loop sources use a linear convolution buffer; when **Loop real-time preview** is enabled, the impulse response is folded modulo the source period so the buffered loop repeats seamlessly with no seam or truncation. Very long non-loop sources retain the streaming `aud` convolver path to bound memory use. Persistent lightweight handles keep source lifetime stable while replacement convolution buffers crossfade, so ordinary physics changes do not restart the main audio; overlapping crossfades are capped to one fading and one active graph per speaker, with their summed handle volume limited to unity gain, and finished graphs release their sound references. Image-source listener updates are prepared on one background worker and crossfade when ready; physics refreshes and Cycles preview updates rebuild synchronously so material, geometry, and listener edits take effect immediately, and stale worker results are discarded. The crossfade starts after the replacement graph is ready, and the new voice preserves the old voice's playback position. OpenAL multichannel devices provide stereo, 5.1, and 7.1 output when available; duplicated multichannel band buffers ensure every output channel receives its intended response. Stereo output also includes approximate interaural time difference and high-frequency head shadow rather than relying only on left/right panning. Set **Preview update rate (Hz)** to control how often the scene is checked and **Loop real-time preview** to enable looping.

**GPU real-time acceleration** uses Blender's GPU compute API to generate the noise for the reverb tail when a compatible GPU/context is available. The shared renderer still applies the tail envelope and frequency bands on the CPU, and a NumPy fallback is used automatically if GPU initialization, shader compilation, or readback fails; after a failure the GPU path is retried following a short cooldown instead of being disabled permanently. GPU compute runs on Blender's main thread. Cycles preview shares the persistent main-thread Cycles context, so its impulse rebuilds can use GPU tail noise as well; image-source background workers use the NumPy fallback because they never initialize a competing native context while the UI is editing the scene. The preview uses a bounded tail of at most 12 seconds so material or geometry updates stay responsive; the offline WAV renderer uses the full selected output duration.

The preview recalculates geometry, materials, occlusion, and spatial physics while keeping the existing main audio handles playing. Speaker and listener movement updates continuously without restarting playback. Reflection handles are updated in place when only the listener moves, and are replaced independently when the acoustic paths change, so an opaque wall can block the direct voice while reflected sound remains audible. A source-audio change or a newly added speaker requires a new audio buffer and rebuilds the preview graph. Removing a speaker or editing the scene during a preview update is safe: stale image-source worker results are discarded, removed objects are pruned, and any rebuild waits for an active worker before releasing audio or scene resources. Removing every enabled speaker stops the preview cleanly and closes the reusable Cycles scene. Diffuse reverb is only added when the speaker and listener are enclosed by geometry; an open Blender world does not produce a reverb tail. Click **Stop Acoustic Audio** to stop it.

## Rendering model

The offline renderer is a geometric-acoustics approximation, not a wave-equation solver. **Cycles (plugin)** is the default backend. It temporarily configures a plugin-owned Cycles scene without replacing Blender's normal render engine, creates plugin-owned acoustic materials and a panoramic camera, and uses Cycles ray tracing plus a distance AOV to record acoustic paths. **Cycles device** defaults to **GPU**; it selects an available Cycles GPU device and falls back to CPU when the requested GPU backend is unavailable, restoring the user's Cycles preferences afterward. A tiny emissive source cube and the panoramic camera exist only in that internal scene; no icosphere or other Cycles proxy is linked into your scene or Edit Mode. The plugin converts those paths into delays using **Speed of sound**, applies material absorption/reflection/transmission, and convolves the result with the source audio. The internal scene, temporary materials, objects, and settings are removed or restored afterward.

The alternative **Image source** backend uses:

- world-space evaluated mesh triangles and their acoustic materials;
- adjustable sound-speed travel time;
- speaker directivity for point, spot, area, and laser modes;
- image-source early reflection paths with occlusion checks;
- frequency-band absorption and adjustable, frequency-dependent air absorption;
- a Sabine-formula diffuse reverb tail with channel decorrelation and wall-transmission occlusion, only when the source and listener are enclosed;
- up to 32 reflection and transmission bounces, with transmission through as many as 32 surfaces in the image-source path calculation.

Reflection-path generation has an optional native C accelerator in `blend_acoustics/native.c` (with the platform library beside it). Triangle intersection uses scalar Möller–Trumbore arithmetic, and the Python implementations remain available as portable fallbacks when the native library cannot be loaded. On Linux, rebuild the optional library with `gcc -O3 -shared -fPIC -std=c99 -o blend_acoustics/libblend_acoustics_native.so blend_acoustics/native.c`.

## Channel layouts and air absorption

Choose **Stereo**, **5.1 Surround**, or **7.1 Surround** under **Channel layout** in Scene properties or the Acoustics sidebar. Offline renders use 2, 6, or 8 WAV channels respectively. Real-time preview requests the matching channel count from an OpenAL audio device and reports a fallback warning if the device only supports stereo.

**Air absorption** can be enabled or disabled, and **Air absorption strength** adjusts the frequency-dependent attenuation multiplier.

## Sound visualization

Enable **Show sound visualization** in **Properties > Scene > Blend Acoustics** or the **Acoustics** sidebar. The viewport overlay shows sample sound rays, reflection hit points, and relative intensity. **Green** is low intensity, **yellow** is medium, and **red** is high. **Visualization rays** and **Visualization reflections** control the overlay density. The overlay is viewport-only and is excluded from acoustic rendering. The temporary Cycles emitter and camera exist only in the internal render scene, so the overlay is the only visible add-on geometry.

The output is normalized by default using a listener-independent reference peak shared by offline rendering and preview. Normalization provides headroom without cancelling physical distance attenuation, so a closer speaker still sounds louder than a distant one. Preview normalization gain is baked into the convolved audio samples rather than sent to `handle.volume`, because OpenAL clamps handle gain at `volume_maximum` (1.0); normalized preview therefore matches the baked WAV level, while handle volume remains a 0..1 crossfade envelope. Increase reflection bounces, transmission bounces, surface limit, Cycles panorama resolution, or output duration (up to 300 seconds) for more detailed renders; dense scenes can be slower. Real-time preview continues to use Blender's native `aud` engine for continuous playback, with optional GPU compute for reverb-tail noise and fast NumPy FFT convolution for short preview sources.

## Tests

Run the offline renderer test:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/smoke_test.py
```

Run the real-time preview test:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/realtime_test.py
```

Run the real-time surround and wall-reflection regression:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/realtime_surround_wall_test.py
```

Run the real-time fidelity and extended-settings regression:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/realtime_fidelity_test.py
```

Run the forced NumPy-fallback and crossfade-continuity regression:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/realtime_crossfade_test.py
```

Run the Cycles CPU/GPU device and settings-restoration regression:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/cycles_device_test.py
```

Run the main-thread Cycles real-time preview and in-flight-stop regression:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/realtime_cycles_test.py
```

Run the live scene-edit regression (adding/removing speakers during an active Cycles preview):

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/realtime_scene_edit_test.py
```

Run the preview-versus-baked volume-level regression:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/realtime_volume_test.py
```

The offline test creates a room, speaker, and listener, verifies that a non-WAV output path is preserved with a `.wav` suffix, renders `/tmp/opencode/blend_acoustics_smoke.m4a.wav`, and verifies that it is a non-silent stereo WAV that can be played. The real-time tests verify startup, live movement updates, material and geometry refresh without restarting the main audio handle, 5.1/7.1 OpenAL devices, reflections remaining audible when an opaque wall blocks the direct path, active Sabine reverb, GPU tail generation, forced NumPy fallback, bounded crossfade overlap and sound-reference cleanup, position continuity, bounce/duration settings beyond their former limits, and main-thread Cycles listener updates with clean shutdown. `tests/realtime_volume_test.py` checks that normalized and unnormalized preview buffers match baked WAV RMS/peak levels on OpenAL for both Image Source and Cycles, that handle volume stays within 0..1, and that fixed-reference normalization still preserves distance attenuation in preview. `tests/acoustics_consistency_test.py` additionally checks per-channel surround energy, offline/preview agreement, explicit-listener priority, camera fallback, long-distance attenuation with fixed-reference normalization in both offline and preview, absorption and direct-path gain, air absorption in direct and late-tail paths, open-world behavior, live room/corner distance behavior, an animated explicit listener, and stereo head-related timing. `tests/cycles_device_test.py` checks the GPU default, both Cycles device paths, and restoration of the scene, materials, and Cycles preferences. `tests/realtime_scene_edit_test.py` checks adding and deleting speakers during an active Cycles preview and clean shutdown when the last speaker is removed.

## Design inspiration

[CycleAcoustics](https://superhivemarket.com/products/cycleacoustics) inspired the camera/listener workflow, scale-aware travel timing, Cycles ray-traced acoustic passes, and directionally panned multichannel impulse responses. Blend Acoustics implements its own plugin-local Cycles materials/AOV pass and retains a separate image-source fallback and native real-time preview.

See [RESEARCH.md](RESEARCH.md) for the supplied-video review, Vercidium documentation findings, published-paper comparison, and design trade-offs.

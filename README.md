# Blend Acoustics

Blend Acoustics is a Blender 5.3 add-on for real-time preview and offline sound simulation. It adds acoustic properties to materials, adjustable native speakers, listeners, and a stereo/surround WAV renderer. The renderer can use a plugin-local Cycles acoustics pass, an image-source renderer as a fast fallback, an independent BVH ray-tracing backend with echogram reverb, or the experimental 3D FDTD wave-field backend. Real-time preview supports all four; Cycles preview keeps a reusable, plugin-owned reduced-resolution, low-sample Cycles scene on Blender's main thread so successive listener and emitter updates reuse compiled kernels and GPU data.

## Acoustic model type

**The default implementation is geometric (ray-based) acoustics, not a full 3D wave-field solver.** It uses image-source paths, Cycles path tracing, and the BVH ray-tracing backend, which are high-frequency transport approximations. Direct sound, specular reflections, diffuse scattering, surface absorption, transmission, distance attenuation, and statistical or echogram-based enclosed-room tails are modeled, but ray methods do not solve the wave equation and do not intrinsically capture wave interference, room modes, or phase-accurate propagation around corners. The geometric backends include a bounded, Keller-style localized edge-arrival fallback for shadowed open corners; this is not a complete diffraction solution, does not leak through sealed opaque enclosures, and does not create a diffuse tail in an open world.

A separate **Wave field (experimental)** backend integrates a 3D finite-difference time-domain (FDTD) wave equation. It can produce corner diffraction, interference, and multiple reflections on its grid, but the accurately resolved bandwidth is resolution-limited. Coarse grids are not full-bandwidth audio solvers, and pulse shape, dispersion, material response, and arrival timing remain approximate. See `RESEARCH.md` for the solver taxonomy and validation limits.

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
5. Choose **Acoustic renderer**, **Speed of sound (m/s)**, and, for Cycles, **Cycles device** (CPU or GPU) and **Cycles panorama resolution** in Scene properties or the Acoustics sidebar. For **Ray trace (BVH)**, choose offline and preview **Ray trace rays**, **Ray trace bounces**, and **Echogram bin width (ms)**; more rays and finer bins give smoother reverb at higher CPU cost. For **Wave field (experimental)**, choose **Wave grid cell budget** and **Wave preview duration (s)**; larger grids resolve more detail at greater CPU/memory cost. Offline WAV rendering retains the requested output duration, while the WAVE preview simulation is capped by that preview duration and at most 12 seconds. Choose an output WAV path and click **Render Acoustic Audio**. If the path does not end in `.wav`, Blend Acoustics appends `.wav` rather than overwriting the selected audio file. If the destination is already a source WAV, it uses an `_acoustic.wav` filename instead. The rendered file is played directly and is not automatically added to Blender's Sound selector. Click **Play Acoustic Audio** to render the current scene and play the resulting WAV through Blender's audio device.

If no source sound is assigned, the renderer uses a short generated chirp. A `bpy.types.Sound` can be assigned as the speaker's source through Blender's native **Speaker > Sound** field or the add-on's acoustic source field for legacy/empty speakers. Native Speaker sound takes priority, so an older rendered WAV cannot override a newly selected original M4A. Blend Acoustics decodes WAV, MP3, FLAC, OGG/Vorbis, M4A/AAC, OPUS, and other codecs supported by Blender's `aud` library. If `aud` cannot decode a file, it tries FFmpeg on `PATH` as a fallback. Packed Blender sounds are decoded through a temporary file. Unsupported or unreadable sources fall back to the generated chirp with a warning.

## Real-time preview

Click **Real-time Preview** in the Acoustics sidebar or Scene properties. The preview uses Blender's native `aud` engine for continuous playback. With **Image source**, it uses the same shared impulse responses as the offline renderer: direct sound, image-source reflections, transmission, frequency-band air absorption, surround panning, localized corner arrivals, and an enclosed Sabine tail. With **Cycles (plugin)**, the same plugin-local Cycles acoustic pass supplies the impulse response, using **Real-time Cycles resolution** and **Real-time Cycles samples** instead of the higher offline quality settings, with the same localized corner fallback. With **Ray trace (BVH)**, the preview uses the same independent BVH and echogram physics as the offline renderer, with reduced **Real-time ray trace rays** and **Real-time ray trace bounces**. Source-ray paths, the convex beam reflection tree, and the world BVH are cached independently of the listener, so listener-only movement reuses cached source rays and reflection beams while recomputing receiver-dependent arrivals and echogram bins; geometry or material edits invalidate the cached world, rays, and reflection tree. That preview reuses a persistent plugin-owned Cycles scene with persistent render data, so moving the listener or emitter re-renders the panorama without rebuilding the temporary scene or recompiling GPU kernels; it restores Blender's normal render settings and frees the temporary scene on stop. With **Wave field (experimental)**, the same FDTD impulse calculation is used for preview and offline rendering, with the preview duration cap described above.

Short preview sources are convolved into in-memory `aud.Sound` buffers with a vectorized NumPy FFT instead of rebuilding native `aud` convolver graphs on every listener movement. Non-loop sources use a linear convolution buffer; when **Loop real-time preview** is enabled, the impulse response is folded modulo the source period so the buffered loop repeats seamlessly with no seam or truncation. Very long non-loop sources retain the streaming `aud` convolver path to bound memory use. Persistent lightweight handles keep source lifetime stable while replacement convolution buffers crossfade, so ordinary physics changes do not restart the main audio; overlapping crossfades are capped to one fading and one active graph per speaker, with their summed handle volume limited to unity gain, and finished graphs release their sound references. Image-source, RAYTRACE, and WAVE listener/physics updates are prepared on one background worker and crossfade when ready; Cycles preview updates rebuild synchronously on Blender's main thread. Explicit physics/source/stop invalidation discards stale worker results. Newer pending listener frames supersede completed older results, so an outdated graph never becomes a brief audible intermediate; the last validated graph remains playing until the newest snapshot is ready. Source and geometry/material edits invalidate immediately but drain the old worker asynchronously before replacing audio or scene resources, without blocking Blender's timer. Reflection and enclosure clock gains are computed from immutable worker snapshots and applied to persistent handles on installation, keeping dense path and enclosure probes off Blender's timer thread. A failed speaker replacement retains that speaker's last known-good graph while healthy speakers crossfade. The crossfade starts after the replacement graph is ready, and the new voice preserves the old voice's playback position. OpenAL multichannel devices provide stereo, 5.1, and 7.1 output when available; if device creation fails, the actual default device is used and its reported channel count is respected with a warning. Duplicated multichannel band buffers ensure every output channel receives its intended response. Stereo output uses a lightweight spherical human-head listener model with ears spaced 17.5 cm apart, a Woodworth–Schlosberg interaural time difference, and frequency-dependent far-ear shadowing, so lateral sounds stay natural instead of hard-panning between left and right. Surround layouts keep adjacent-speaker panning. Set **Preview update rate (Hz)** to control how often the scene is checked and **Loop real-time preview** to enable looping.

**GPU acceleration** uses Blender's GPU compute API when a compatible GPU/context is available: the compute shaders generate reverb-tail noise and intersect RAYTRACE source-ray batches against acoustic triangles. The shared renderer still applies the tail envelope and frequency bands on the CPU, and exact float64 triangle refinement, BVH traversal, and NumPy tail generation provide automatic fallbacks. A failure to initialize the GPU, compile a shader, dispatch, or read back a finite result falls back to CPU work; after a failure the GPU path is retried following a short cooldown instead of being disabled permanently. GPU compute runs on Blender's main thread. Cycles preview shares the persistent main-thread Cycles context, so its impulse rebuilds can use GPU tail noise and GPU rendering. Ordinary RAYTRACE worker jobs use the CPU fallback because workers never initialize a competing native context while the UI is editing the scene; main-thread GPU warm-up is limited to synchronous refresh paths. The preview uses a bounded tail of at most 12 seconds so material or geometry updates stay responsive; the offline WAV renderer uses the full selected output duration. WAVE additionally uses **Wave preview duration (s)** as its simulation cap.

The preview recalculates geometry, materials, occlusion, and spatial physics while keeping the existing main audio handles playing. Speaker and listener movement updates continuously without restarting playback. Reflection handles are updated in place when only the listener moves, and are replaced independently when the acoustic paths change, so an opaque wall can block the direct voice while reflected sound remains audible. A source-audio change or a newly added speaker requires a new audio buffer and rebuilds the preview graph. Removing a speaker or editing the scene during a preview update is safe: stale worker results are discarded, removed objects are pruned, and a rebuild drains any active worker before releasing audio or scene resources without waiting on Blender's timer thread. Evaluated mesh contents, including vertex-only edits, are included in change detection; source and requested sample-rate changes rebuild the decoded buffers at the setting's rate while the audio device rate is tracked separately. Removing every enabled speaker stops the preview cleanly and closes the reusable Cycles scene. Diffuse reverb is only added when the speaker and listener are enclosed by geometry; an open Blender world does not produce a reverb tail. Localized edge arrivals around a shadowing corner can still be audible without inventing a room-wide tail. Click **Stop Acoustic Audio** to stop it.

## Rendering model

The default offline renderers are geometric-acoustics approximations, not wave-equation solvers. **Cycles (plugin)** is the default backend. It temporarily configures a plugin-owned Cycles scene without replacing Blender's normal render engine, creates plugin-owned acoustic materials and a panoramic camera, and uses Cycles ray tracing plus a distance AOV to record acoustic paths. **Cycles device** defaults to **GPU**; it selects an available Cycles GPU device and falls back to CPU when the requested GPU backend is unavailable, restoring the user's Cycles preferences afterward. A tiny emissive source cube and the panoramic camera exist only in that internal scene; no icosphere or other Cycles proxy is linked into your scene or Edit Mode. The plugin converts those paths into delays using **Speed of sound**, applies material absorption/reflection/transmission, and convolves the result with the source audio. The internal scene, temporary materials, objects, and settings are removed or restored afterward. A localized edge-arrival fallback covers shadowed open corners without adding open-world reverb or leaking through sealed edges.

The alternative **Image source** backend uses:

- world-space evaluated mesh triangles and their acoustic materials;
- adjustable sound-speed travel time;
- speaker directivity for point, spot, area, and laser modes;
- image-source early reflection paths with occlusion checks;
- frequency-band absorption and adjustable, frequency-dependent air absorption;
- a Sabine-formula diffuse reverb tail with channel decorrelation and wall-transmission occlusion, only when the source and listener are enclosed;
- up to 32 reflection and transmission bounces, with transmission through as many as 32 surfaces in the image-source path calculation.

Reflection-path generation has an optional native C accelerator in `blend_acoustics/native.c` (with the platform library beside it). Triangle intersection uses scalar Möller–Trumbore arithmetic, and the Python implementations remain available as portable fallbacks when the native library cannot be loaded. On Linux, rebuild the optional library with `gcc -O3 -shared -fPIC -std=c99 -o blend_acoustics/libblend_acoustics_native.so blend_acoustics/native.c`.

### Ray trace (BVH)

**Ray trace (BVH)** is an independent pure-NumPy geometric backend in `blend_acoustics/raytrace.py`. It builds a bounding-volume hierarchy over the evaluated room triangles for direct-path occlusion/transmission, beam-clipped image-source early reflections, and stochastic source rays. Reflection beams form a listener-independent solution tree: each candidate surface is clipped to the parent convex beam before its image source is reflected, so only geometrically reachable reflection patches are stored. Listener updates test the cached beams and validate result paths instead of re-enumerating the room surface product. BVH construction is iterative, sanitizes non-finite or degenerate geometry, and clamps ray/bounce/surface/path work to bounded limits so malformed scenes or extreme settings cannot exhaust recursion or memory. Each ray branches with bounded Monte Carlo probabilities for reflection, transmission, and absorption using cumulative frequency-band energy weights; transmission branches continue through the surface to later bounces. Specular returns remain available to later bounces, while diffuse hemisphere returns feed the late echogram so outward scattering stays on the incoming side and repeated surface bounces are not skipped. When GPU acceleration is available, ray batches use Blender's GPU compute intersection and refine the selected hit in float64 on the CPU; the portable BVH traversal produces the fallback.

Diffuse branch energy is accumulated into per-band echogram bins at the configured **Echogram bin width (ms)** and synthesized as band-limited decaying noise, with the same enclosure gate as the other geometric backends: open worlds do not receive a diffuse tail, while localized shadowed-corner arrivals remain available. The result is still a statistical/geometric approximation, not a phase-accurate wave solution. The offline renderer uses **Ray trace rays** and **Ray trace bounces**; preview uses **Real-time ray trace rays** and **Real-time ray trace bounces** for convolution but evaluates normalization from the offline ray/bounce reference so gain does not drift with preview quality. World BVH, the beam-clipped reflection solution tree, and listener-independent source rays are cached and reused across listener-only preview updates.

### Experimental wave-field backend

**Wave field (experimental)** uses `blend_acoustics/wave.py`, a staggered-grid 3D FDTD solver alongside the geometric backends. It includes approximate wall/material coupling, transmission, absorption, frequency-dependent air damping, absorbing domain boundaries, speaker directivity, spatial channel response, a causal source pulse, known pulse-delay compensation, and a physical direct-arrival gate. The grid-specific free-space calibration is only a numerical sanity check, not a full physical validation. In particular, coarse grids have grid-dependent dispersion and pulse width, and absorption or diffraction response should not be interpreted as sample-accurate full-bandwidth acoustics. Increase **Wave grid cell budget** for better resolution at additional CPU/memory cost. Offline rendering retains the requested duration; preview uses the bounded WAVE duration described above.

## Channel layouts and air absorption

Choose **Stereo**, **5.1 Surround**, or **7.1 Surround** under **Channel layout** in Scene properties or the Acoustics sidebar. Offline renders use 2, 6, or 8 WAV channels respectively. Real-time preview requests the matching channel count from an OpenAL audio device and reports a fallback warning if the device only supports stereo.

**Air absorption** can be enabled or disabled, and **Air absorption strength** adjusts the frequency-dependent attenuation multiplier.

## Sound visualization

Enable **Show sound visualization** in **Properties > Scene > Blend Acoustics** or the **Acoustics** sidebar. The viewport overlay shows sample sound rays, reflection hit points, and relative intensity. **Green** is low intensity, **yellow** is medium, and **red** is high. **Visualization rays** and **Visualization reflections** control the overlay density. The overlay is viewport-only and is excluded from acoustic rendering. The temporary Cycles emitter and camera exist only in the internal render scene, so the overlay is the only visible add-on geometry.

The output is normalized by default using a listener-independent reference peak shared by offline rendering and preview. For RAYTRACE, normalization uses the headroom from its own echogram tail reference (using the offline ray/bounce settings for preview parity), rather than a Sabine tail it does not render. Offline band filtering uses the full decoded source, matching preview even when the requested output is shorter than the source. Normalization provides headroom without cancelling physical distance attenuation, so a closer speaker still sounds louder than a distant one. Preview normalization gain is baked into the convolved audio samples rather than sent to `handle.volume`, because OpenAL clamps handle gain at `volume_maximum` (1.0); normalized preview therefore matches the baked WAV level, while handle volume remains a 0..1 crossfade envelope. This applies to the geometric and experimental WAVE paths as well. Increase reflection bounces, transmission bounces, surface limit, Cycles panorama resolution, WAVE grid budget, or output duration (up to 300 seconds) for more detailed renders; dense scenes can be slower. Real-time preview continues to use Blender's native `aud` engine for continuous playback, with optional GPU compute for reverb-tail noise and fast NumPy FFT convolution for short preview sources.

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

Run the asynchronous snapshot, real-device fallback, and partial-speaker failure regression:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/realtime_async_test.py
```

Run the live listener/speaker animation and fixed-location head-rotation regression:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/realtime_live_animation_test.py
```

Run the open-world, semi-outdoor parking-lot, cross-hallway, and dense multi-speaker regression:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/realtime_varied_scenes_test.py
```

Run the localized corner/diffraction regression, including a real Cycles pass:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/hallway_diffraction_test.py
```

Run the reusable Cycles session invalidation regression:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/cycles_session_test.py
```

Run the RAYTRACE BVH, echogram, cache, and render regression:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/raytrace_test.py
```

Run the experimental WAVE physics and offline/preview integration regression:

```
/home/soundsus/program/blender-5.3.0-linux-x64/blender --background --factory-startup \
  --python-exit-code 1 --python /home/soundsus/test/blendacoustics/tests/wave_test.py
```

The offline test creates a room, speaker, and listener, verifies that a non-WAV output path is preserved with a `.wav` suffix, renders `/tmp/opencode/blend_acoustics_smoke.m4a.wav`, and verifies that it is a non-silent stereo WAV that can be played. The real-time tests verify startup, live movement updates, material and geometry refresh without restarting the main audio handle, 5.1/7.1 OpenAL devices, reflections remaining audible when an opaque wall blocks the direct path, active Sabine reverb, GPU tail generation, forced NumPy fallback, bounded crossfade overlap and sound-reference cleanup, position continuity, bounce/duration settings beyond their former limits, and main-thread Cycles listener updates with clean shutdown. `tests/realtime_volume_test.py` checks that normalized and unnormalized preview buffers match baked WAV RMS/peak levels on OpenAL for both Image Source and Cycles, that handle volume stays within 0..1, and that fixed-reference normalization still preserves distance attenuation in preview. `tests/acoustics_consistency_test.py` additionally checks per-channel surround energy, offline/preview agreement, explicit-listener priority, camera fallback, long-distance attenuation with fixed-reference normalization in both offline and preview, absorption and direct-path gain, air absorption in direct and late-tail paths, open-world behavior, live room/corner distance behavior, an animated explicit listener, and the spherical human-head listener model (17.5 cm ear spacing, ITD, band-dependent shadowing, surround compatibility). `tests/cycles_device_test.py` checks the GPU default, both Cycles device paths, and restoration of the scene, materials, and Cycles preferences. `tests/realtime_scene_edit_test.py` checks adding and deleting speakers during an active Cycles preview and clean shutdown when the last speaker is removed. `tests/realtime_async_test.py` checks worker generations, coalescing, transactional normalization, deferred source/physics edits, disabled-speaker seed and source-file protection, real-device fallback, per-speaker failure retention, and clean shutdown when the last enabled speaker is disabled. `tests/realtime_live_animation_test.py` checks continuous listener/speaker transforms, fixed-location head rotation, bounded crossfades, and persistent audio handles. `tests/realtime_varied_scenes_test.py` checks LR head response, open-world and semi-outdoor parking-lot tail suppression, cross-hallway behavior without diffuse leakage, fixed-location rotation, and dense four-speaker preview updates. `tests/hallway_diffraction_test.py` checks localized corner energy without open-world tails in both geometric and Cycles paths, plus silent exteriors for a sealed opaque box with zero transmission, including Cycles real-time preview. `tests/wave_test.py` checks grid/material helpers, wall transmission, approximate fixed-grid spreading, directivity, air bands, multichannel output, causality, corner response, and normalized offline/preview parity. `tests/raytrace_test.py` checks BVH intersection and closely spaced transmitted walls, material/air absorption, echogram causality and enclosure behavior, cache reuse/invalidation and exact keys, convex beam-clipped reflection tree parity and pruning, repeated bounces and outward diffuse scattering, stochastic branch weights and transmission continuation, opaque final-leg occlusion, shared sound-speed handling, noise-factory forwarding, RAYTRACE normalization alignment, malformed-geometry sanitization, bounded reflection/ray inputs, cache failure recovery, GPU batch/worker fallback, and offline/preview parity.

## Design inspiration

[CycleAcoustics](https://superhivemarket.com/products/cycleacoustics) inspired the camera/listener workflow, scale-aware travel timing, Cycles ray-traced acoustic passes, and directionally panned multichannel impulse responses. Blend Acoustics implements its own plugin-local Cycles materials/AOV pass, a separate image-source fallback, an independent BVH ray-tracing/echogram backend, an experimental WAVE backend, and native real-time preview.

See [RESEARCH.md](RESEARCH.md) for the supplied-video review, Vercidium documentation findings, published-paper comparison, and design trade-offs.

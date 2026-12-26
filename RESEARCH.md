# Blend Acoustics research and design notes

Blend Acoustics is an independent Blender add-on. Vercidium Audio, CycleAcoustics, and the papers below are references, not bundled code, assets, or license dependencies. Vercidium's non-commercial licence therefore does not restrict this add-on's use in commercial projects.

## Published acoustics references

- **Jont B. Allen and David A. Berkley, “Image method for efficiently simulating small-room acoustics,” JASA 65(4), 943–950 (1979).** [DOI 10.1121/1.382599](https://doi.org/10.1121/1.382599). This is the basis for the image-source early-reflection approximation and convolution with source audio. The implementation keeps the method bounded and adds occlusion, transmission, directivity, and frequency-band air absorption; it does not claim to be a complete wave solver.
- **Michael Vorländer, “Simulation of the transient and steady-state sound propagation in rooms using a new combined ray-tracing/image-source algorithm,” JASA 86(1), 172–178 (1989).** [DOI 10.1121/1.398336](https://doi.org/10.1121/1.398336). The combined approach is the reference for using a ray-traced/Cycles pass alongside a cheaper image-source path.
- **Robert W. Young, “Sabine Reverberation Equation and Sound Power Calculations,” JASA 31(7), 912–921 (1959).** [DOI 10.1121/1.1907816](https://doi.org/10.1121/1.1907816). This informs the enclosed-room diffuse tail. The tail is disabled when rays can escape into the infinite Blender world, rather than treating an open world as a reverberant enclosure.
- **Zeyu Xu, Emanuël A. P. Habets, and Albert G. Prinn, “Simulating Sound Fields in Rooms with Arbitrary Geometries Using the Diffraction-Enhanced Image Source Method,” IWAENC 2024, 284–288.** [DOI 10.1109/IWAENC61483.2024.10693991](https://doi.org/10.1109/IWAENC61483.2024.10693991). This is a future diffraction reference. Diffraction is intentionally not presented as implemented yet.
- **Jaume Durany, Adan Garriga, and Toni Mateos, “Towards a realistic ray tracing for room acoustics,” JASA 123(5), 3769 (2008).** [DOI 10.1121/1.2935377](https://doi.org/10.1121/1.2935377). This motivates checking that graphics-oriented ray tracing remains acoustically coherent and frequency dependent.

The earlier DOI `10.1121/1.384301` is **not** the Allen–Berkley paper; Crossref identifies it as “Just-noticeable differences of frequency for masked tones.” The correct image-source DOI is `10.1121/1.382599`.

## Supplied video review

The supplied videos were reviewed through their YouTube pages and Gemini **ask AI** suggested-question answers, then checked against the documentation:

- [A First Look At Raytraced Audio](https://www.youtube.com/watch?v=u6EuAUjq92k)
- [I Built Raytraced Audio for Godot](https://www.youtube.com/watch?v=A6bPUXTlic8)
- [I Built Raytraced Audio for Unreal Engine](https://www.youtube.com/watch?v=7F04vSMKNCY)

Their common reference points are rays cast from sound sources/listeners, occlusion and permeation through geometry, material-dependent reverb, indoor/outdoor ambience, and viewport visualization of sound paths. The AI answers are treated as secondary summaries, not as proof of a feature; the implementation and the documentation are authoritative.

## Vercidium documentation findings

- [Threading architecture](https://vercidium.com/docs/advanced/threading-architecture): heavy ray tracing is split into preparation, ray-tracing, and analysis work on background threads. Blend Acoustics follows the same performance goal with Blender timers, persistent audio handles, bounded preview graphs, and crossfades rather than rebuilding the main audio source on every physics edit.
- [Trimming and refreshing](https://vercidium.com/docs/advanced/trimming-and-refreshing): valid trail prefixes are retained and only affected paths are recast. Blend Acoustics similarly preserves direct/reflection/reverb clock handles and replaces convolution graphs only when an acoustic or listener signature changes.
- [Echogram refinement](https://vercidium.com/docs/reverb/echogram-refinement): empty echogram bins can invalidate reverb estimates; granularity, ray count, and maximum echogram duration must be sufficient for the room. Blend Acoustics uses bounded impulse responses for preview (12 seconds maximum) and retains the requested duration for offline WAV output, while using a Sabine tail instead of claiming a full echogram solver.
- [Grouped reverb](https://vercidium.com/docs/reverb/grouped-reverb) and [clustering](https://vercidium.com/docs/advanced/clustering): similar emitters can share expensive reverb work. This is a useful future optimization for dense scenes; the current preview keeps per-speaker responses so their directivity and listener geometry remain explicit.
- [Unreal packaging](https://vercidium.com/docs/unreal/packaging): development and production SDK builds are separated, with production intended for shipping performance. Blend Acoustics ships a small Python add-on archive and does not depend on Vercidium binaries or debug windows.
- [Roadmap](https://vercidium.com/roadmap) and [GPU ray-tracing issue #7](https://github.com/vercidium-audio/support/issues/7): GPU-accelerated ray tracing is listed as an exploration feature, not confirmed shipped Vercidium functionality. Blend Acoustics' CPU/GPU Cycles selector and optional GPU tail-noise compute are independent implementations with CPU fallbacks.

## Current design and trade-offs

- **Solver type:** the current renderers are **geometric acoustics** (image-source and stochastic ray tracing). They are not FDTD, FEM, BEM, or spectral wave-field solvers. Wave effects such as diffraction around a 90° corner, interference, and modal resonances are outside the model's guarantees; geometric paths can predict silence where a real wave field still diffracts around a corner.
- **Cycles path tracing:** the default Cycles backend uses a temporary internal scene, acoustic materials, a tiny emissive cube, a panoramic camera, and a distance AOV. Cycles device defaults to GPU and falls back to CPU when unavailable; GPU preferences and the user's scene/render settings are restored afterward. Offline rendering uses the full quality controls, while real-time preview uses separate reduced resolution/sample controls on the acoustic worker. The image-source backend remains the fast alternative.
- **Shared physics:** the image-source backend uses `renderer._speaker_impulse_response` for both offline rendering and preview convolution. The Cycles backend uses the same `cycles.render_cycles_speaker` path for both, with source convolution enabled for WAV output and disabled for preview impulse generation.
- **Normalization:** offline rendering and preview share `renderer._normalization_reference_peak`, a fixed listener-independent reference level. Normalization provides headroom without cancelling physical distance attenuation, so closer speakers remain louder.
- **Real time:** persistent lightweight handles keep source lifetime stable. Replacement graphs crossfade only after they are ready, and the new voice seeks to the old voice's current position. Listener-only work runs on one background worker; physics refreshes remain synchronous and invalidate stale results. Rebuilds prune deleted Blender objects, discard stale worker records, and wait for any active worker before releasing audio/scene resources. GPU tail-noise compute runs only on the main thread, with the NumPy fallback in background workers. The streaming `aud` convolver is used when available, with NumPy convolution as the automatic fallback.
- **Acceleration:** surface/path limits, bounded preview impulse responses, reduced real-time Cycles resolution/samples, optional native reflection-path generation, and scalar triangle intersection keep interactive updates practical. Optional GPU tail-noise generation uses a NumPy fallback when Cycles owns the render context or from a background worker. Lower-resolution propagation fields and explicit diffraction remain possible later refinements, not hidden claims of the current implementation.
- **Realism limits:** absorption, scattering, transmission, air absorption, and the diffuse tail are approximations. Device channel fallback and the lack of a full diffraction/wave solution should be considered when evaluating acoustic accuracy.

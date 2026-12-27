"""Continuous real-time preview using Blender's native audio engine.

The offline renderer and this module share :func:`_speaker_impulse_response`.
Preview convolution therefore uses the same direct, reflected, transmitted,
air-absorption, surround, and Sabine-tail calculations as a WAV render.  The
small persistent handles keep source lifetime stable while replacement
convolution graphs crossfade instead of producing an audible restart.
"""

import hashlib
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import aud
import bpy
import numpy as np

from .properties import audio_channel_count
from .renderer import (
    _direct_band_amplitudes,
    _enclosure_factor,
    _evaluate_image_path,
    _fft_convolve,
    _frame_from_listener_transform,
    _listener_frame,
    _listener_transform,
    _load_source,
    _normalization_reference_peak,
    _path_band_amplitudes,
    _reflection_sequences,
    _scene_surfaces,
    _speaker_impulse_response,
    _speaker_seed_map,
    _speaker_source_sound,
    _speed_of_sound,
    _split_bands,
    _band_masks,
    _viewport_listener_transform,
)
from .gpu_accel import tail_noise as gpu_tail_noise


_state = None
_audio_devices = {}


def _handle_is_playing(handle):
    try:
        return bool(handle.status)
    except Exception:
        return False


def _object_pointer(obj):
    """Return an object's pointer, or None after Blender removes the object."""
    try:
        return obj.as_pointer()
    except (ReferenceError, RuntimeError):
        return None


def _mesh_content_signature(obj, depsgraph):
    """Hash evaluated mesh contents, including vertex-only edits.

    Counts and data pointers cannot detect moving a vertex in place.  Blender's
    foreach_get API copies the arrays in C, so this remains a compact main-
    thread signature rather than a Python loop over every vertex.  The result
    is only used for change detection; worker jobs receive immutable Surface
    snapshots instead of Blender RNA.
    """
    evaluated = obj.evaluated_get(depsgraph)
    mesh = None
    try:
        mesh = evaluated.to_mesh()
        if mesh is None:
            return None
        arrays = []
        coordinates = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        if coordinates.size:
            mesh.vertices.foreach_get("co", coordinates)
        arrays.append(("vertices", coordinates))
        loops = np.empty(len(mesh.loops), dtype=np.int32)
        if loops.size:
            mesh.loops.foreach_get("vertex_index", loops)
        arrays.append(("loops", loops))
        polygon_data = np.empty(len(mesh.polygons) * 3, dtype=np.int32)
        if polygon_data.size:
            mesh.polygons.foreach_get("loop_start", polygon_data[0::3])
            mesh.polygons.foreach_get("loop_total", polygon_data[1::3])
            mesh.polygons.foreach_get("material_index", polygon_data[2::3])
        arrays.append(("polygons", polygon_data))
        digest = hashlib.blake2b(digest_size=16)
        digest.update(b"blend-acoustics-mesh-v1\0")
        for label, array in arrays:
            digest.update(label.encode("ascii"))
            digest.update(repr(array.shape).encode("ascii"))
            digest.update(array.dtype.str.encode("ascii"))
            data = array.tobytes()
            digest.update(len(data).to_bytes(8, "little", signed=False))
            digest.update(data)
        return digest.digest()
    except Exception as exc:
        # Treat an extraction failure as a changed signature so the next
        # physics refresh can retry instead of silently retaining stale audio.
        return ("mesh-signature-error", type(exc).__name__, str(exc))
    finally:
        if mesh is not None:
            evaluated.to_mesh_clear()


def _live_voices(voices):
    """Iterate only voices whose Blender object still exists."""
    result = []
    for obj, handle in list(voices):
        if _object_pointer(obj) is not None:
            result.append((obj, handle))
    return result


# Short preview sources are convolved into an in-memory aud buffer instead of
# rebuilding three native convolver graphs on every listener movement.  A
# native graph costs ~120 ms to build and starves Blender's main thread; a
# NumPy FFT is single-digit milliseconds and yields the same physics.
_MAX_PREVIEW_SOURCE_SECONDS = 2.0
_MAX_PREVIEW_FFT_SIZE = 1 << 20


def _periodic_convolution_from_samples(
    source_bands, impulses, channels, rate, gain=1.0
):
    """Convolve a looping source into its steady-state periodic response.

    For a periodic source of period N, a longer impulse response wraps (folds)
    modulo N, so the resulting buffer loops without a seam or truncated tail.
    """
    length = len(source_bands[0]) if source_bands else 0
    if length <= 0:
        raise ValueError("The source contains no audio samples")
    fft_length = 1 << max(0, (2 * length - 2).bit_length())
    output = np.zeros((length, channels), dtype=np.float64)
    for band in range(3):
        source = np.asarray(source_bands[band], dtype=np.float64)
        if len(source) == 0:
            continue
        if len(source) != length:
            source = np.resize(source, length)
        source_fft = np.fft.rfft(source, fft_length)
        for channel in range(channels):
            impulse = np.asarray(impulses[band][:, channel], dtype=np.float64)
            if len(impulse) == 0:
                continue
            folded = np.zeros(length, dtype=np.float64)
            full_chunks = len(impulse) // length
            if full_chunks:
                folded += impulse[: full_chunks * length].reshape(
                    full_chunks, length
                ).sum(axis=0)
            remainder = len(impulse) - full_chunks * length
            if remainder:
                folded[:remainder] += impulse[full_chunks * length :]
            conv = np.fft.irfft(
                source_fft * np.fft.rfft(folded, fft_length), fft_length
            )
            wrapped = conv[:length].copy()
            tail = conv[length : 2 * length - 1]
            if len(tail):
                wrapped[: len(tail)] += tail
            output[:, channel] += wrapped
    if gain != 1.0:
        output *= gain
    sound = aud.Sound.buffer(output.astype(np.float32), rate).loop(-1)
    return sound, [sound]


def _numpy_convolution_from_samples(
    source, source_bands, impulses, channels, rate, loop, gain=1.0
):
    """Convolve immutable NumPy arrays without requiring an aud convolver."""
    if loop:
        return _periodic_convolution_from_samples(
            source_bands, impulses, channels, rate, gain
        )
    impulse_length = impulses[0].shape[0]
    output_length = max(1, len(source) + impulse_length - 1)
    fft_length = 1 << max(0, (output_length - 1).bit_length())
    output = np.zeros((output_length, channels), dtype=np.float64)
    for band in range(3):
        source_band = np.asarray(source_bands[band], dtype=np.float64)
        if len(source_band) == 0:
            continue
        source_fft = np.fft.rfft(source_band, fft_length)
        for channel in range(channels):
            impulse = np.asarray(
                impulses[band][:, channel], dtype=np.float64
            )
            if len(impulse) == 0:
                continue
            convolved = np.fft.irfft(
                source_fft * np.fft.rfft(impulse, fft_length), fft_length
            )[:output_length]
            if len(convolved) < output_length:
                convolved = np.pad(convolved, (0, output_length - len(convolved)))
            output[:, channel] += convolved
    if gain != 1.0:
        output *= gain
    sound = aud.Sound.buffer(output.astype(np.float32), rate)
    return sound, [sound]


def _use_fast_preview_convolution(job, impulses):
    bands = job.get("source_band_samples")
    if not bands:
        return False
    source_length = len(bands[0])
    if source_length <= 0:
        return False
    rate = max(1, int(job.get("rate", 48000)))
    if job.get("loop"):
        return source_length <= int(_MAX_PREVIEW_SOURCE_SECONDS * rate)
    impulse_length = max((len(impulse) for impulse in impulses), default=0)
    if impulse_length <= 0:
        return False
    output_length = source_length + impulse_length - 1
    fft_length = 1 << max(0, (output_length - 1).bit_length())
    return fft_length <= _MAX_PREVIEW_FFT_SIZE


def _preview_peak_estimate(source_bands, impulses):
    """Estimate a loop-safe convolution peak without reading an infinite aud stream.

    Band-limited noise has a approximately Gaussian peak distribution. Eight
    RMS units provide headroom for the summed bands while retaining distance
    attenuation and the relative absorption of each path.
    """
    source_energy = []
    for band in source_bands:
        if len(band) == 0:
            source_energy.append(0.0)
        else:
            source_energy.append(float(np.dot(band, band)) / len(band))
    peak = 0.0
    channels = impulses[0].shape[1]
    for channel in range(channels):
        variance = 0.0
        for band in range(3):
            impulse = impulses[band][:, channel]
            impulse_energy = float(np.dot(impulse, impulse))
            variance += source_energy[band] * impulse_energy
        peak = max(peak, 8.0 * math.sqrt(max(0.0, variance)))
    return peak


def _compute_convolution_impulses(job):
    """Compute impulse responses for one snapshot job.

    Image-source, RAYTRACE, and WAVE physics operate on snapshots and pure
    NumPy/BVH data and may run on the audio worker.  Cycles renders Blender
    data and must run on Blender's main thread.
    """
    settings = job["settings"]
    obj = job["obj"]
    listener_frame = job["listener_frame"]
    listener_position, listener_forward, listener_right, listener_up = listener_frame
    backend = getattr(settings, "acoustic_backend", "IMAGE_SOURCE")
    if backend == "WAVE":
        # FDTD operates on the immutable snapshot and NumPy arrays, so it can
        # use the same background worker as image-source physics.
        from .wave import render_wave_speaker

        return render_wave_speaker(
            obj,
            listener_position,
            listener_forward,
            listener_right,
            listener_up,
            job["surfaces"],
            job["bounds"],
            settings,
            job["source_band_samples"],
            job["rate"],
            job["length"],
            job["speed"],
            job["seed"],
            convolve_source=False,
            channels=job["channels"],
            max_cells=getattr(settings, "wave_max_cells", 65536),
            max_seconds=min(12.0, float(getattr(settings, "wave_max_seconds", 12.0))),
        )
    if backend == "CYCLES":
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Cycles real-time preview must render on Blender's main thread")
        render_scene = job.get("render_scene")
        if render_scene is None:
            raise ValueError("Cycles real-time preview requires a Blender scene")
        from .cycles import render_cycles_speaker

        return render_cycles_speaker(
            obj,
            render_scene,
            listener_position,
            listener_forward,
            listener_right,
            listener_up,
            job["surfaces"],
            job["bounds"],
            settings,
            job["source_band_samples"],
            job["rate"],
            job["length"],
            job["speed"],
            job["seed"],
            resolution=getattr(settings, "realtime_cycles_resolution", 32),
            samples=getattr(settings, "realtime_cycles_samples", 1),
            convolve_source=False,
            noise_factory=job.get("noise_factory"),
            tail_cache=job.get("tail_cache"),
            noise_id=job.get("noise_id"),
            session=job.get("cycles_session"),
        )
    return _speaker_impulse_response(
        obj,
        listener_position,
        listener_forward,
        listener_right,
        listener_up,
        job["surfaces"],
        job["bounds"],
        settings,
        job["rate"],
        job["length"],
        job["speed"],
        job["seed"],
        channels=job["channels"],
        noise_factory=job.get("noise_factory"),
        tail_cache=job.get("tail_cache"),
        noise_id=job.get("noise_id"),
        raytrace_cache=job.get("raytrace_cache"),
        raytrace_rays=(
            getattr(settings, "realtime_raytrace_rays", 64)
            if backend == "RAYTRACE" else None
        ),
        raytrace_bounces=(
            getattr(settings, "realtime_raytrace_bounces", 3)
            if backend == "RAYTRACE" else None
        ),
    )


def _assemble_convolution_sound(job, impulses):
    """Turn impulse responses into an audible loop/buffer sound.

    Short preview sources use an in-memory NumPy FFT convolution buffer.
    Longer sources retain the streaming aud convolver graph, with the NumPy
    streaming fallback when an aud build lacks convolution support.  The
    normalization gain is baked into the audio samples rather than a handle's
    volume: OpenAL clamps source gain at volume_maximum (1.0), which would
    otherwise leave normalized preview much quieter than the baked WAV.
    """
    pool = None
    loop = job["loop"]
    rate = job["rate"]
    gain = job.get("normalization_gain")
    if gain is None:
        gain = 1.0
    gain = float(gain)
    if not math.isfinite(gain) or gain <= 0.0:
        gain = 1.0
    sound = None
    refs = None
    if _use_fast_preview_convolution(job, impulses):
        try:
            sound, refs = _numpy_convolution_from_samples(
                job["source_samples"],
                job["source_band_samples"],
                impulses,
                job["channels"],
                rate,
                loop,
                gain,
            )
        except Exception:
            sound = None
            refs = None
    if sound is None:
        try:
            pool = aud.ThreadPool(1)
            convolved = []
            refs = []
            band_sounds = job["band_sounds"]
            for band in range(3):
                source_sound = band_sounds[band]
                if loop:
                    source_sound = source_sound.loop(-1)
                # ConvolverReader convolves corresponding input/output channels
                # independently. The band buffers are duplicated across channels
                # to preserve explicit 5.1/7.1 gains. Scaling the impulse keeps
                # the linear convolution output scaled without a gain filter on
                # the streaming convolver graph.
                band_impulse = impulses[band]
                if gain != 1.0:
                    band_impulse = band_impulse * gain
                impulse_sound = aud.Sound.buffer(
                    band_impulse.astype(np.float32), rate
                )
                impulse_response = aud.ImpulseResponse(impulse_sound)
                convolved.append(source_sound.convolver(impulse_response, pool))
                refs.extend((source_sound, impulse_sound, impulse_response))
            sound = convolved[0]
            for other in convolved[1:]:
                sound = sound.mix(other)
            refs.extend(convolved)
            refs.append(sound)
        except Exception:
            # A limited aud build can lack convolution support. NumPy still
            # produces the same multichannel physics in that case.
            sound, refs = _numpy_convolution_from_samples(
                job["source_samples"],
                job["source_band_samples"],
                impulses,
                job["channels"],
                rate,
                loop,
                gain,
            )
            pool = None
    settings = job["settings"]
    peak = 0.0
    if getattr(settings, "normalize", False):
        # Keep normalization independent of the current listener position.
        # Normal worker jobs have already resolved this from the full immutable
        # snapshot; the fallback also supports direct synchronous callers.
        normalization_peak = job.get("normalization_peak")
        if normalization_peak is None:
            normalization_peak = _normalization_reference_peak(
                job["source_samples"],
                job["obj"],
                settings,
                surfaces=job.get("surfaces"),
                bounds=job.get("bounds"),
                sample_rate=job.get("rate"),
                raytrace_cache=job.get("raytrace_cache"),
                seed=job.get("seed", 17),
            )
        peak = max(0.0, float(normalization_peak))
    return {
        "pointer": job["pointer"],
        "sound": sound,
        "sounds": refs,
        "pool": pool,
        "peak": peak,
        "gain": gain,
    }


def _prepare_convolution_sound(
    obj,
    pointer,
    band_sounds,
    source_samples,
    source_band_samples,
    listener_frame,
    surfaces,
    bounds,
    settings,
    rate,
    length,
    speed,
    seed,
    channels,
    noise_factory,
    loop,
    normalization_peak=None,
    normalization_gain=1.0,
    render_scene=None,
    tail_cache=None,
    noise_id=None,
    cycles_session=None,
    raytrace_cache=None,
):
    """Build one audible graph from an immutable snapshot.

    Image-source graphs may be prepared on the background worker.  Cycles
    creates temporary Blender data and calls the render operator, so it is
    strictly restricted to Blender's main thread.
    """
    job = {
        "obj": obj,
        "pointer": pointer,
        "band_sounds": band_sounds,
        "source_samples": source_samples,
        "source_band_samples": source_band_samples,
        "listener_frame": listener_frame,
        "surfaces": surfaces,
        "bounds": bounds,
        "settings": settings,
        "rate": rate,
        "length": length,
        "speed": speed,
        "seed": seed,
        "channels": channels,
        "noise_factory": noise_factory,
        "loop": loop,
        "normalization_peak": normalization_peak,
        "normalization_gain": normalization_gain,
        "render_scene": render_scene,
        "tail_cache": tail_cache,
        "noise_id": noise_id,
        "cycles_session": cycles_session,
        "raytrace_cache": raytrace_cache,
    }
    impulses = _compute_convolution_impulses(job)
    return _assemble_convolution_sound(job, impulses)


def _snapshot_clock_values(job):
    """Compute non-audible reflection/reverb clock values from a snapshot.

    These values update the persistent silent handles; the audible convolution
    graph is the source of the actual sound.  Keeping this work beside the
    worker snapshot prevents path and enclosure probes from blocking Blender's
    timer thread during animation.
    """
    settings = job["settings"]
    obj = job["obj"]
    listener_position = job["listener_frame"][0]
    surfaces = job["surfaces"]
    source_position = np.array(
        tuple(obj.matrix_world.translation), dtype=np.float64
    )
    sequences = job.get("clock_sequences")
    if sequences is None:
        sequences = _reflection_sequences(
            len(surfaces),
            getattr(settings, "max_reflections", 2),
            getattr(settings, "max_reflection_paths", 512),
            seed=job["seed"],
        )
    reflection_volume = 0.0
    for sequence in sequences:
        path = _evaluate_image_path(
            source_position, listener_position, sequence, surfaces
        )
        if path is None:
            continue
        amplitudes = _path_band_amplitudes(
            obj, path, sequence, listener_position, surfaces, settings
        )
        reflection_volume = max(reflection_volume, float(np.max(amplitudes)))
    reverb_factor = 0.0
    if (
        getattr(settings, "diffuse_reverb", False)
        and surfaces
        and job["bounds"] is not None
    ):
        reverb_factor = _enclosure_factor(
            source_position, listener_position, surfaces, job["bounds"]
        )
    return {
        "reflection": reflection_volume,
        "reverb": float(reverb_factor),
    }


def _prepare_with_clock(job):
    """Prepare audio and, independently, its silent-handle metadata."""
    prepare_job = dict(job)
    prepare_job.pop("clock_sequences", None)
    prepare_job.pop("normalization_error", None)
    prepared = _prepare_convolution_sound(**prepare_job)
    try:
        prepared["clock"] = _snapshot_clock_values(job)
    except Exception:
        # A metadata failure must not discard an otherwise healthy audio graph.
        prepared["clock"] = None
    return prepared


def _resolve_normalization_jobs(jobs, include_cycles=False):
    """Resolve listener-independent normalization peaks for snapshot jobs.

    Background workers receive immutable snapshots and skip Cycles, whose
    reference render needs Blender's main thread.  The synchronous Cycles path
    passes ``include_cycles=True``.  Normalization is transactional: if any
    reference fails, every speaker in the replacement set is rejected so no
    mixed-gain set can be installed over the last validated graph set.
    """
    errors = {}
    total_peak = 0.0
    normalize = False

    def included(job):
        is_cycles = getattr(job.get("settings"), "acoustic_backend", "IMAGE_SOURCE") == "CYCLES"
        return not is_cycles or include_cycles

    for job in jobs:
        if not included(job) or not getattr(job.get("settings"), "normalize", False):
            continue
        normalize = True
        try:
            if job.get("normalization_error") is not None:
                raise RuntimeError(job["normalization_error"])
            peak = job.get("normalization_peak")
            if peak is None:
                peak = _normalization_reference_peak(
                    job["source_samples"],
                    job["obj"],
                    job["settings"],
                    surfaces=job["surfaces"],
                    bounds=job["bounds"],
                    sample_rate=job["rate"],
                    raytrace_cache=job.get("raytrace_cache"),
                    seed=job["seed"],
                )
            peak = max(0.0, float(peak))
            if not math.isfinite(peak):
                peak = 0.0
            job["normalization_peak"] = peak
            total_peak += peak
        except Exception as exc:
            errors[job["pointer"]] = str(exc)
    if errors:
        # Do not calculate a shared gain from only the successful speakers.
        # Returning errors for the whole set makes _install_convolution keep
        # the previous validated graph set and its shared normalization gain.
        for job in jobs:
            if included(job):
                errors.setdefault(
                    job["pointer"],
                    "Normalization reference failed; keeping the previous graph set",
                )
        return errors
    normalization_gain = (
        0.95 / total_peak if normalize and total_peak > 1.0e-12 else 1.0
    )
    for job in jobs:
        if included(job):
            job["normalization_gain"] = normalization_gain
    return errors


def _convolution_worker(jobs):
    """Prepare image-source graphs away from Blender's main/timer thread."""
    normalization_errors = _resolve_normalization_jobs(jobs)
    prepared = []
    for job in jobs:
        settings = job.get("settings")
        if getattr(settings, "acoustic_backend", "IMAGE_SOURCE") == "CYCLES":
            # Cycles creates Blender data and calls the render operator; it must
            # never run off the main thread, even if a stale job reaches here.
            prepared.append(
                {
                    "pointer": job["pointer"],
                    "error": "Cycles real-time preview must render on Blender's main thread",
                }
            )
            continue
        if job["pointer"] in normalization_errors:
            prepared.append(
                {
                    "pointer": job["pointer"],
                    "error": normalization_errors[job["pointer"]],
                }
            )
            continue
        try:
            prepared.append(_prepare_with_clock(job))
        except Exception as exc:
            # Keep the previous graph playing if a snapshot cannot be built.
            prepared.append({"pointer": job["pointer"], "error": str(exc)})
    return prepared


def _graph_worker(entries):
    """Assemble already-rendered impulses into aud graphs off the main thread."""
    prepared = []
    for entry in entries:
        job = entry["job"]
        error = entry.get("error")
        if error is not None:
            prepared.append({"pointer": job["pointer"], "error": error})
            continue
        try:
            prepared.append(_assemble_convolution_sound(job, entry["impulses"]))
        except Exception as exc:
            prepared.append({"pointer": job["pointer"], "error": str(exc)})
    return prepared


def _get_audio_device(requested_channels):
    if requested_channels in _audio_devices:
        return _audio_devices[requested_channels]
    try:
        # OpenAL can create a true multichannel device. The default device
        # often silently falls back to stereo when given a channel count.
        device = aud.Device(type="OpenAL", channels=requested_channels)
    except Exception:
        try:
            device = aud.Device(channels=requested_channels)
        except Exception:
            device = aud.Device()
    # Keep devices alive for the lifetime of the add-on. Blender's aud
    # bindings can otherwise invalidate handles when a device is collected.
    _audio_devices[requested_channels] = device
    return device


def _explicit_listener_object(scene):
    listener = scene.blend_acoustics.listener_object
    if listener is not None:
        try:
            if listener.blend_acoustics_listener.enabled:
                return listener
        except ReferenceError:
            pass
    return None


class RealtimePreview:
    def __init__(self, scene):
        self.scene = scene
        self.warnings = []
        self._configure_device()
        self.active = True
        self.voices = []  # Persistent direct-path handles (see _make_clock).
        self.reflection_voices = []  # Persistent reflection-path handles.
        self.reverb_voices = []  # Persistent reverb-enclosure handles.
        self.convolution_voices = []  # Audible, crossfaded convolution handles.
        self.sounds = []
        self._direct_clock_sounds = []
        self._reflection_sounds = []
        self._reverb_sounds = []
        self._reflection_path_data = []
        self._base_sounds = {}
        self._band_sounds = {}
        self._source_samples = {}
        self._source_band_samples = {}
        self._speaker_seeds = {}
        self._convolution_records = []
        self._convolution_pools = []
        self._tail_cache = {}
        self._normalization_peaks = {}
        self._cycles_session = None
        self._raytrace_cache = None
        self._direct_bvh = None
        self._convolution_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="Blend Acoustics"
        )
        self._convolution_future = None
        self._convolution_future_generation = -1
        self._convolution_generation = 0
        self._pending_convolution = None
        # Source/physics edits invalidate the current result immediately but
        # defer resource destruction until its worker has finished.  The last
        # validated graph keeps playing while that worker is drained.
        self._deferred_rebuild = None
        self.convolution_sounds = []
        self.surfaces = []
        self.bounds = None
        self._physics_signature_value = None
        self._speaker_signature_value = None
        self._source_signature_value = None
        self._listener_signature_value = None
        self._loop_value = None
        self._reverb_enclosure_signature_value = None
        self._reverb_factor_values = {}
        self._clock_values = {}
        self._clock_dirty = True
        self.update_interval = 1.0 / max(1, scene.blend_acoustics.realtime_update_hz)
        self._crossfade_seconds = 0.08
        try:
            self._build()
        except Exception:
            self.active = False
            try:
                self._convolution_executor.shutdown(wait=True, cancel_futures=True)
            finally:
                self._close_cycles_session()
                try:
                    self.device.stopAll()
                except Exception:
                    pass
            raise

    def _configure_device(self):
        settings = self.scene.blend_acoustics
        requested = audio_channel_count(settings)
        self.device = _get_audio_device(requested)
        self.requested_channels = requested
        try:
            actual_channels = int(self.device.channels)
        except (TypeError, ValueError, AttributeError):
            actual_channels = requested
        self.channels = max(1, actual_channels)
        self.device_rate = max(8000, int(self.device.rate))
        self.rate = max(8000, int(settings.sample_rate))
        self.warnings = []
        if self.channels != requested:
            self.warnings.append(
                f"Audio device uses {self.channels} channels instead of {requested}; using device fallback"
            )

    def _remove_sound(self, sound):
        try:
            self.sounds.remove(sound)
        except ValueError:
            pass

    def _configure_handle(self, handle, volume=0.0, looping=False, relative=True):
        handle.relative = relative
        handle.location = (0.0, 0.0, 0.0)
        handle.orientation = (1.0, 0.0, 0.0, 0.0)
        handle.attenuation = 0.0
        handle.cone_angle_inner = 360.0
        handle.cone_angle_outer = 360.0
        handle.cone_volume_outer = 1.0
        handle.distance_reference = 1.0
        handle.distance_maximum = 1000.0
        handle.volume = volume
        # Convolution sources are looped before convolving when requested;
        # looping the convolver handle as well would double-loop the graph.
        handle.loop_count = -1 if looping else 0

    def _make_clock(self, volume=0.0, relative=True):
        """Make a lightweight persistent handle for source/path lifetime.

        ``aud.Sound`` graphs are immutable. These silent loop handles let the
        existing direct/reflection/reverb handles survive acoustic refreshes;
        the audible convolution records below are crossfaded independently.
        """
        sound = aud.Sound.buffer(
            np.zeros((16, 1), dtype=np.float32), self.rate
        ).loop(-1)
        handle = self.device.play(sound)
        self._configure_handle(handle, volume=volume, looping=True, relative=relative)
        self.sounds.append(sound)
        return sound, handle

    def _clear_convolution_record(self, record):
        try:
            record["handle"].stop()
        except Exception:
            pass
        # The mixed graph is a distinct object from the per-band convolver
        # sounds, so release both the reference list and the audible sound.
        for sound in record.get("sounds", ()):
            self._remove_sound(sound)
        self._remove_sound(record.get("sound"))
        pool = record.get("pool")
        if pool in self._convolution_pools:
            self._convolution_pools.remove(pool)
        try:
            self._convolution_records.remove(record)
        except ValueError:
            pass

    def _clear_convolution(self):
        for record in list(self._convolution_records):
            self._clear_convolution_record(record)
        self._convolution_records.clear()
        self._convolution_pools.clear()
        self.convolution_voices = []
        self.convolution_sounds = []

    def _update_convolution_list(self):
        self.convolution_voices = [
            (record["obj"], record["handle"])
            for record in self._convolution_records
            if not record["fading_out"]
        ]
        self.convolution_sounds = [
            record["sound"]
            for record in self._convolution_records
            if not record["fading_out"]
        ]

    def _prune_removed_objects(self):
        """Drop voices and records whose Blender object was deleted.

        Blender invalidates RNA pointers immediately, so touching a removed
        object raises ``ReferenceError``.  A speaker can be deleted while a
        Cycles or audio worker is preparing its next graph; prune before any
        bookkeeping reads the object and let the next update rebuild.
        """
        live = []
        for obj, handle in list(self.voices):
            if _object_pointer(obj) is None:
                try:
                    handle.stop()
                except Exception:
                    pass
                continue
            live.append((obj, handle))
        self.voices = live

        for attribute in ("reflection_voices", "reverb_voices"):
            voices = []
            for obj, handle in list(getattr(self, attribute)):
                if _object_pointer(obj) is None:
                    try:
                        handle.stop()
                    except Exception:
                        pass
                    continue
                voices.append((obj, handle))
            setattr(self, attribute, voices)

        self._reflection_path_data = [
            entry
            for entry in self._reflection_path_data
            if _object_pointer(entry[0]) is not None
        ]
        for record in list(self._convolution_records):
            if _object_pointer(record["obj"]) is None:
                self._clear_convolution_record(record)
        self._update_convolution_list()

    def _update_convolution_fades(self):
        now = time.monotonic()
        desired = {}
        for record in list(self._convolution_records):
            handle = record["handle"]
            if not _handle_is_playing(handle):
                self._clear_convolution_record(record)
                continue
            start = record.get("fade_start")
            if start is None:
                volume = record["fade_to"]
            else:
                progress = min(
                    1.0,
                    max(0.0, (now - start) / max(self._crossfade_seconds, 1.0e-4)),
                )
                volume = record["fade_from"] + (
                    record["fade_to"] - record["fade_from"]
                ) * progress
                if progress >= 1.0:
                    record["fade_start"] = None
            desired[id(record)] = max(0.0, float(volume))
            if record["fading_out"] and record["fade_start"] is None:
                self._clear_convolution_record(record)

        # Repeated edits can interrupt a fade before it completes.  Old graphs
        # fade out linearly while the new one fades in; without a shared budget
        # several faded-in graphs can overlap and briefly add up.  Cap each
        # non-fading graph so its volume plus still-fading graphs for the same
        # speaker never exceeds the normalized target gain.
        fading_volume = {}
        for record in self._convolution_records:
            if record["fading_out"]:
                pointer = _object_pointer(record["obj"])
                fading_volume[pointer] = fading_volume.get(pointer, 0.0) + desired.get(
                    id(record), 0.0
                )
        active_volume = {}
        for record in self._convolution_records:
            key = id(record)
            if key not in desired:
                continue
            volume = desired[key]
            if not record["fading_out"]:
                pointer = _object_pointer(record["obj"])
                allowed = max(
                    0.0,
                    float(record["fade_to"])
                    - fading_volume.get(pointer, 0.0)
                    - active_volume.get(pointer, 0.0),
                )
                volume = min(volume, allowed)
                active_volume[pointer] = active_volume.get(pointer, 0.0) + volume
            record["handle"].volume = volume
        self._update_convolution_list()

    def _clear_reflection_voices(self):
        for _, handle in self.reflection_voices:
            try:
                handle.stop()
            except Exception:
                pass
        self.reflection_voices.clear()
        for sound in self._reflection_sounds:
            self._remove_sound(sound)
        self._reflection_sounds.clear()
        self._reflection_path_data.clear()

    def _clear_reverb_voices(self):
        for _, handle in self.reverb_voices:
            try:
                handle.stop()
            except Exception:
                pass
        self.reverb_voices.clear()
        for sound in self._reverb_sounds:
            self._remove_sound(sound)
        self._reverb_sounds.clear()

    def _clear_direct_voices(self):
        for _, handle in self.voices:
            try:
                handle.stop()
            except Exception:
                pass
        self.voices.clear()
        for sound in self._direct_clock_sounds:
            self._remove_sound(sound)
        self._direct_clock_sounds.clear()

    def _rebuild_reflections(self, listener_frame=None):
        """Refresh lightweight reflection handles without touching direct audio."""
        self._clear_reflection_voices()
        settings = self.scene.blend_acoustics
        if settings.max_reflections <= 0 or not self.surfaces:
            return
        if listener_frame is None:
            listener_frame = _listener_frame(self.scene)
        listener_position = listener_frame[0]
        for obj, _ in _live_voices(self.voices):
            if not obj.blend_acoustics_emitter.enabled:
                continue
            pointer = _object_pointer(obj)
            if pointer is None or pointer not in self._band_sounds:
                continue
            self._clock_values.setdefault(pointer, {})["reflection"] = 0.0
            source_position = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
            sequences = _reflection_sequences(
                len(self.surfaces),
                settings.max_reflections,
                settings.max_reflection_paths,
                seed=self._speaker_seeds.get(pointer, 17),
            )
            valid_paths = []
            maximum = 0.0
            for sequence in sequences:
                path = _evaluate_image_path(
                    source_position, listener_position, sequence, self.surfaces
                )
                if path is None:
                    continue
                amplitudes = _path_band_amplitudes(
                    obj, path, sequence, listener_position, self.surfaces, settings
                )
                valid_paths.append((sequence, float(np.max(amplitudes))))
                maximum = max(maximum, float(np.max(amplitudes)))
            self._clock_values.setdefault(pointer, {})["reflection"] = maximum
            if not valid_paths:
                continue
            sound, handle = self._make_clock(volume=min(1.0, max(0.0, maximum)))
            self._reflection_sounds.append(sound)
            self.reflection_voices.append((obj, handle))
            for sequence, _ in valid_paths:
                self._reflection_path_data.append((obj, handle, sequence))

    def _reverb_factors(self, listener_position):
        """Return one enclosure factor per speaker and its change signature.

        Listener and speaker animation must not evaluate the enclosure probes
        twice (once for the signature and again for the clock handles).  The
        factors are also cached for :meth:`_update_clock_volumes`.
        """
        settings = self.scene.blend_acoustics
        factors = {}
        signature = []
        for obj, _ in _live_voices(self.voices):
            pointer = _object_pointer(obj)
            props = obj.blend_acoustics_emitter
            factor = 0.0
            if (
                settings.diffuse_reverb
                and props.enabled
                and self.surfaces
                and self.bounds is not None
                and pointer is not None
            ):
                source_position = np.array(
                    tuple(obj.matrix_world.translation), dtype=np.float64
                )
                factor = _enclosure_factor(
                    source_position, listener_position, self.surfaces, self.bounds
                )
            factors[pointer] = float(factor)
            signature.append((pointer, round(float(factor), 6)))
        return factors, tuple(signature)

    def _reverb_enclosure_signature(self, listener_position):
        return self._reverb_factors(listener_position)[1]

    def _sync_reverb_voices(self, factors, signature):
        """Keep reverb clock handles alive while their gain changes.

        Only a change in the set of audible speakers recreates handles.  A
        smooth enclosure-factor change during animation just updates volume.
        """
        desired = {
            pointer for pointer, factor in factors.items() if factor > 0.0
        }
        existing = {
            _object_pointer(obj) for obj, _ in _live_voices(self.reverb_voices)
        }
        if desired != existing:
            self._clear_reverb_voices()
            for obj, _ in _live_voices(self.voices):
                pointer = _object_pointer(obj)
                factor = float(factors.get(pointer, 0.0))
                if pointer is None or factor <= 0.0:
                    continue
                sound, handle = self._make_clock(volume=factor)
                self._reverb_sounds.append(sound)
                self.reverb_voices.append((obj, handle))
        for obj, handle in _live_voices(self.reverb_voices):
            pointer = _object_pointer(obj)
            handle.volume = max(0.0, min(1.0, float(factors.get(pointer, 0.0))))
        self._reverb_factor_values = dict(factors)
        self._reverb_enclosure_signature_value = signature
        for pointer, factor in factors.items():
            self._clock_values.setdefault(pointer, {})["reverb"] = float(factor)

    def _apply_clock_values(self, updates):
        """Apply worker-computed reflection/reverb gains without rebuilding audio."""
        for pointer, value in updates.items():
            if value is not None:
                self._clock_values.setdefault(pointer, {}).update(value)
        factors = {}
        signature = []
        for obj, _ in _live_voices(self.voices):
            pointer = _object_pointer(obj)
            if pointer is None:
                continue
            value = self._clock_values.get(pointer, {})
            factor = float(
                value.get(
                    "reverb", self._reverb_factor_values.get(pointer, 0.0)
                )
            )
            factors[pointer] = factor
            signature.append((pointer, round(factor, 6)))
        self._sync_reverb_voices(factors, tuple(signature))
        for obj, handle in _live_voices(self.reflection_voices):
            pointer = _object_pointer(obj)
            if pointer is None:
                continue
            value = self._clock_values.get(pointer, {})
            handle.volume = max(
                0.0, min(1.0, float(value.get("reflection", 0.0)))
            )

    def _rebuild_reverb(self, listener_position=None):
        self._clear_reverb_voices()
        if listener_position is None:
            listener_position = _listener_frame(self.scene)[0]
        factors, signature = self._reverb_factors(listener_position)
        self._sync_reverb_voices(factors, signature)

    def _impulse_length(self):
        settings = self.scene.blend_acoustics
        # Native convolution streams an infinite source; bounding the IR keeps
        # geometry updates responsive even for the 300-second offline setting.
        seconds = min(12.0, max(0.05, float(settings.duration)))
        return max(16, int(round(seconds * self.rate)))

    def _numpy_convolution_sound(self, obj, impulses):
        """Fallback for Blender builds without a working aud convolver."""
        pointer = obj.as_pointer()
        return _numpy_convolution_from_samples(
            self._source_samples[pointer],
            self._source_band_samples[pointer],
            impulses,
            self.channels,
            self.rate,
            self.scene.blend_acoustics.realtime_loop,
        )

    def _install_convolution(self, prepared):
        """Start prepared voices and crossfade from the currently audible ones."""
        self._prune_removed_objects()
        valid = [record for record in prepared if "error" not in record]
        if prepared and not valid:
            for record in prepared:
                if "error" in record:
                    print(f"Blend Acoustics real-time update failed: {record['error']}")
            # A failed replacement must not fade out the last known-good graph.
            return
        error_pointers = {
            record.get("pointer") for record in prepared if "error" in record
        }
        clock_updates = {
            record["pointer"]: record.get("clock")
            for record in valid
            if record.get("clock") is not None
        }
        if clock_updates:
            self._apply_clock_values(clock_updates)
        for record in prepared:
            if "error" in record:
                print(f"Blend Acoustics real-time update failed: {record['error']}")
        now = time.monotonic()
        initial_playback_position = None
        for record in self._convolution_records:
            if not record["fading_out"] and _handle_is_playing(record["handle"]):
                try:
                    initial_playback_position = float(record["handle"].position)
                except Exception:
                    pass
                break
        # Only the currently active graph needs to crossfade out. Older
        # already-fading records are cleared so rapid listener/absorption
        # updates cannot accumulate overlapping convolution graphs, handles,
        # or sound references.
        for record in list(self._convolution_records):
            if record["fading_out"]:
                self._clear_convolution_record(record)
        fade_records = []
        new_records = []
        for record in self._convolution_records:
            # If only one speaker's replacement failed, keep that speaker's
            # previous graph active while the other speakers crossfade.
            if _object_pointer(record["obj"]) in error_pointers:
                continue
            if not record["fading_out"]:
                record["fading_out"] = True
                record["fade_start"] = now
                record["fade_from"] = max(0.0, float(record["handle"].volume))
                record["fade_to"] = 0.0
                fade_records.append(record)

        # Normalization is baked into each graph's samples. The handle volume
        # is only a 0..1 crossfade envelope: OpenAL clamps playback gain at
        # volume_maximum (1.0), so a handle cannot amplify a quiet graph to
        # match a normalized WAV render.
        voices = {obj.as_pointer(): obj for obj, _ in _live_voices(self.voices)}
        for prepared_record in valid:
            pointer = prepared_record["pointer"]
            obj = voices.get(pointer)
            if obj is None or not obj.blend_acoustics_emitter.enabled:
                continue
            # Read the old voice again after graph generation. Building a dense
            # graph can take longer than the crossfade itself.
            playback_position = initial_playback_position
            for record in reversed(self._convolution_records):
                if _object_pointer(record["obj"]) != pointer or not _handle_is_playing(
                    record["handle"]
                ):
                    continue
                try:
                    playback_position = float(record["handle"].position)
                except Exception:
                    pass
                break
            sound = prepared_record["sound"]
            handle = self.device.play(sound)
            self._configure_handle(handle, volume=0.0, looping=False, relative=True)
            if playback_position is not None:
                try:
                    handle.position = playback_position
                except Exception:
                    # Some streaming readers cannot seek until their first
                    # buffer has been queued; the crossfade still covers it.
                    pass
            pool = prepared_record.get("pool")
            if pool is not None:
                self._convolution_pools.append(pool)
            record = {
                "obj": obj,
                "handle": handle,
                "sound": sound,
                "sounds": prepared_record["sounds"],
                "pool": pool,
                "peak": prepared_record.get("peak", 0.0),
                "gain": float(prepared_record.get("gain", 1.0)),
                "fading_out": False,
                "fade_start": now,
                "fade_from": 0.0,
                "fade_to": 1.0,
            }
            self._convolution_records.append(record)
            self.sounds.append(sound)
            new_records.append(record)

        # Do not start the fade before the potentially expensive graph build.
        crossfade_start = time.monotonic()
        for record in fade_records + new_records:
            record["fade_start"] = crossfade_start
        self._update_convolution_list()

    def _convolution_jobs(self, listener_frame):
        """Snapshot live Blender state into main-thread-safe worker jobs."""
        settings = self.scene.blend_acoustics
        snapshot_settings = self._snapshot_settings()
        backend = getattr(settings, "acoustic_backend", "IMAGE_SOURCE")
        length = self._impulse_length()
        speed = _speed_of_sound(snapshot_settings)
        use_gpu_noise = bool(getattr(snapshot_settings, "realtime_gpu", True))
        noise_factory = gpu_tail_noise if use_gpu_noise else None
        noise_id = "gpu" if use_gpu_noise else "numpy"
        cycles_session = None
        if backend == "CYCLES":
            cycles_session = self._get_cycles_session()
        elif self._cycles_session is not None:
            self._close_cycles_session()
        raytrace_cache = self._get_raytrace_cache() if backend == "RAYTRACE" else None
        clock_sequences = {}
        for obj, _, sequence in self._reflection_path_data:
            pointer = _object_pointer(obj)
            if pointer is not None:
                clock_sequences.setdefault(pointer, []).append(sequence)
        jobs = []
        for obj, _ in _live_voices(self.voices):
            if not obj.blend_acoustics_emitter.enabled:
                continue
            pointer = _object_pointer(obj)
            if pointer is None or pointer not in self._band_sounds:
                continue
            snapshot_obj = self._snapshot_emitter(obj)
            source_samples = self._source_samples[pointer]
            # Cycles normalization needs Blender's main thread, so resolve it
            # here with the same cache as before.  A failure is recorded on the
            # job and handled transactionally by the synchronous resolver;
            # background workers instead resolve their own immutable jobs.
            normalization_peak = None
            normalization_error = None
            if backend == "CYCLES" and getattr(snapshot_settings, "normalize", False):
                cache_key = (pointer, self.rate)
                if cache_key in self._normalization_peaks:
                    normalization_peak = self._normalization_peaks[cache_key]
                else:
                    try:
                        normalization_peak = _normalization_reference_peak(
                            source_samples,
                            snapshot_obj,
                            snapshot_settings,
                            surfaces=self.surfaces,
                            bounds=self.bounds,
                            sample_rate=self.rate,
                            raytrace_cache=raytrace_cache,
                            seed=self._speaker_seeds.get(pointer, 17),
                        )
                        self._normalization_peaks[cache_key] = normalization_peak
                    except Exception as exc:
                        normalization_error = str(exc)
            jobs.append(
                {
                    "obj": snapshot_obj,
                    "pointer": pointer,
                    "band_sounds": self._band_sounds[pointer],
                    "source_samples": source_samples,
                    "source_band_samples": self._source_band_samples[pointer],
                    "listener_frame": listener_frame,
                    "surfaces": self.surfaces,
                    "bounds": self.bounds,
                    "settings": snapshot_settings,
                    "rate": self.rate,
                    "length": length,
                    "speed": speed,
                    "seed": self._speaker_seeds.get(pointer, 17),
                    "channels": self.channels,
                    "noise_factory": noise_factory,
                    "noise_id": noise_id,
                    "tail_cache": self._tail_cache,
                    "loop": bool(snapshot_settings.realtime_loop),
                    "normalization_peak": normalization_peak,
                    "normalization_error": normalization_error,
                    # Cycles uses the main thread and may pass the live scene;
                    # image-source worker jobs must never receive it.
                    "render_scene": self.scene if backend == "CYCLES" else None,
                    "cycles_session": cycles_session,
                    "raytrace_cache": raytrace_cache,
                    "clock_sequences": tuple(clock_sequences.get(pointer, ())),
                }
            )
        for job in jobs:
            # The selected worker/synchronous resolver replaces this with the
            # shared gain after all normalization references succeed.
            job["normalization_gain"] = 1.0
        return jobs

    def _refresh_convolution(self, listener_frame=None):
        """Rebuild the audible convolution graph synchronously on the main thread."""
        if listener_frame is None:
            listener_frame = _listener_frame(self.scene)
        self._invalidate_convolution_job(wait=True)
        jobs = self._convolution_jobs(listener_frame)
        normalization_errors = _resolve_normalization_jobs(
            jobs, include_cycles=True
        )
        prepared = []
        for job in jobs:
            if job["pointer"] in normalization_errors:
                prepared.append(
                    {"pointer": job["pointer"], "error": normalization_errors[job["pointer"]]}
                )
                continue
            try:
                prepared.append(_prepare_with_clock(job))
            except Exception as exc:
                prepared.append({"pointer": job["pointer"], "error": str(exc)})
        self._install_convolution(prepared)

    def _snapshot_emitter(self, obj):
        """Copy RNA values into a worker-safe speaker snapshot."""
        props = obj.blend_acoustics_emitter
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
        return SimpleNamespace(
            matrix_world=obj.matrix_world.copy(),
            blend_acoustics_emitter=SimpleNamespace(
                **{name: getattr(props, name) for name in names}
            ),
        )

    def _snapshot_settings(self):
        settings = self.scene.blend_acoustics
        names = (
            "acoustic_backend",
            "cycles_device",
            "cycles_resolution",
            "realtime_cycles_resolution",
            "realtime_cycles_samples",
            "wave_max_cells",
            "wave_max_seconds",
            "raytrace_rays",
            "realtime_raytrace_rays",
            "raytrace_bounces",
            "realtime_raytrace_bounces",
            "raytrace_bin_ms",
            "air_absorption",
            "air_absorption_strength",
            "diffuse_reverb",
            "max_reflections",
            "max_transmission_bounces",
            "max_reflection_paths",
            "max_surfaces",
            "duration",
            "sound_speed",
            "temperature_c",
            "channel_layout",
            "normalize",
            "realtime_gpu",
            "realtime_loop",
            "sample_rate",
            "use_viewport_listener",
        )
        return SimpleNamespace(**{name: getattr(settings, name) for name in names})

    def _get_cycles_session(self):
        if self._cycles_session is None:
            from .cycles import CyclesPreviewSession

            self._cycles_session = CyclesPreviewSession()
        return self._cycles_session

    def _get_raytrace_cache(self):
        if self._raytrace_cache is None:
            from .raytrace import RayTraceCache

            self._raytrace_cache = RayTraceCache()
        return self._raytrace_cache

    def _close_cycles_session(self):
        session = self._cycles_session
        self._cycles_session = None
        if session is not None:
            try:
                session.close()
            except Exception:
                pass

    @staticmethod
    def _discard_convolution_result(prepared):
        """Release references from a result that will never be installed."""
        if not prepared:
            return
        for record in prepared:
            if "error" in record:
                continue
            # These sounds were created by the worker but never played.  Drop
            # their references without calling aud.Sound.data() on a streaming
            # or looping reader.
            record["sounds"] = ()
            record["sound"] = None
            record["pool"] = None

    def _invalidate_convolution_job(self, wait=True):
        # This generation is an explicit-invalidations epoch, not a per-frame
        # counter.  A completed worker result remains installable while newer
        # frames are coalesced; only physics/source/stop invalidation discards
        # an in-flight result.
        self._convolution_generation += 1
        self._pending_convolution = None
        future = self._convolution_future
        if future is None:
            return
        if wait:
            # A rebuild can stop audio handles and replace sounds while the
            # worker still owns its copies.  This path is used only for an
            # immediate rebuild/stop, never for ordinary animation.  Deferred
            # scene edits use wait=False and finish after the worker drains.
            self._convolution_future = None
            try:
                prepared = future.result()
            except Exception:
                prepared = None
            self._discard_convolution_result(prepared)
        elif future.done():
            # There is no running worker to keep alive.  Drop its result now;
            # a still-running invalidated job is consumed by the deferred
            # rebuild poller or by _poll_convolution.
            self._convolution_future = None
            try:
                prepared = future.result()
            except Exception:
                prepared = None
            self._discard_convolution_result(prepared)

    def _defer_rebuild(self, kind):
        """Invalidate now, but rebuild only after the old worker is drained.

        ``source`` includes loop/sample-rate/channel changes and therefore
        needs a full audio-buffer rebuild.  A source request also supersedes a
        pending physics request.  Repeated edits while waiting do not advance
        the invalidation epoch again; the final rebuild reads the latest scene.
        """
        was_deferred = self._deferred_rebuild is not None
        if kind == "source" or self._deferred_rebuild == "source":
            self._deferred_rebuild = "source"
        elif not was_deferred:
            self._deferred_rebuild = "physics"
        if not was_deferred:
            self._invalidate_convolution_job(wait=False)
        if self._convolution_future is None:
            self._finish_deferred_rebuild()

    def _finish_deferred_rebuild(self):
        kind = self._deferred_rebuild
        if kind is None:
            return
        self._deferred_rebuild = None
        if kind == "source":
            self._build()
        else:
            self._refresh_physics()

    def _poll_deferred_rebuild(self):
        """Drain an invalidated worker without installing its result."""
        future = self._convolution_future
        if future is not None:
            if not future.done():
                self._update_convolution_fades()
                return
            self._convolution_future = None
            try:
                prepared = future.result()
            except Exception:
                prepared = None
            self._discard_convolution_result(prepared)
        self._finish_deferred_rebuild()

    def _queue_convolution(self, listener_frame):
        """Queue the newest listener frame without blocking the UI thread.

        Cycles renders temporary Blender data and calls the render operator, so
        its rebuild stays synchronous on Blender's main thread.  Image-source,
        RAYTRACE, and WAVE physics use the background worker.  While that worker
        is busy, only the newest frame is retained.  A newer pending frame
        supersedes the in-flight result, which is discarded rather than briefly
        audible; the last validated graph remains playing until the newest one
        is ready.
        """
        if not self.active:
            return
        settings = self.scene.blend_acoustics
        backend = getattr(settings, "acoustic_backend", "IMAGE_SOURCE")
        if backend == "CYCLES":
            # Cycles panorama renders must run on the main thread; the short
            # NumPy buffer graph makes the whole rebuild fast enough to keep
            # listener motion synchronous without a background Cycles job.
            self._invalidate_convolution_job(wait=True)
            jobs = self._convolution_jobs(listener_frame)
            normalization_errors = _resolve_normalization_jobs(
                jobs, include_cycles=True
            )
            prepared = []
            for job in jobs:
                if job["pointer"] in normalization_errors:
                    prepared.append(
                        {
                            "pointer": job["pointer"],
                            "error": normalization_errors[job["pointer"]],
                        }
                    )
                    continue
                try:
                    prepared.append(_prepare_with_clock(job))
                except Exception as exc:
                    prepared.append({"pointer": job["pointer"], "error": str(exc)})
            self._install_convolution(prepared)
            return
        if self._convolution_future is not None:
            # Coalesce movement while a worker is busy.  Do not advance the
            # invalidation epoch: a newer pending frame supersedes the running
            # result, which is discarded rather than briefly audible.
            self._pending_convolution = listener_frame
            return
        self._pending_convolution = None
        jobs = self._convolution_jobs(listener_frame)
        if not jobs:
            return
        generation = self._convolution_generation
        future = self._convolution_executor.submit(_convolution_worker, jobs)
        self._convolution_future = future
        self._convolution_future_generation = generation

    def _poll_convolution(self):
        future = self._convolution_future
        if future is None or not future.done():
            return
        self._convolution_future = None
        generation = self._convolution_future_generation
        try:
            prepared = future.result()
        except Exception as exc:
            print(f"Blend Acoustics real-time worker failed: {exc}")
            # Keep the current graph audible when the replacement cannot be
            # prepared; an empty result would otherwise crossfade it out.
            prepared = None
        install = (
            self.active
            and generation == self._convolution_generation
            and self._pending_convolution is None
            and prepared is not None
        )
        if install:
            # A newer frame supersedes this completed result.  Keep the last
            # validated graph playing until the newest snapshot is ready; never
            # briefly play an older frame between coalesced updates.
            self._install_convolution(prepared)
        else:
            self._discard_convolution_result(prepared)
        pending = self._pending_convolution
        self._pending_convolution = None
        if pending is not None and self.active:
            self._queue_convolution(pending)

    def _refresh_physics(self, listener_frame=None):
        settings = self.scene.blend_acoustics
        self._invalidate_convolution_job(wait=True)
        if listener_frame is None:
            listener_frame = _listener_frame(self.scene)
        self._normalization_peaks.clear()
        self.surfaces, self.bounds = _scene_surfaces(
            self.scene, settings.max_surfaces
        )
        self._direct_bvh = None
        position, orientation = _listener_transform(self.scene)
        self.device.listener_location = tuple(position)
        self.device.listener_orientation = tuple(orientation)
        self._rebuild_reflections(listener_frame)
        self._rebuild_reverb(listener_frame[0])
        self._update_clock_volumes(listener_frame)
        self._clock_dirty = False
        if getattr(settings, "acoustic_backend", "IMAGE_SOURCE") in {"WAVE", "RAYTRACE"}:
            self._queue_convolution(listener_frame)
        else:
            self._refresh_convolution(listener_frame)
        # The deferred poller returns immediately after this method.  Record
        # the snapshot that was just scheduled so the same edit is not rebuilt
        # again on the next timer tick.
        self._source_signature_value = self._source_signature()
        self._physics_signature_value = self._physics_signature()
        self._speaker_signature_value = self._speaker_signature()
        self._listener_signature_value = self._listener_signature()
        self._loop_value = settings.realtime_loop

    def _physics_signature(self):
        """Signature for world geometry, materials, and acoustic settings.

        Speaker transforms are deliberately excluded: moving a speaker changes
        the convolution snapshot, but not the room surfaces or reflection
        sequence bookkeeping.
        """
        settings = self.scene.blend_acoustics
        parts = [
            getattr(settings, "acoustic_backend", "IMAGE_SOURCE"),
            getattr(settings, "cycles_device", "CPU"),
            getattr(settings, "realtime_cycles_resolution", 32),
            getattr(settings, "realtime_cycles_samples", 1),
            getattr(settings, "wave_max_cells", 65536),
            round(float(getattr(settings, "wave_max_seconds", 12.0)), 6),
            getattr(settings, "raytrace_rays", 256),
            getattr(settings, "realtime_raytrace_rays", 64),
            getattr(settings, "raytrace_bounces", 4),
            getattr(settings, "realtime_raytrace_bounces", 3),
            round(float(getattr(settings, "raytrace_bin_ms", 5.0)), 6),
            settings.diffuse_reverb,
            round(settings.duration, 6),
            getattr(settings, "realtime_gpu", True),
            getattr(settings, "normalize", False),
            settings.air_absorption,
            round(settings.air_absorption_strength, 6),
            settings.max_reflections,
            getattr(settings, "max_transmission_bounces", 4),
            settings.max_reflection_paths,
            settings.max_surfaces,
            round(settings.temperature_c, 6),
            round(getattr(settings, "sound_speed", 343.0), 6),
        ]
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for obj in self.scene.objects:
            if obj.type == "MESH" and not obj.hide_render:
                matrix = tuple(round(value, 5) for row in obj.matrix_world for value in row)
                parts.append(
                    (
                        "mesh",
                        obj.name,
                        obj.data.as_pointer(),
                        _mesh_content_signature(obj, depsgraph),
                        matrix,
                    )
                )
                for slot in obj.material_slots:
                    material = slot.material
                    if material is None or not hasattr(material, "blend_acoustics"):
                        parts.append(None)
                        continue
                    props = material.blend_acoustics
                    parts.append(
                        (
                            material.name,
                            round(props.absorption_low, 6),
                            round(props.absorption_mid, 6),
                            round(props.absorption_high, 6),
                            round(props.scattering, 6),
                            round(props.transmission, 6),
                        )
                    )
        return tuple(parts)

    def _speaker_signature(self):
        """Signature for emitter transforms and source directivity.

        These edits require a fresh convolution and clock gains, but do not
        require re-extracting meshes or rebuilding reflection sequences.
        """
        parts = []
        for obj in self.scene.objects:
            emitter = obj.blend_acoustics_emitter
            if not emitter.enabled:
                continue
            parts.append(
                (
                    "speaker",
                    obj.name,
                    emitter.mode,
                    round(emitter.power_db, 6),
                    round(emitter.beam_angle, 6),
                    round(emitter.blend, 6),
                    emitter.area_shape,
                    round(emitter.area_size, 6),
                    round(emitter.area_size_y, 6),
                    round(emitter.divergence, 6),
                    tuple(
                        round(value, 5)
                        for row in obj.matrix_world
                        for value in row
                    ),
                )
            )
        return tuple(parts)

    def _source_signature(self):
        settings = self.scene.blend_acoustics
        voice_objects = set()
        for obj, _ in _live_voices(self.voices):
            pointer = _object_pointer(obj)
            if pointer is not None:
                voice_objects.add(pointer)
        parts = [settings.channel_layout, settings.sample_rate]
        for obj in self.scene.objects:
            emitter = obj.blend_acoustics_emitter
            pointer = _object_pointer(obj)
            if not emitter.enabled and pointer not in voice_objects:
                continue
            source = _speaker_source_sound(obj)
            parts.append(
                (
                    pointer,
                    emitter.enabled,
                    source.as_pointer() if source is not None else None,
                    source.filepath if source is not None else None,
                    source.packed_file is not None if source is not None else False,
                )
            )
        return tuple(parts)

    def _frame_signature(self, listener_frame):
        return tuple(round(float(value), 6) for array in listener_frame for value in array)

    def _listener_signature(self):
        return self._frame_signature(_listener_frame(self.scene))

    def _build(self):
        self._invalidate_convolution_job()
        settings = self.scene.blend_acoustics
        # Match offline decoding/physics and WAV output.  aud.Device may use a
        # different playback rate and resamples the buffer during playback.
        self.rate = max(8000, int(settings.sample_rate))
        requested = audio_channel_count(settings)
        if requested != self.requested_channels:
            self.device.stopAll()
            self._configure_device()
        speakers = [
            obj
            for obj in self.scene.objects
            if obj.blend_acoustics_emitter.enabled
        ]
        if not speakers:
            raise ValueError("Add and enable at least one acoustic speaker")

        self.device.stopAll()
        self._clear_convolution()
        self._clear_direct_voices()
        self._clear_reflection_voices()
        self._clear_reverb_voices()
        self._base_sounds = {}
        self._band_sounds = {}
        self._source_samples = {}
        self._source_band_samples = {}
        self._speaker_seeds = {}
        self._normalization_peaks.clear()
        self._clock_dirty = True
        self.surfaces, self.bounds = _scene_surfaces(
            self.scene, settings.max_surfaces
        )
        self._direct_bvh = None
        listener_frame = _listener_frame(self.scene)
        self._speaker_seeds = _speaker_seed_map(self.scene)

        for obj in speakers:
            source, warning = _load_source(_speaker_source_sound(obj), self.rate)
            if warning:
                self.warnings.append(warning)
            source = np.asarray(source, dtype=np.float64).reshape(-1)
            if len(source) == 0:
                from .renderer import _generated_signal

                source = _generated_signal(self.rate)
            self._source_samples[obj.as_pointer()] = source
            base_sound = aud.Sound.buffer(source.astype(np.float32).reshape(-1, 1), self.rate)
            self._base_sounds[obj.as_pointer()] = base_sound
            masks = _band_masks(len(source), self.rate)
            bands = _split_bands(source, masks)
            self._source_band_samples[obj.as_pointer()] = bands
            multichannel_bands = []
            for band in bands:
                band_data = np.repeat(
                    band.astype(np.float32).reshape(-1, 1), self.channels, axis=1
                )
                multichannel_bands.append(
                    aud.Sound.buffer(band_data, self.rate)
                )
            self._band_sounds[obj.as_pointer()] = tuple(multichannel_bands)
            sound, handle = self._make_clock(relative=False)
            self._direct_clock_sounds.append(sound)
            self.voices.append((obj, handle))

        self._rebuild_reflections(listener_frame)
        self._rebuild_reverb(listener_frame[0])
        if getattr(settings, "acoustic_backend", "IMAGE_SOURCE") in {"WAVE", "RAYTRACE"}:
            self._queue_convolution(listener_frame)
        else:
            self._refresh_convolution(listener_frame)
        self._source_signature_value = self._source_signature()
        self._physics_signature_value = self._physics_signature()
        self._speaker_signature_value = self._speaker_signature()
        self._listener_signature_value = self._listener_signature()
        self._loop_value = settings.realtime_loop
        self.update()

    def _update_clock_volumes(self, listener_frame):
        settings = self.scene.blend_acoustics
        listener_position = listener_frame[0]
        backend = getattr(settings, "acoustic_backend", "IMAGE_SOURCE")
        direct_raytrace_bvh = None
        if backend == "RAYTRACE":
            from .raytrace import direct_band_amplitudes

            if self._direct_bvh is None:
                self._direct_bvh = self._get_raytrace_cache().get_world(
                    self.surfaces
                )
            direct_raytrace_bvh = self._direct_bvh
        for obj, handle in _live_voices(self.voices):
            if not _handle_is_playing(handle):
                continue
            if not obj.blend_acoustics_emitter.enabled:
                handle.volume = 0.0
                continue
            if backend == "RAYTRACE":
                amplitudes = direct_band_amplitudes(
                    obj,
                    listener_position,
                    self.surfaces,
                    settings,
                    bvh=direct_raytrace_bvh,
                )
            else:
                amplitudes = _direct_band_amplitudes(
                    obj, listener_position, self.surfaces, settings
                )
            handle.location = tuple(obj.matrix_world.translation)
            handle.orientation = tuple(obj.matrix_world.to_quaternion())
            handle.volume = max(0.0, min(1.0, float(np.max(amplitudes))))

        # Reflection and enclosure probes are computed by the worker snapshot
        # and applied on installation.  The timer only reuses those cached
        # gains, so a dense hallway does not stall Blender on every frame.
        for obj, handle in _live_voices(self.reflection_voices):
            pointer = _object_pointer(obj)
            if not _handle_is_playing(handle) or pointer is None:
                continue
            if not obj.blend_acoustics_emitter.enabled:
                handle.volume = 0.0
                continue
            value = self._clock_values.get(pointer, {})
            handle.volume = max(
                0.0, min(1.0, float(value.get("reflection", 0.0)))
            )

        for obj, handle in _live_voices(self.reverb_voices):
            if not _handle_is_playing(handle):
                continue
            pointer = _object_pointer(obj)
            if not obj.blend_acoustics_emitter.enabled or not settings.diffuse_reverb:
                handle.volume = 0.0
                continue
            handle.volume = max(
                0.0,
                min(1.0, float(self._reverb_factor_values.get(pointer, 0.0))),
            )

    def _has_pending_fades(self):
        for record in self._convolution_records:
            if record["fading_out"] or record.get("fade_start") is not None:
                return True
        return False

    def update(self):
        if not self.active:
            return
        if not any(
            obj.blend_acoustics_emitter.enabled for obj in self.scene.objects
        ):
            # The last speaker may be disabled or deleted between timer ticks.
            # Stop through the normal global path rather than letting _build()
            # raise and leaving a stale direct voice audible.
            stop_realtime()
            return
        if self._deferred_rebuild is not None:
            # A source/physics edit invalidates the old result immediately.
            # Do not install it or destroy audio/scene resources until its
            # worker has drained; the last validated graph remains audible.
            # A source edit arriving during a physics wait upgrades the pending
            # rebuild, since _refresh_physics alone cannot decode new buffers.
            settings = self.scene.blend_acoustics
            if (
                settings.realtime_loop != self._loop_value
                or self._source_signature() != self._source_signature_value
            ):
                self._defer_rebuild("source")
            if self._deferred_rebuild is not None:
                self._poll_deferred_rebuild()
            return

        settings = self.scene.blend_acoustics
        current_source_signature = self._source_signature()
        if (
            settings.realtime_loop != self._loop_value
            or current_source_signature != self._source_signature_value
        ):
            # Check explicit source edits before polling a completed worker;
            # otherwise an old source could be installed briefly first.
            self._defer_rebuild("source")
            return

        bpy.context.view_layer.update()
        current_physics_signature = self._physics_signature()
        current_speaker_signature = self._speaker_signature()
        position, orientation = _listener_transform(self.scene)
        listener_frame = _frame_from_listener_transform(position, orientation)
        current_listener_signature = self._frame_signature(listener_frame)
        physics_changed = current_physics_signature != self._physics_signature_value
        speaker_changed = current_speaker_signature != self._speaker_signature_value
        listener_changed = current_listener_signature != self._listener_signature_value

        if physics_changed:
            # The old job owns immutable surfaces and audio references.  Drain
            # it without blocking Blender, then extract the new world and
            # rebuild.  This also prevents a completed stale result from being
            # installed before the edit is noticed.
            self._defer_rebuild("physics")
            return

        # If a transform changed after the worker finished but before this
        # update, mark that frame as pending *before* polling.  The completed
        # older result is then discarded instead of becoming an audible
        # intermediate graph.  _poll_convolution submits the newest frame.
        if (listener_changed or speaker_changed) and self._convolution_future is not None:
            self._pending_convolution = listener_frame
        self._poll_convolution()
        self._prune_removed_objects()

        # Use this one frame for path generation, convolution, and the native
        # device listener so explicit listeners cannot be overridden midway.
        listener_position = listener_frame[0]
        if listener_changed or self._clock_dirty:
            self.device.listener_location = tuple(position)
            self.device.listener_orientation = tuple(orientation)

        if speaker_changed:
            # A source move changes the listener-independent normalization
            # reference, but must not wait for or rebuild the room BVH/reflection
            # voices.  The worker coalesces these frames instead.
            self._normalization_peaks.clear()

        if (listener_changed or speaker_changed) and self._convolution_future is None:
            # If polling already submitted the pending frame, its future is
            # non-None and this must not enqueue a duplicate identical frame.
            self._queue_convolution(listener_frame)

        if speaker_changed or listener_changed or self._clock_dirty:
            self._update_clock_volumes(listener_frame)
            self._clock_dirty = False
        if speaker_changed or listener_changed or self._has_pending_fades():
            self._update_convolution_fades()
        self._physics_signature_value = current_physics_signature
        self._speaker_signature_value = current_speaker_signature
        self._listener_signature_value = current_listener_signature
        self.update_interval = 1.0 / max(1, settings.realtime_update_hz)

    def stop(self):
        self.active = False
        self._deferred_rebuild = None
        self._invalidate_convolution_job()
        # A worker may still own image-source aud graphs. Finish it before
        # releasing those objects during Blender shutdown.
        self._convolution_executor.shutdown(wait=True, cancel_futures=True)
        try:
            self.device.stopAll()
        except Exception:
            pass
        self._clear_convolution()
        self._clear_direct_voices()
        self._clear_reflection_voices()
        self._clear_reverb_voices()
        self._base_sounds.clear()
        self._band_sounds.clear()
        self._source_samples.clear()
        self._source_band_samples.clear()
        self._speaker_seeds.clear()
        self._loop_value = None
        self._reverb_enclosure_signature_value = None
        self._raytrace_cache = None
        self._close_cycles_session()


def _timer_callback():
    global _state
    state = _state
    if state is None or not state.active:
        return None
    try:
        state.update()
    except Exception as exc:
        print(f"Blend Acoustics real-time preview stopped: {exc}")
        state.stop()
        _state = None
        return None
    if not state.active:
        return None
    return state.update_interval


def start_realtime(scene):
    global _state
    stop_realtime()
    speakers = [obj for obj in scene.objects if obj.blend_acoustics_emitter.enabled]
    if not speakers:
        raise ValueError("Add and enable at least one acoustic speaker")
    state = RealtimePreview(scene)
    _state = state
    if scene.blend_acoustics.show_sound_visualization:
        from .visualization import update_sound_visualization

        update_sound_visualization(scene)
    bpy.app.timers.register(_timer_callback, first_interval=state.update_interval)
    return state


def stop_realtime():
    global _state
    state = _state
    _state = None
    if state is not None:
        state.stop()
    try:
        if bpy.app.timers.is_registered(_timer_callback):
            bpy.app.timers.unregister(_timer_callback)
    except (RuntimeError, ValueError):
        pass

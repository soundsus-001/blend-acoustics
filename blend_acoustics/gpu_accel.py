"""Optional GPU compute helpers for acoustic rendering.

Blender exposes compute shaders through :mod:`gpu`.  The helpers in this
module are deliberately small and defensive: a failure to initialize a GPU,
compile a shader, or read back a result returns ``None`` so the caller uses its
NumPy/BVH fallback.  Failures are retried after a short cooldown instead of
permanently disabling acceleration.

Blender owns its compute context on the main thread, so background audio
workers never initialize or touch a GPU context.  The callers fall back to
their portable CPU implementation there.

Two kernels are provided:

* :func:`tail_noise` generates white noise for the shared diffuse tail.
* :func:`ray_cast_batch` intersects a batch of rays with acoustic triangles.
  The RAYTRACE backend uses it for its source-ray batches on the main thread;
  exact triangle distances are refined on the CPU before building hits.
"""

import threading
import time

import numpy as np


_shader_cache = {}
_gpu_retry_after = 0.0
_RETRY_COOLDOWN_SECONDS = 2.0
_MAX_BATCH_RAYS = 4096
_MAX_BATCH_TRIANGLES = 4096


def _numpy_tail_noise(length, seed):
    """Portable fallback for callers that explicitly request tail noise."""
    rng = np.random.default_rng(int(seed))
    return rng.uniform(-1.0, 1.0, int(length)).astype(np.float64)


def _gpu_ready():
    """Return True when this thread may safely use Blender's GPU module."""
    if threading.current_thread() is not threading.main_thread():
        return False
    if time.monotonic() < _gpu_retry_after:
        return False
    return True


def _clear_shader_cache():
    # GPU objects can be invalidated when Blender recreates its context.  Drop
    # every cached shader after a failure so a stale handle is never reused.
    _shader_cache.clear()


def _read_storage_float(storage, count):
    """Read *count* float32 values from a GPU storage buffer as float64."""
    readback = storage.read()
    values = None
    # Vulkan readback is raw bytes; bytes() avoids the slow per-element Python
    # list conversion in Buffer.to_list().
    try:
        raw = bytes(readback)
    except Exception:
        raw = None
    if raw is not None and len(raw) == count * 4:
        values = np.frombuffer(raw, dtype="<f4", count=count).astype(np.float64)
    elif hasattr(readback, "to_list"):
        listed = np.asarray(readback.to_list(), dtype=np.float64)
        if listed.size == count:
            values = listed
        elif listed.size >= count * 4:
            raw = listed.astype(np.uint8).tobytes()
            values = np.frombuffer(raw, dtype="<f4", count=count).astype(
                np.float64
            )
    if values is None or values.shape != (count,):
        raise RuntimeError("unexpected GPU readback layout")
    if not np.all(np.isfinite(values)):
        raise RuntimeError("GPU output was not finite")
    return values


def _tail_shader():
    import gpu

    shader = _shader_cache.get("tail_noise")
    if shader is not None:
        return shader
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(64)
    info.storage_buf(0, "float[]", "items", qualifiers={"READ", "WRITE"})
    info.push_constant("INT", "SEED")
    info.push_constant("INT", "LENGTH")
    info.compute_source(
        """
        uint hash_value(uint value) {
          value ^= value >> 16;
          value *= 0x7feb352dU;
          value ^= value >> 15;
          value *= 0x846ca68bU;
          value ^= value >> 16;
          return value;
        }
        void main() {
          uint index = gl_GlobalInvocationID.x;
          if (index >= uint(LENGTH)) {
            return;
          }
          uint random_bits = hash_value(index + uint(SEED));
          float random_value = float(random_bits) / 4294967295.0 * 2.0 - 1.0;
          items[index] = random_value;
        }
        """
    )
    shader = gpu.shader.create_from_info(info)
    _shader_cache["tail_noise"] = shader
    return shader


def tail_noise(length, sample_rate, decay, seed):
    """Return GPU-generated white noise for the shared acoustic tail.

    Returns ``None`` when no GPU compute context is available in the current
    thread/backend.  Callers then generate the identical distribution in
    NumPy.  Blender's :mod:`gpu` module owns its context on the main thread, so
    background audio workers never attempt to create one.
    """
    global _gpu_retry_after
    length = int(length)
    if length < 64 or not _gpu_ready():
        return None
    try:
        import gpu

        gpu.init()
        shader = _tail_shader()
        buffer = gpu.types.Buffer(
            "FLOAT", [length], np.zeros(length, dtype=np.float32)
        )
        storage = gpu.types.GPUStorageBuf(buffer)
        shader.storage_block("items", storage)
        # Avoid recompiling a shader for every seed/length.
        shader.uniform_int("SEED", int(seed) & 0x7FFFFFFF)
        shader.uniform_int("LENGTH", length)
        groups = (length + 63) // 64
        gpu.compute.dispatch(shader, groups, 1, 1)
        values = _read_storage_float(storage, length)
        _gpu_retry_after = 0.0
        return values
    except Exception:
        _clear_shader_cache()
        _gpu_retry_after = time.monotonic() + _RETRY_COOLDOWN_SECONDS
        return None


def _ray_shader():
    import gpu

    shader = _shader_cache.get("ray_cast")
    if shader is not None:
        return shader
    info = gpu.types.GPUShaderCreateInfo()
    info.local_group_size(64)
    info.storage_buf(0, "float[]", "rays", qualifiers={"READ"})
    info.storage_buf(1, "float[]", "triangles", qualifiers={"READ"})
    info.storage_buf(2, "float[]", "results", qualifiers={"READ", "WRITE"})
    info.push_constant("INT", "RAY_COUNT")
    info.push_constant("INT", "TRIANGLE_COUNT")
    info.compute_source(
        """
        void main() {
          uint index = gl_GlobalInvocationID.x;
          if (index >= uint(RAY_COUNT)) {
            return;
          }
          uint ray_base = index * 8u;
          vec3 origin = vec3(rays[ray_base], rays[ray_base + 1u], rays[ray_base + 2u]);
          vec3 direction = vec3(rays[ray_base + 3u], rays[ray_base + 4u], rays[ray_base + 5u]);
          float maximum = rays[ray_base + 6u];
          float ignored_value = rays[ray_base + 7u];
          int ignored = ignored_value < 0.0 ? -1 : int(ignored_value + 0.5);
          float best = maximum;
          int best_index = -1;
          for (int surface = 0; surface < TRIANGLE_COUNT; ++surface) {
            if (surface == ignored) {
              continue;
            }
            uint base = uint(surface) * 9u;
            vec3 a = vec3(triangles[base], triangles[base + 1u], triangles[base + 2u]);
            vec3 b = vec3(triangles[base + 3u], triangles[base + 4u], triangles[base + 5u]);
            vec3 c = vec3(triangles[base + 6u], triangles[base + 7u], triangles[base + 8u]);
            vec3 edge1 = b - a;
            vec3 edge2 = c - a;
            vec3 h = cross(direction, edge2);
            float determinant = dot(edge1, h);
            if (abs(determinant) <= 1e-12) {
              continue;
            }
            float inverse = 1.0 / determinant;
            vec3 s = origin - a;
            float u = inverse * dot(s, h);
            if (u < -1e-6 || u > 1.0 + 1e-6) {
              continue;
            }
            vec3 q = cross(s, edge1);
            float v = inverse * dot(direction, q);
            if (v < -1e-6 || u + v > 1.0 + 1e-6) {
              continue;
            }
            float distance = inverse * dot(edge2, q);
            if (distance <= 1e-9 || distance >= best - 1e-10) {
              continue;
            }
            best = distance;
            best_index = surface;
          }
          uint result_base = index * 4u;
          results[result_base] = best;
          results[result_base + 1u] = float(best_index);
          results[result_base + 2u] = 0.0;
          results[result_base + 3u] = 0.0;
        }
        """
    )
    shader = gpu.shader.create_from_info(info)
    _shader_cache["ray_cast"] = shader
    return shader


def ray_cast_batch(origins, directions, max_distances, ignored, triangles):
    """Intersect a batch of rays against triangles using GPU compute.

    ``origins``, ``directions`` and ``triangles`` have shapes ``(N, 3)``,
    ``(N, 3)`` and ``(S, 3, 3)``.  ``max_distances`` and ``ignored`` have
    shape ``(N,)``; ``ignored`` contains one surface index per ray or ``-1``.
    Returns ``(distances, indices)`` as float64/int64 arrays, or ``None`` when
    the GPU path is unavailable.  A miss is reported as ``index == -1``.
    """
    global _gpu_retry_after
    if not _gpu_ready():
        return None
    origins = np.asarray(origins, dtype=np.float64)
    directions = np.asarray(directions, dtype=np.float64)
    max_distances = np.asarray(max_distances, dtype=np.float64).reshape(-1)
    ignored = np.asarray(ignored, dtype=np.int64).reshape(-1)
    triangles = np.asarray(triangles, dtype=np.float64)
    if origins.ndim != 2 or origins.shape[1] != 3:
        return None
    count = int(origins.shape[0])
    if count == 0 or directions.shape != origins.shape:
        return None
    if max_distances.shape != (count,) or ignored.shape != (count,):
        return None
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3):
        return None
    triangle_count = int(triangles.shape[0])
    if triangle_count <= 0 or triangle_count > _MAX_BATCH_TRIANGLES:
        return None
    if count > _MAX_BATCH_RAYS:
        return None
    if not (
        np.all(np.isfinite(origins))
        and np.all(np.isfinite(directions))
        and np.all(np.isfinite(triangles))
    ):
        return None
    maximum = np.where(
        np.isfinite(max_distances),
        np.clip(max_distances, 0.0, 1.0e20),
        1.0e20,
    )
    try:
        import gpu

        gpu.init()
        shader = _ray_shader()
        packed_rays = np.empty((count, 8), dtype=np.float32)
        packed_rays[:, 0:3] = origins
        packed_rays[:, 3:6] = directions
        packed_rays[:, 6] = maximum
        packed_rays[:, 7] = ignored.astype(np.float32)
        packed_triangles = np.ascontiguousarray(triangles, dtype=np.float32)

        ray_buffer = gpu.types.Buffer(
            "FLOAT", [packed_rays.size], packed_rays.reshape(-1)
        )
        triangle_buffer = gpu.types.Buffer(
            "FLOAT", [packed_triangles.size], packed_triangles.reshape(-1)
        )
        result_size = count * 4
        result_buffer = gpu.types.Buffer(
            "FLOAT", [result_size], np.zeros(result_size, dtype=np.float32)
        )
        ray_storage = gpu.types.GPUStorageBuf(ray_buffer)
        triangle_storage = gpu.types.GPUStorageBuf(triangle_buffer)
        result_storage = gpu.types.GPUStorageBuf(result_buffer)
        shader.storage_block("rays", ray_storage)
        shader.storage_block("triangles", triangle_storage)
        shader.storage_block("results", result_storage)
        shader.uniform_int("RAY_COUNT", count)
        shader.uniform_int("TRIANGLE_COUNT", triangle_count)
        groups = (count + 63) // 64
        gpu.compute.dispatch(shader, groups, 1, 1)
        values = _read_storage_float(result_storage, result_size).reshape(
            count, 4
        )
        distances = values[:, 0]
        indices = np.rint(values[:, 1]).astype(np.int64)
        _gpu_retry_after = 0.0
        return distances, indices
    except Exception:
        _clear_shader_cache()
        _gpu_retry_after = time.monotonic() + _RETRY_COOLDOWN_SECONDS
        return None


def status():
    """Return a small diagnostic dictionary for tests and UI status text."""
    return {
        "main_thread": threading.current_thread() is threading.main_thread(),
        "retry_after": _gpu_retry_after,
        "shaders": tuple(sorted(_shader_cache)),
    }

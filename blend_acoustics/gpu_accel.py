"""Optional GPU compute helpers for real-time acoustic rendering.

Blender exposes compute shaders through :mod:`gpu`.  The helpers in this module
are deliberately small: a failure to initialize a GPU or compile a shader just
returns ``None`` and the caller uses its NumPy implementation.  Failures are
retried after a short cooldown instead of permanently disabling the GPU path.

The shader uses the same uniform white-noise distribution as the NumPy tail
fallback.  The renderer applies the diffuse envelope and frequency-band
filtering afterwards, so CPU and GPU backends share identical tail physics.
"""

import threading
import time

import numpy as np


_shader_cache = {}
_gpu_retry_after = 0.0
_RETRY_COOLDOWN_SECONDS = 2.0


def _numpy_tail_noise(length, seed):
    """Portable fallback for callers that explicitly request tail noise."""
    rng = np.random.default_rng(int(seed))
    return rng.uniform(-1.0, 1.0, int(length)).astype(np.float64)


def tail_noise(length, sample_rate, decay, seed):
    """Return GPU-generated white noise for the shared acoustic tail.

    Returns ``None`` when no GPU compute context is available in the current
    thread/backend.  Callers then generate the identical distribution in
    NumPy.  Blender's :mod:`gpu` module owns its context on the main thread, so
    background audio workers never attempt to create one.
    """
    global _gpu_retry_after
    length = int(length)
    if length < 64:
        return None
    if threading.current_thread() is not threading.main_thread():
        return None
    now = time.monotonic()
    if now < _gpu_retry_after:
        return None
    try:
        import gpu

        gpu.init()
        local_size = 64
        key = (length, local_size)
        shader = _shader_cache.get(key)
        if shader is None:
            info = gpu.types.GPUShaderCreateInfo()
            info.local_group_size(local_size)
            info.storage_buf(0, "float[]", "items", qualifiers={"READ", "WRITE"})
            info.push_constant("INT", "SEED")
            info.define("LENGTH", str(length))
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
                  if (index >= LENGTH) {
                    return;
                  }
                  uint random_bits = hash_value(index + uint(SEED));
                  float random_value = float(random_bits) / 4294967295.0 * 2.0 - 1.0;
                  items[index] = random_value;
                }
                """
            )
            shader = gpu.shader.create_from_info(info)
            _shader_cache[key] = shader

        buffer = gpu.types.Buffer("FLOAT", [length], np.zeros(length, dtype=np.float32))
        storage = gpu.types.GPUStorageBuf(buffer)
        shader.storage_block("items", storage)
        # Avoid recompiling a shader for every seed; update the push constant.
        shader.uniform_int("SEED", int(seed) & 0x7FFFFFFF)
        groups = (length + local_size - 1) // local_size
        gpu.compute.dispatch(shader, groups, 1, 1)
        readback = storage.read()
        values = None
        # Vulkan readback is raw bytes; bytes() avoids the slow per-element
        # Python list conversion in Buffer.to_list().
        try:
            raw = bytes(readback)
        except Exception:
            raw = None
        if raw is not None and len(raw) == length * 4:
            values = np.frombuffer(raw, dtype="<f4").astype(np.float64)
        elif hasattr(readback, "to_list"):
            listed = np.asarray(readback.to_list(), dtype=np.float64)
            if listed.shape == (length,):
                values = listed
            elif listed.size >= length * 4:
                # Some backends expose raw byte values as a float list.
                raw = listed.astype(np.uint8).tobytes()
                values = np.frombuffer(raw, dtype="<f4", count=length).astype(
                    np.float64
                )
        if values is None or values.shape != (length,):
            raise RuntimeError("unexpected GPU readback layout")
        if not np.all(np.isfinite(values)):
            raise RuntimeError("GPU tail noise was not finite")
        _gpu_retry_after = 0.0
        return values
    except Exception:
        _gpu_retry_after = time.monotonic() + _RETRY_COOLDOWN_SECONDS
        return None

"""3D finite-difference time-domain (FDTD) acoustic wave-field solver.

Unlike the geometric backends (image-source and Cycles path tracing), this
solver integrates the first-order acoustic wave equations on a three-dimensional
staggered grid:

    dv/dt = -(1 / rho) grad(p) - sigma * v
    dp/dt = -K div(v) - sigma * p + source

where ``p`` is acoustic pressure, ``v`` is particle velocity, ``rho`` is the
medium density, and ``K = rho c^2`` is the bulk modulus.  Sound-hard room
boundaries are represented by impedance walls that reduce the local face
coupling (which gives a stable, bounded reflection coefficient) and by
absorption damping in the adjacent air cells.  Transmissive materials retain a
fraction of the face coupling so energy crosses the wall, attenuated by the
wall material.  Attenuating sponge layers absorb outgoing waves at the domain
boundary, so open scenes do not create artificial room tails.

Because the wave equation is solved directly in the time domain, propagation
around corners, edge diffraction, room modes, interference, and multiple
reflections emerge from the field update rather than from ray visibility.  The
grid resolution bounds the accurately resolved bandwidth; callers can raise the
cell budget to resolve higher frequencies at additional cost.  This backend is
experimental: a coarse grid is not a full-bandwidth audio solver, and its
smooth source pulse and peak arrival have grid-dependent dispersion.  The
renderer uses a causal pulse, a free-space reference calibration, removal of
its known centre delay, and a physical-arrival gate rather than treating
numerical leading edges as sound.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .properties import effective_beam_angle, effective_blend

_AIR_DENSITY = 1.2
_CFL = 0.5
_DEFAULT_CELL_BUDGET = 65536
_DEFAULT_MAX_SECONDS = 12.0
_MIN_WALL_COUPLING = 1.0e-5
# A compact, smooth pulse is a better discrete source than a single-sample
# impulse.  Its width is expressed in time steps so every grid has the same
# numerical bandwidth; the physical bandwidth therefore decreases as dx grows.
# This is an explicit resolution limit, not a claim of full audio-bandwidth FDTD.
_PULSE_SIGMA_STEPS = 4.0
_PULSE_SUPPORT = 4.0
_PULSE_DELAY_STEPS = int(round(_PULSE_SUPPORT * _PULSE_SIGMA_STEPS))


def _causal_source_pulse(steps):
    """Return a zero-onset, compact smooth pulse sampled at FDTD steps.

    The pulse starts at zero at step zero and ends at zero.  In particular, no
    FFT mask or zero-phase filtering is needed to remove pre-arrival energy.
    """
    pulse = np.zeros(max(0, int(steps)), dtype=np.float64)
    center = _PULSE_SUPPORT * _PULSE_SIGMA_STEPS
    for step in range(len(pulse)):
        u = (step - center) / _PULSE_SIGMA_STEPS
        if abs(u) >= _PULSE_SUPPORT:
            continue
        envelope = 1.0 - (u / _PULSE_SUPPORT) ** 2
        pulse[step] = math.exp(-0.5 * u * u) * envelope * envelope
    return pulse


def _compensate_source_pulse_delay(trace):
    """Remove the known centre delay of the numerical probe pulse.

    The pulse is a smooth numerical excitation, not the source audio itself.
    Convolving the original audio with an unshifted trace would therefore add
    an extra 16 FDTD steps and make the direct arrival late.  Shift the trace
    left by that known amount and pad the end; the caller subsequently applies
    the causal direct-arrival gate.  This is a delay compensation, not a claim
    that a coarse-grid pulse has become an ideal delta function.
    """
    trace = np.asarray(trace, dtype=np.float64)
    delay = min(_PULSE_DELAY_STEPS, len(trace))
    if delay <= 0:
        return trace.copy()
    compensated = np.zeros_like(trace)
    compensated[:-delay] = trace[delay:]
    return compensated


def _air_damping_rate(settings, speed_of_sound, band):
    """Return the pressure damping rate matching band air attenuation."""
    if not getattr(settings, "air_absorption", True):
        return 0.0
    strength = float(getattr(settings, "air_absorption_strength", 1.0))
    if strength <= 0.0:
        return 0.0
    # ``_AIR_ABSORPTION_DB_PER_M`` is a sound-pressure-level slope: amplitude
    # decays as 10^(-dB * x / 20) = exp(-ln(10) * dB * c * t / 20).
    decibels_per_metre = (0.001, 0.003, 0.010)[band] * strength
    return math.log(10.0) * 0.05 * decibels_per_metre * max(speed_of_sound, 1.0e-6)


def _open_domain_bounds(source_position, listener_position, surfaces, bounds):
    """Return physical world bounds that contain geometry and both endpoints."""
    source = np.asarray(source_position, dtype=np.float64)
    listener = np.asarray(listener_position, dtype=np.float64)
    if bounds is not None:
        return (
            np.minimum(bounds[0], np.minimum(source, listener)),
            np.maximum(bounds[1], np.maximum(source, listener)),
        )
    centre = 0.5 * (source + listener)
    distance = float(np.linalg.norm(listener - source))
    radius = max(8.0, 2.5 * distance + 4.0)
    return centre - radius, centre + radius


def _fit_grid(base_min, base_max, cell_budget):
    """Choose a cubic cell size and grid dimensions within *cell_budget*."""
    base_min = np.asarray(base_min, dtype=np.float64)
    base_max = np.asarray(base_max, dtype=np.float64)
    lengths = np.maximum(base_max - base_min, 1.0e-3)
    maximum_extent = float(np.max(lengths))
    margin = max(1.5, 0.04 * maximum_extent)
    low = base_min - margin
    high = base_max + margin
    lengths = high - low
    budget = max(512, int(cell_budget))
    dx = (float(np.prod(lengths)) / float(budget)) ** (1.0 / 3.0)
    for _ in range(240):
        dimensions = np.maximum(8, np.ceil(lengths / dx).astype(np.int64))
        if int(np.prod(dimensions)) <= budget:
            break
        dx *= 1.03
    dimensions = np.maximum(8, np.ceil(lengths / dx).astype(np.int64))
    while int(np.prod(dimensions)) > budget:
        dx *= 1.015
        dimensions = np.maximum(8, np.ceil(lengths / dx).astype(np.int64))
    # Centre the discrete grid over the desired bounds so padding is even.
    slack = dimensions * dx - lengths
    origin = low - 0.5 * slack
    return origin, float(dx), tuple(int(value) for value in dimensions)


def _sponge_rates(origin, dx, dimensions, base_min, base_max, c):
    """Return per-cell damping rates for absorbing outer sponge layers."""
    nx, ny, nz = dimensions
    rates = np.zeros((nx, ny, nz), dtype=np.float64)
    base_min = np.asarray(base_min, dtype=np.float64)
    base_max = np.asarray(base_max, dtype=np.float64)
    for axis, size in enumerate(dimensions):
        low_padding = max(
            0, int(math.floor((base_min[axis] - origin[axis]) / dx))
        )
        high_padding = max(
            0,
            int(
                math.floor(
                    (origin[axis] + size * dx - base_max[axis]) / dx
                )
            ),
        )
        left = max(1, min(8, low_padding))
        right = max(1, min(8, high_padding))
        index = np.arange(size, dtype=np.float64)
        distance_left = index + 0.5
        distance_right = size - 0.5 - index
        fraction_left = np.clip((left - distance_left) / left, 0.0, 1.0)
        fraction_right = np.clip((right - distance_right) / right, 0.0, 1.0)
        rate_left = (
            18.0 * c / max(left * dx, 1.0e-9)
        ) * fraction_left * fraction_left
        rate_right = (
            18.0 * c / max(right * dx, 1.0e-9)
        ) * fraction_right * fraction_right
        edge = rate_left + rate_right
        shape = [1, 1, 1]
        shape[axis] = size
        rates += edge.reshape(shape)
    return rates


def _voxelize_surfaces(surfaces, origin, dx, dimensions):
    """Rasterize triangle surfaces into wall cells and material averages."""
    nx, ny, nz = dimensions
    wall = np.zeros((nx, ny, nz), dtype=bool)
    absorption_sum = np.zeros((3, nx, ny, nz), dtype=np.float64)
    transmission_sum = np.zeros((nx, ny, nz), dtype=np.float64)
    count = np.zeros((nx, ny, nz), dtype=np.float64)

    for surface in surfaces:
        a, b, c = (np.asarray(vertex, dtype=np.float64) for vertex in surface.vertices)
        maximum_edge = max(
            float(np.linalg.norm(b - a)),
            float(np.linalg.norm(c - b)),
            float(np.linalg.norm(a - c)),
        )
        steps = max(1, int(math.ceil(1.5 * maximum_edge / max(dx, 1.0e-9))))
        steps = min(steps, 384)
        indices = np.arange(steps + 1, dtype=np.float64) / steps
        u, v = np.meshgrid(indices, indices, indexing="ij")
        valid = u + v <= 1.0 + 1.0e-12
        u = u[valid]
        v = v[valid]
        points = a + u[:, None] * (b - a) + v[:, None] * (c - a)
        cells = np.floor((points - origin) / dx).astype(np.int64)
        inside = (
            (cells[:, 0] >= 0)
            & (cells[:, 0] < nx)
            & (cells[:, 1] >= 0)
            & (cells[:, 1] < ny)
            & (cells[:, 2] >= 0)
            & (cells[:, 2] < nz)
        )
        if not np.any(inside):
            continue
        cells = cells[inside]
        flat = np.unique((cells[:, 0] * ny + cells[:, 1]) * nz + cells[:, 2])
        ix = flat // (ny * nz)
        remainder = flat % (ny * nz)
        iy = remainder // nz
        iz = remainder % nz
        wall[ix, iy, iz] = True
        count[ix, iy, iz] += 1.0
        for band in range(3):
            absorption_sum[band, ix, iy, iz] += float(surface.absorption[band])
        transmission_sum[ix, iy, iz] += float(surface.transmission)

    covered = count > 0.0
    absorption = np.zeros((3, nx, ny, nz), dtype=np.float64)
    transmission = np.zeros((nx, ny, nz), dtype=np.float64)
    for band in range(3):
        absorption[band][covered] = absorption_sum[band][covered] / count[covered]
    transmission[covered] = transmission_sum[covered] / count[covered]
    return wall, absorption, transmission, count


def _trilinear_stencil(position, origin, dx, dimensions):
    """Return eight cell indices and interpolation weights for *position*."""
    nx, ny, nz = dimensions
    continuous = (np.asarray(position, dtype=np.float64) - origin) / dx - 0.5
    base = np.floor(continuous).astype(np.int64)
    fraction = continuous - base
    indices = []
    weights = []
    for ox in (0, 1):
        tx = fraction[0] if ox else 1.0 - fraction[0]
        ix = int(np.clip(base[0] + ox, 0, nx - 1))
        for oy in (0, 1):
            ty = fraction[1] if oy else 1.0 - fraction[1]
            iy = int(np.clip(base[1] + oy, 0, ny - 1))
            for oz in (0, 1):
                tz = fraction[2] if oz else 1.0 - fraction[2]
                iz = int(np.clip(base[2] + oz, 0, nz - 1))
                indices.append((ix, iy, iz))
                weights.append(float(tx * ty * tz))
    # Combine duplicate indices created by clipping outside the grid.
    combined = {}
    for index, weight in zip(indices, weights):
        combined[index] = combined.get(index, 0.0) + weight
    indices = np.array(list(combined.keys()), dtype=np.int64)
    weights = np.array(list(combined.values()), dtype=np.float64)
    return indices, weights


def _move_to_air(position, wall, origin, dx, dimensions):
    """Move a point trapped in a wall cell to the nearest air cell centre."""
    nx, ny, nz = dimensions
    cell = np.floor((np.asarray(position, dtype=np.float64) - origin) / dx).astype(int)
    cell = np.clip(cell, 0, np.array(dimensions) - 1)
    if not wall[cell[0], cell[1], cell[2]]:
        return np.asarray(position, dtype=np.float64)
    best = None
    for radius in range(1, 6):
        for ix in range(max(0, cell[0] - radius), min(nx, cell[0] + radius + 1)):
            for iy in range(max(0, cell[1] - radius), min(ny, cell[1] + radius + 1)):
                for iz in range(max(0, cell[2] - radius), min(nz, cell[2] + radius + 1)):
                    if wall[ix, iy, iz]:
                        continue
                    centre = origin + (np.array([ix, iy, iz]) + 0.5) * dx
                    distance = float(np.linalg.norm(centre - position))
                    if best is None or distance < best[0]:
                        best = (distance, centre)
        if best is not None:
            return best[1]
    return np.asarray(position, dtype=np.float64)


def _sample_field(field, stencil):
    indices, weights = stencil
    ix, iy, iz = indices[:, 0], indices[:, 1], indices[:, 2]
    return float(np.dot(weights, field[ix, iy, iz]))


def _transmission_coupling(transmission):
    """Map energy transmission to a stable wall face coupling in [0, 1].

    A wall cell with reduced inverse density acts as a thin impedance layer:
    coupling 0 is a sound-hard wall, coupling 1 is transparent air.  The
    coupling is deliberately a smooth monotonic function of the material's
    energy transmission so raising transmission always raises through-wall
    energy without destabilizing the explicit FDTD update.
    """
    transmission = np.clip(transmission, 0.0, 1.0)
    coupling = np.power(transmission, 2.0)
    coupling = np.where(transmission <= _MIN_WALL_COUPLING, 0.0, coupling)
    return np.clip(coupling, 0.0, 1.0)


def _neighbour_wall_absorption(wall, absorption_band, shape):
    """Maximum absorption among wall cells touching each cell."""
    nx, ny, nz = shape
    values = np.where(wall, absorption_band, 0.0)
    maximum = np.zeros(shape, dtype=np.float64)
    for axis in range(3):
        for shift in (-1, 1):
            moved = np.zeros(shape, dtype=np.float64)
            if shift < 0:
                source = [slice(None)] * 3
                target = [slice(None)] * 3
                source[axis] = slice(0, -1)
                target[axis] = slice(1, None)
            else:
                source = [slice(None)] * 3
                target = [slice(None)] * 3
                source[axis] = slice(1, None)
                target[axis] = slice(0, -1)
            moved[tuple(target)] = values[tuple(source)]
            np.maximum(maximum, moved, out=maximum)
    return maximum


def _simulate_band(
    origin,
    dx,
    dimensions,
    dt,
    steps,
    wall,
    absorption,
    transmission,
    band,
    c,
    settings,
    source_position,
    listener_position,
    sponge,
):
    """Run one band's FDTD update and return the listener pressure trace.

    The source is a causal smooth pulse rather than a raw numerical impulse.
    This keeps the excited spectrum bounded by the grid resolution and avoids
    interpreting grid-speed leading edges as physical acoustic arrivals.
    """
    nx, ny, nz = dimensions
    rho_air = _AIR_DENSITY
    bulk = rho_air * c * c
    source_pulse = _causal_source_pulse(steps)

    # Material coupling: air is 1, sound-hard wall is 0, transmissive walls
    # interpolate monotonically with the material transmission coefficient.
    coupling_cell = np.ones((nx, ny, nz), dtype=np.float64)
    if np.any(wall):
        coupling_cell[wall] = _transmission_coupling(transmission[wall])

    # All damping is positive (dissipative) and therefore unconditionally
    # stable: air absorption, sponge layers, and wall absorption in the air
    # cells adjacent to reflecting surfaces.
    damping = np.full((nx, ny, nz), _air_damping_rate(settings, c, band), dtype=np.float64)
    damping += sponge
    if np.any(wall):
        alpha_adjacent = _neighbour_wall_absorption(wall, absorption[band], (nx, ny, nz))
        alpha_adjacent = np.where(wall, 0.0, alpha_adjacent)
        loss = np.clip(alpha_adjacent, 0.0, 1.0 - 1.0e-6)
        boundary_rate = (
            -0.5 * np.log1p(-loss) * c / max(dx, 1.0e-9)
        )
        boundary_rate[alpha_adjacent <= 1.0e-6] = 0.0
        damping += boundary_rate

    decay_pressure = np.exp(-damping * dt)

    # Harmonic face coupling gives a bounded inverse density between 0 and
    # 1 / rho_air; wall interfaces therefore never exceed the air CFL limit.
    coupling_x = np.zeros((nx + 1, ny, nz), dtype=np.float64)
    coupling_y = np.zeros((nx, ny + 1, nz), dtype=np.float64)
    coupling_z = np.zeros((nx, ny, nz + 1), dtype=np.float64)

    a = coupling_cell[:-1, :, :]
    b = coupling_cell[1:, :, :]
    total = a + b
    coupling_x[1:nx] = np.divide(
        2.0 * a * b, total, out=np.zeros_like(total), where=total > 0.0
    )
    a = coupling_cell[:, :-1, :]
    b = coupling_cell[:, 1:, :]
    total = a + b
    coupling_y[:, 1:ny] = np.divide(
        2.0 * a * b, total, out=np.zeros_like(total), where=total > 0.0
    )
    a = coupling_cell[:, :, :-1]
    b = coupling_cell[:, :, 1:]
    total = a + b
    coupling_z[:, :, 1:nz] = np.divide(
        2.0 * a * b, total, out=np.zeros_like(total), where=total > 0.0
    )

    coefficient = dt / (rho_air * dx)
    coefficient_x = coefficient * coupling_x
    coefficient_y = coefficient * coupling_y
    coefficient_z = coefficient * coupling_z
    # The divergence above already contains the 1 / dx finite-difference
    # denominator.  Dividing by dx a second time would make the explicit
    # update unstable for grid spacings below one metre.
    pressure_coefficient = dt * bulk

    decay_x = np.ones((nx + 1, ny, nz), dtype=np.float64)
    decay_y = np.ones((nx, ny + 1, nz), dtype=np.float64)
    decay_z = np.ones((nx, ny, nz + 1), dtype=np.float64)
    decay_x[1:nx] = np.exp(-0.5 * (damping[:-1] + damping[1:]) * dt)
    decay_y[:, 1:ny] = np.exp(-0.5 * (damping[:, :-1] + damping[:, 1:]) * dt)
    decay_z[:, :, 1:nz] = np.exp(-0.5 * (damping[:, :, :-1] + damping[:, :, 1:]) * dt)

    source_position = _move_to_air(
        source_position, wall, origin, dx, dimensions
    )
    listener_position = _move_to_air(
        listener_position, wall, origin, dx, dimensions
    )
    source_stencil = _trilinear_stencil(source_position, origin, dx, dimensions)
    listener_stencil = _trilinear_stencil(listener_position, origin, dx, dimensions)
    source_indices = (
        source_stencil[0][:, 0],
        source_stencil[0][:, 1],
        source_stencil[0][:, 2],
    )
    source_weights = source_stencil[1]

    pressure = np.zeros((nx, ny, nz), dtype=np.float64)
    velocity_x = np.zeros((nx + 1, ny, nz), dtype=np.float64)
    velocity_y = np.zeros((nx, ny + 1, nz), dtype=np.float64)
    velocity_z = np.zeros((nx, ny, nz + 1), dtype=np.float64)
    recording = np.zeros(steps, dtype=np.float64)
    peak_energy = 0.0
    quiet_checks = 0

    for step in range(steps):
        velocity_x[1:nx] = (
            velocity_x[1:nx]
            - coefficient_x[1:nx] * (pressure[1:nx] - pressure[:-1])
        ) * decay_x[1:nx]
        velocity_y[:, 1:ny] = (
            velocity_y[:, 1:ny]
            - coefficient_y[:, 1:ny] * (pressure[:, 1:ny] - pressure[:, :-1])
        ) * decay_y[:, 1:ny]
        velocity_z[:, :, 1:nz] = (
            velocity_z[:, :, 1:nz]
            - coefficient_z[:, :, 1:nz]
            * (pressure[:, :, 1:nz] - pressure[:, :, :-1])
        ) * decay_z[:, :, 1:nz]

        divergence = (
            velocity_x[1 : nx + 1] - velocity_x[0:nx]
            + velocity_y[:, 1 : ny + 1] - velocity_y[:, 0:ny]
            + velocity_z[:, :, 1 : nz + 1] - velocity_z[:, :, 0:nz]
        ) / dx
        pressure = (pressure - pressure_coefficient * divergence) * decay_pressure

        if source_pulse[step] != 0.0:
            # Trilinear injection positions the source between cells while the
            # smooth pulse limits the spectrum to what this grid can resolve.
            # A point source has a fixed time integral when the pressure-rate
            # injection is scaled by dt and the cell volume.  Calibration below
            # removes the remaining discrete Green-function scale.
            pressure[source_indices] += (
                source_weights * source_pulse[step] * dt / max(dx ** 3, 1.0e-18)
            )

        recording[step] = _sample_field(pressure, listener_stencil)

        if step > 64 and step % 32 == 0:
            energy = float(np.sum(pressure * pressure))
            if energy > peak_energy:
                peak_energy = energy
            if peak_energy > 0.0 and energy < peak_energy * 1.0e-12:
                quiet_checks += 1
                if quiet_checks >= 3:
                    break
            else:
                quiet_checks = 0

    return recording


@lru_cache(maxsize=32)
def _free_space_calibration(dx, c, speed_of_sound):
    """Measure the discrete Green-function peak at a physical reference.

    The reference is one metre when the grid can represent it, and otherwise
    four cells.  Calibration is deliberately grid-specific: it removes the
    discrete source/grid scale, not the physical distance dependence.  The
    smooth causal pulse used here is the same one used for scene rendering.
    """
    del speed_of_sound  # retained in the signature for caller compatibility
    dx = max(float(dx), 1.0e-6)
    c = max(float(c), 1.0e-6)
    reference_cells = max(2, int(round(max(1.0, 4.0 * dx) / dx)))
    reference_distance = reference_cells * dx
    padding = max(12, reference_cells + 8)
    side = 2 * padding + 1
    dimensions = (side, side, side)
    center = side // 2
    origin = -np.array([center + 0.5] * 3, dtype=np.float64) * dx
    source = np.zeros(3, dtype=np.float64)
    listener = source + np.array([reference_distance, 0.0, 0.0])
    dt = _CFL * dx / c
    pulse_center = _PULSE_SUPPORT * _PULSE_SIGMA_STEPS * dt
    steps = max(
        33,
        int(math.ceil(reference_cells / _CFL + 8.0 * _PULSE_SIGMA_STEPS + 12.0)) + 1,
    )
    wall = np.zeros(dimensions, dtype=bool)
    empty_abs = np.zeros((3,) + dimensions, dtype=np.float64)
    empty_trans = np.zeros(dimensions, dtype=np.float64)
    sponge = np.zeros(dimensions, dtype=np.float64)
    dummy_settings = type("Calibration", (), {"air_absorption": False})()
    trace = _simulate_band(
        origin,
        dx,
        dimensions,
        dt,
        steps,
        wall,
        empty_abs,
        empty_trans,
        1,
        c,
        dummy_settings,
        source,
        listener,
        sponge,
    )
    # Locate the smooth direct pulse around arrival + pulse centre.  A raw
    # first-nonzero sample is a numerical leading edge, not a physical peak.
    arrival = reference_distance / c + pulse_center
    time = np.arange(steps) * dt
    tolerance = (4.0 * _PULSE_SIGMA_STEPS + 4.0) * dt
    window = (time >= arrival - tolerance) & (time <= arrival + tolerance)
    segment = trace[window] if np.any(window) else trace
    raw_peak = float(np.max(np.abs(segment))) if len(segment) else 0.0
    if raw_peak <= 1.0e-12:
        return 1.0
    return (1.0 / reference_distance) / raw_peak


def _directivity_gain(props, forward, direction):
    """Speaker directivity toward the listening direction for wave injection."""
    if props.mode == "POINT":
        return 1.0
    direction = np.asarray(direction, dtype=np.float64)
    length = float(np.linalg.norm(direction))
    if length <= 1.0e-12:
        return 0.0
    unit = direction / length
    cosine = float(np.clip(np.dot(forward, unit), -1.0, 1.0))
    angle = math.acos(cosine)
    full_angle = effective_beam_angle(props)
    if full_angle >= 2.0 * math.pi - 1.0e-6:
        return 1.0
    outer = max(full_angle * 0.5, 1.0e-5)
    blend = max(0.0, min(1.0, effective_blend(props)))
    inner = outer * (1.0 - blend)
    if angle >= outer:
        return 0.0
    if angle <= inner or outer - inner <= 1.0e-8:
        return 1.0
    value = (outer - angle) / (outer - inner)
    return value * value * (3.0 - 2.0 * value)


def _channel_basis(
    direction,
    listener_forward,
    listener_right,
    listener_up,
    channels,
    band,
    speed_of_sound=343.0,
):
    from .renderer import _spatial_channel_response

    return _spatial_channel_response(
        direction,
        listener_forward,
        listener_right,
        listener_up,
        channels,
        band,
        speed_of_sound=speed_of_sound,
    )


def render_wave_speaker(
    obj,
    listener_position,
    listener_forward,
    listener_right,
    listener_up,
    surfaces,
    bounds,
    settings,
    source_bands,
    sample_rate,
    output_length,
    speed_of_sound,
    seed,
    convolve_source=True,
    channels=None,
    max_cells=None,
    max_seconds=None,
    **_ignored,
):
    """Render a speaker impulse response with the 3D wave-field solver.

    The return shape matches the shared renderer contract: a list of three
    ``(output_length, channels)`` band impulse responses when
    ``convolve_source`` is false, otherwise one convolved stereo/surround
    buffer.  Both offline WAV rendering and real-time preview call this
    function, so their wave physics are identical for the same grid budget.
    This is an experimental, resolution-limited solver.  ``max_seconds`` lets
    offline callers retain the full requested duration while preview callers
    apply their bounded 12-second impulse-response limit.
    """
    from .properties import audio_channel_count
    from .renderer import (
        _fft_convolve,
        _speaker_forward,
        _speaker_gain_and_distance_floor,
    )

    listener_position = np.asarray(listener_position, dtype=np.float64)
    listener_forward = np.asarray(listener_forward, dtype=np.float64)
    listener_right = np.asarray(listener_right, dtype=np.float64)
    listener_up = np.asarray(listener_up, dtype=np.float64)
    source_position = np.array(tuple(obj.matrix_world.translation), dtype=np.float64)
    props = obj.blend_acoustics_emitter
    forward = _speaker_forward(obj)
    if channels is None:
        channels = audio_channel_count(settings)
    channels = max(1, int(channels))
    rate = max(1, int(sample_rate))
    length = max(1, int(output_length))
    c = max(float(speed_of_sound), 1.0e-6)

    budget = max_cells
    if budget is None:
        budget = getattr(settings, "wave_max_cells", _DEFAULT_CELL_BUDGET)
    budget = max(1024, int(budget))
    base_min, base_max = _open_domain_bounds(
        source_position, listener_position, surfaces, bounds
    )
    origin, dx, dimensions = _fit_grid(base_min, base_max, budget)
    dt = _CFL * dx / c
    requested_duration = length / float(rate)
    if max_seconds is None:
        max_seconds = float(
            getattr(settings, "wave_max_seconds", _DEFAULT_MAX_SECONDS)
        )
    simulation_duration = min(requested_duration, max(0.01, float(max_seconds)))
    # Keep enough steps for the compact source pulse and for the subsequent
    # centre-delay compensation even for very short requested outputs.
    steps = max(
        33,
        int(math.ceil((simulation_duration + _PULSE_DELAY_STEPS * dt) / dt)) + 1,
    )

    wall, absorption, transmission, _ = _voxelize_surfaces(
        surfaces, origin, dx, dimensions
    )
    sponge = _sponge_rates(origin, dx, dimensions, base_min, base_max, c)

    gain, distance_floor = _speaker_gain_and_distance_floor(props)
    directivity = _directivity_gain(
        props, forward, listener_position - source_position
    )
    calibration = _free_space_calibration(dx, c, c)

    time = np.arange(length, dtype=np.float64) / rate
    impulses = [
        np.zeros((length, channels), dtype=np.float64) for _ in range(3)
    ]
    presence = listener_position - source_position
    # No acoustic sample can arrive before the direct propagation time.  Apply
    # this gate after interpolation as well, since interpolation between a
    # numerical precursor and the pulse could otherwise leak energy backwards.
    physical_arrival = float(np.linalg.norm(presence)) / c
    pan_direction = source_position - listener_position

    for band in range(3):
        trace = _simulate_band(
            origin,
            dx,
            dimensions,
            dt,
            steps,
            wall,
            absorption,
            transmission,
            band,
            c,
            settings,
            source_position,
            listener_position,
            sponge,
        )
        if len(trace) == 0:
            continue
        trace = _compensate_source_pulse_delay(trace)
        trace_time = np.arange(len(trace), dtype=np.float64) * dt
        # The FDTD time step is usually larger than one audio sample.  Interpolate
        # over the complete requested audio timeline rather than truncating the
        # trace to ``len(trace)`` samples, which would discard most of the render.
        audio_trace = np.interp(
            time, trace_time, trace, left=0.0, right=0.0
        )
        audio_trace[time < physical_arrival] = 0.0
        # The source is already split into low/mid/high bands by the shared
        # renderer.  Do not FFT-filter the impulse again: a zero-phase FFT mask
        # would introduce non-causal pre-ringing before the physical arrival.
        band_trace = audio_trace
        band_trace *= gain * directivity * calibration
        if distance_floor > 1.0e-9:
            source_distance = float(np.linalg.norm(presence))
            if source_distance < distance_floor:
                band_trace *= source_distance / distance_floor
        if not np.any(band_trace):
            continue
        channel_gains, channel_delays = _channel_basis(
            pan_direction,
            listener_forward,
            listener_right,
            listener_up,
            channels,
            band,
            speed_of_sound=c,
        )
        if channel_delays is None:
            channel_delays = np.zeros(channels, dtype=np.float64)
        for channel in range(channels):
            if channel >= channels or channel_gains[channel] == 0.0:
                continue
            delay_samples = float(channel_delays[channel]) * rate
            if delay_samples <= 1.0e-9:
                impulses[band][:, channel] += band_trace * channel_gains[channel]
            else:
                shifted = int(math.floor(delay_samples))
                fraction = delay_samples - shifted
                if shifted < length:
                    impulses[band][shifted:, channel] += (
                        band_trace[: length - shifted]
                        * channel_gains[channel]
                        * (1.0 - fraction)
                    )
                if shifted + 1 < length and fraction > 0.0:
                    impulses[band][shifted + 1 :, channel] += (
                        band_trace[: length - shifted - 1]
                        * channel_gains[channel]
                        * fraction
                    )

    if convolve_source:
        output = np.zeros((length, channels), dtype=np.float64)
        for band in range(3):
            for channel in range(channels):
                output[:, channel] += _fft_convolve(
                    source_bands[band],
                    impulses[band][:, channel],
                    length,
                )
        return output
    return impulses

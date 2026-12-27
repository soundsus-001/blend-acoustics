"""Regressions for asynchronous preview snapshots and device fallback."""

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import bpy


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import blend_acoustics
from blend_acoustics import realtime


def _check_async_generation():
    """A busy worker must not install a result superseded by newer frames."""
    state = object.__new__(realtime.RealtimePreview)
    state.scene = SimpleNamespace(
        blend_acoustics=SimpleNamespace(acoustic_backend="IMAGE_SOURCE")
    )
    state.active = True
    state._convolution_executor = ThreadPoolExecutor(max_workers=1)
    state._convolution_future = None
    state._convolution_future_generation = -1
    state._convolution_generation = 0
    state._pending_convolution = None
    installed = []
    state._convolution_jobs = lambda frame: [{"frame": frame}]
    state._install_convolution = lambda prepared: installed.append(prepared)

    started = threading.Event()
    release = threading.Event()
    original_worker = realtime._convolution_worker

    def controlled_worker(jobs):
        frame = jobs[0]["frame"]
        if frame == "first":
            started.set()
            if not release.wait(5.0):
                raise RuntimeError("test did not release the first worker")
        if frame == "failure":
            raise RuntimeError("forced worker failure")
        return [{"pointer": frame}]

    realtime._convolution_worker = controlled_worker
    try:
        state._queue_convolution("first")
        assert started.wait(5.0), "the first worker did not start"
        state._queue_convolution("second")
        state._queue_convolution("third")
        assert state._pending_convolution == "third"
        release.set()

        first_future = state._convolution_future
        first_future.result(timeout=5.0)
        state._poll_convolution()
        # The first result is stale.  Only the coalesced third frame may run.
        assert installed == [], installed
        assert state._convolution_future is not None

        third_future = state._convolution_future
        third_future.result(timeout=5.0)
        state._poll_convolution()
        assert installed == [[{"pointer": "third"}]], installed
        assert state._convolution_future is None

        # A replacement that cannot be prepared must not erase the last good
        # graph (the install callback is not called for a failed future).
        state._queue_convolution("failure")
        failed_future = state._convolution_future
        failed_future.exception(timeout=5.0)
        state._poll_convolution()
        assert installed == [[{"pointer": "third"}]], installed
    finally:
        release.set()
        realtime._convolution_worker = original_worker
        state.active = False
        state._convolution_executor.shutdown(wait=True, cancel_futures=True)


def _check_device_fallback():
    """Force constructor failure and fall back to a real default device."""
    settings = bpy.context.scene.blend_acoustics
    original_layout = settings.channel_layout
    original_device_type = realtime.aud.Device
    original_devices = realtime._audio_devices.copy()

    def unavailable_device(*args, **kwargs):
        if not args and not kwargs:
            # Keep the actual Blender aud device, rather than a fake stereo
            # object, so _configure_device observes its real channel count/rate.
            return original_device_type()
        raise RuntimeError("forced multichannel device failure")

    try:
        realtime._audio_devices.clear()
        realtime.aud.Device = unavailable_device
        settings.channel_layout = "SURROUND_5_1"
        device = realtime._get_audio_device(6)

        preview = object.__new__(realtime.RealtimePreview)
        preview.scene = bpy.context.scene
        preview._configure_device()
        assert preview.device is device
        assert preview.requested_channels == 6
        assert preview.channels == int(device.channels) == 2
        assert preview.rate == int(device.rate) == 48000
        assert any("instead of 6" in warning for warning in preview.warnings)
    finally:
        realtime.aud.Device = original_device_type
        realtime._audio_devices.clear()
        realtime._audio_devices.update(original_devices)
        settings.channel_layout = original_layout


def _check_partial_speaker_failure():
    """A failed speaker keeps its graph while healthy speakers crossfade."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.blend_acoustics.add_listener()
    listener = bpy.context.object
    listener.location = (0.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    first = bpy.context.object
    first.location = (-1.0, 0.0, 0.0)
    bpy.ops.blend_acoustics.add_speaker(mode="POINT")
    second = bpy.context.object
    second.location = (1.0, 0.0, 0.0)
    settings = bpy.context.scene.blend_acoustics
    settings.acoustic_backend = "IMAGE_SOURCE"
    settings.use_viewport_listener = False
    settings.duration = 0.2
    settings.max_reflections = 0
    settings.diffuse_reverb = False
    settings.normalize = False
    settings.realtime_loop = True
    settings.realtime_gpu = False
    settings.channel_layout = "STEREO"

    assert bpy.ops.blend_acoustics.realtime() == {"FINISHED"}
    state = realtime._state
    assert state is not None and state.active
    time.sleep(0.12)
    state._update_convolution_fades()
    assert len(state._convolution_records) == 2, state._convolution_records
    old_records = {
        obj.as_pointer(): record
        for obj, record in (
            (record["obj"], record) for record in state._convolution_records
        )
    }
    failed_pointer = second.as_pointer()
    healthy_pointer = first.as_pointer()
    failed_old = old_records[failed_pointer]
    healthy_old = old_records[healthy_pointer]

    original_prepare = realtime._prepare_convolution_sound

    def fail_one_speaker(**job):
        if job["pointer"] == failed_pointer:
            raise RuntimeError("forced partial-speaker failure")
        return original_prepare(**job)

    realtime._prepare_convolution_sound = fail_one_speaker
    try:
        state._refresh_convolution()
        failed_current = next(
            record
            for record in state._convolution_records
            if record["obj"].as_pointer() == failed_pointer
            and record["handle"] == failed_old["handle"]
        )
        assert not failed_current["fading_out"], failed_current
        assert failed_old["handle"].status, "failed speaker's previous graph stopped"

        healthy_old_current = next(
            record
            for record in state._convolution_records
            if record["obj"].as_pointer() == healthy_pointer
            and record["handle"] == healthy_old["handle"]
        )
        assert healthy_old_current["fading_out"], healthy_old_current
        assert any(
            record["obj"].as_pointer() == healthy_pointer
            and record["handle"] != healthy_old["handle"]
            and not record["fading_out"]
            for record in state._convolution_records
        ), "healthy speaker did not install its replacement graph"
        assert bpy.ops.blend_acoustics.stop() == {"FINISHED"}
    finally:
        realtime._prepare_convolution_sound = original_prepare
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()


def main():
    blend_acoustics.register()
    try:
        _check_async_generation()
        _check_device_fallback()
        _check_partial_speaker_failure()
        print("REALTIME ASYNC AND DEVICE FALLBACK TEST PASSED")
    finally:
        if realtime._state is not None:
            bpy.ops.blend_acoustics.stop()
        blend_acoustics.unregister()


if __name__ == "__main__":
    main()

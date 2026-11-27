"""Restricted upload decoder subprocess. stdin is a seekable private clip file."""

import math
import os
import resource
import struct
import sys

HEADER = struct.Struct("!IId")  # width, height, declared video duration
PTS = struct.Struct("!d")
MAX_SECONDS = 600
MAX_FPS = 60
MAX_PIXELS = 1920 * 1080


def check_size(width: int, height: int) -> None:
    """Accept landscape and portrait video up to 1080p."""
    short, long = sorted((width, height))
    if not (0 < short <= 1080 and 0 < long <= 1920):
        raise ValueError("invalid dimensions")


def decode(sample_hz: float, pixels_required: bool) -> None:
    """Write bounded RGB frames and their presentation times; never open a URI."""
    import av

    if not 0 < sample_hz <= MAX_FPS:
        raise ValueError("invalid sample rate")
    media = sys.stdin.buffer
    box = media.read(16)
    if box[4:8] != b"ftyp" or box[8:12] not in (
        b"isom",
        b"iso2",
        b"iso4",
        b"iso5",
        b"iso6",
        b"mp41",
        b"mp42",
        b"avc1",
        b"M4V ",
        b"MSNV",
        b"dash",
    ):
        raise ValueError("not an MP4")
    media.seek(0)
    with av.open(
        media,
        mode="r",
        format="mov",
        container_options={
            "format_whitelist": "mov",
            "protocol_whitelist": "NONE",
            "codec_whitelist": "h264,aac",
            "enable_drefs": "0",
            "use_absolute_path": "0",
            "max_streams": "2",
            "probesize": "1048576",
            "analyzeduration": "3000000",
        },
    ) as clip:
        if (
            len(clip.streams.video) != 1
            or not clip.duration
            or clip.duration > MAX_SECONDS * av.time_base
        ):
            raise ValueError("expected one video stream")
        video = clip.streams.video[0]
        codec = video.codec_context
        width, height = codec.width, codec.height
        check_size(width, height)
        if (
            codec.name != "h264"
            or not video.duration
            or not video.time_base
            or not video.average_rate
            or not 0 < video.average_rate <= MAX_FPS
            or video.frames > MAX_FPS * MAX_SECONDS
        ):
            raise ValueError("unsupported video")
        duration = float(video.time_base * video.duration)
        if not 0 < duration <= MAX_SECONDS:
            raise ValueError("invalid duration")
        codec.thread_count = 1
        codec.options = {"max_pixels": str(MAX_PIXELS), "err_detect": "explode"}
        out = sys.stdout.buffer
        out.write(HEADER.pack(width, height, duration))
        first = previous = None
        next_sample = 0.0
        for index, frame in enumerate(clip.decode(video)):
            if (
                frame.pts is None
                or frame.time_base is None
                or frame.is_corrupt
                or (frame.width, frame.height) != (width, height)
            ):
                raise ValueError("invalid frame")
            stamp = frame.pts * frame.time_base
            if first is None:
                first = stamp
            t = float(stamp - first)
            if (
                not math.isfinite(t)
                or not 0 <= t < MAX_SECONDS
                or previous is not None
                and t <= previous
                or index >= MAX_FPS * MAX_SECONDS
                or index > (t + 1) * MAX_FPS
            ):
                raise ValueError("invalid timestamps")
            previous = t
            if t + 1e-8 < next_sample:
                continue
            # Skip unobserved intervals. Never synthesize poses between frames.
            next_sample = (math.floor((t + 1e-8) * sample_hz) + 1) / sample_hz
            out.write(PTS.pack(t))
            if not pixels_required:
                continue
            plane = frame.reformat(format="rgb24").planes[0]
            pixels = memoryview(plane)
            stride = width * 3
            if stride == plane.line_size:
                out.write(pixels[: stride * height])
            else:
                for y in range(height):
                    start = y * plane.line_size
                    out.write(pixels[start : start + stride])
        if first is None:
            raise ValueError("no video frames")
        out.flush()


if __name__ == "__main__":
    # Apply limits before loading any native media libraries. The parent also
    # enforces wall time, including when paused waiting for an inference slot.
    os.nice(10)
    resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (1536 << 20, 1536 << 20))
    try:
        decode(float(sys.argv[1]), sys.argv[2] == "pixels")
    except ImportError:
        sys.exit(2)
    except (ValueError, OSError, EOFError, OverflowError):
        sys.exit(1)

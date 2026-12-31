"""FFmpeg utilities for media processing and transcoding."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import time
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import ffmpeg

from pikaraoke.lib.get_platform import is_raspberry_pi, is_running_in_docker

if TYPE_CHECKING:
    from pikaraoke.lib.file_resolver import FileResolver


def get_media_duration(file_path: str) -> float | None:
    """Get the duration of a media file in seconds.

    Returned unrounded: the CDG -t trim needs the exact length, and the stored
    value is reused for it, so rounding here would clip the end of a CDG song.

    Args:
        file_path: Path to the media file.

    Returns:
        Duration in seconds, or None if unable to determine.
    """
    if file_path.startswith("-"):
        return None
    start = time.monotonic()
    try:
        duration = float(ffmpeg.probe(file_path)["format"]["duration"])
    except Exception:
        logging.debug("Duration probe failed for %s", file_path)
        return None
    logging.debug("Duration probe of %s took %.0f ms", file_path, (time.monotonic() - start) * 1000)
    return duration


def _parse_fps(value: str | None) -> float | None:
    """Parse an ffprobe frame-rate rational such as '30000/1001'."""
    if not value:
        return None
    try:
        num, den = value.split("/", 1)
        return float(num) / float(den) if float(den) else None
    except (ValueError, ZeroDivisionError):
        try:
            return float(value)
        except ValueError:
            return None


def get_video_stream_info(file_path: str) -> dict[str, Any] | None:
    """Probe the first video stream for playback compatibility checks."""
    if not file_path or file_path.startswith("-"):
        return None
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,profile,level,pix_fmt,width,height,avg_frame_rate,r_frame_rate,bit_rate",
                "-of",
                "json",
                file_path,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return None
        streams = json.loads(result.stdout).get("streams") or []
        return streams[0] if streams else None
    except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        logging.debug("Video probe failed for %s", file_path)
        return None


def is_safe_for_direct_play(file_path: str) -> bool:
    """Whether a file is safe for browser direct-play on low-powered hosts.

    Chromium on a Pi software-decodes or relies on a narrow hardware H.264
    decoder. Anything outside 8-bit H.264 up to 1080p/30fps can stutter or
    wedge the decoder; those files are transcoded instead of copied.
    """
    info = get_video_stream_info(file_path)
    if not info:
        return False
    if str(info.get("codec_name", "")).lower() != "h264":
        return False
    pix_fmt = str(info.get("pix_fmt", "")).lower()
    if pix_fmt not in ("yuv420p", "yuvj420p"):
        return False
    profile = str(info.get("profile", "")).lower()
    if not any(allowed in profile for allowed in ("baseline", "main", "high")):
        return False
    if "10" in profile or "4:4:4" in profile or "4:2:2" in profile:
        return False
    level = info.get("level")
    if isinstance(level, (int, float)) and level and level > 42:
        return False
    width = int(info.get("width") or 0)
    height = int(info.get("height") or 0)
    if width > 1920 or height > 1080:
        return False
    fps = _parse_fps(info.get("avg_frame_rate")) or _parse_fps(info.get("r_frame_rate"))
    if fps and fps > 30.5:
        return False
    try:
        bitrate = int(info.get("bit_rate") or 0)
    except (TypeError, ValueError):
        bitrate = 0
    if bitrate > 6_000_000:
        return False
    return True


def _cdg_background_input(path: str, is_image: bool) -> Any:
    """The background as a 1920x1080 looping source; the output -t trims it.

    A clip is pre-screened to 1920x1080, so it just stream-loops. A still may be
    any size up to the screening cap: it is scaled to cover 1920x1080 once, then
    the single frame is looped, so the resize never runs per frame.
    """
    if is_image:
        return (
            ffmpeg.input(path)
            .video.filter("scale", 1920, 1080, force_original_aspect_ratio="increase")
            .filter("crop", 1920, 1080)
            .filter("loop", loop=-1, size=1)
            .filter("fps", 25)
        )
    return ffmpeg.input(path, stream_loop=-1).video


def _composite_cdg_over_background(cdg: Any, background: Any) -> Any:
    """Overlay the upscaled CDG lyrics, with a synthesized black rim, onto media.

    Mirrors splash.html's #cdg-outline filter server-side, for players that
    cannot key the CDG themselves: key the black raster out and dilate a black
    copy under the glyphs so they stay legible over any media.

    The whole key-and-rim composite is built at the CDG's ~300x216 native
    raster; only the single finished layer is nearest-neighbor upscaled to 1080
    and overlaid on the media once. Doing the per-pixel work before the ~25x
    upscale is far cheaper, and because neighbor scaling only replicates pixels,
    the result is identical to building it at 1080. One dilation at native
    becomes a ~5px rim once scaled, standing in for the three passes that ran at
    1080.
    """
    keyed = cdg.filter("format", "rgba").filter("colorkey", "0x000000", 0.1, 0.0)
    split = keyed.filter_multi_output("split", 3)
    glyphs, rim_src, mask_src = split[0], split[1], split[2]
    mask = mask_src.filter("alphaextract").filter("dilation")
    rim = ffmpeg.filter([rim_src.filter("lutrgb", r=0, g=0, b=0), mask], "alphamerge")
    outlined = ffmpeg.overlay(rim, glyphs).filter("scale", -1, 1080, flags="neighbor")
    return ffmpeg.overlay(background, outlined, x="(W-w)/2", y="(H-h)/2")


@lru_cache(maxsize=1)
def _video_sync_option() -> str:
    """Older FFmpeg builds only support the global -vsync option."""
    try:
        help_text = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-h", "full"], stderr=subprocess.STDOUT, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        logging.debug("Could not probe FFmpeg video sync options", exc_info=True)
        return "fps_mode"
    return "fps_mode" if b"-fps_mode" in help_text else "vsync"


def build_ffmpeg_cmd(
    fr: FileResolver,
    semitones: int = 0,
    normalize_audio: bool = True,
    force_mp4_encoding: bool = False,
    buffer_fully_before_playback: bool = False,
    avsync: float = 0,
    cdg_pixel_scaling: bool = False,
    cdg_background_path: str | None = None,
    cdg_background_is_image: bool = False,
) -> Any:
    """Build an ffmpeg command for transcoding media.

    Handles video/audio codec selection, pitch shifting, audio normalization,
    and CDG file rendering.

    Args:
        fr: FileResolver instance with source file information.
        semitones: Number of semitones to shift pitch (0 = no shift).
        normalize_audio: Whether to apply loudness normalization.
        force_mp4_encoding: If True, force mp4 encoding.
        avsync: Audio/video sync adjustment in seconds.
        cdg_pixel_scaling: Nearest-neighbor upscale CDG server-side, for
            players that cannot pixel-scale it themselves (e.g. TV browsers).
        cdg_background_path: A screened 1080p image or H.264 clip to composite
            behind the CDG lyrics. Only used with cdg_pixel_scaling.
        cdg_background_is_image: Whether that background is a still, not a clip.

    Returns:
        ffmpeg stream object ready to execute with run_async().
    """
    avsync = float(avsync)
    is_cdg = fr.cdg_file_path is not None or fr.cdg_stream is not None
    # Full-frame photographic output, so the CDG 500k graphics tier no longer fits.
    is_cdg_composite = is_cdg and cdg_pixel_scaling and cdg_background_path is not None
    is_transposed = semitones != 0

    if fr.file_path is None:
        raise ValueError("File path is required to build ffmpeg command")

    # Use h/w acceleration on Pi
    using_hardware_encoder = supports_hardware_h264_encoding()
    default_vcodec = "h264_v4l2m2m" if using_hardware_encoder else "libx264"

    # CDG always needs encoding. MP4 may be copied only when it is a Pi-safe
    # H.264 stream; hostile codecs/profiles (HEVC, AV1, 10-bit, high fps/bitrate)
    # are transcoded instead of being handed to the browser decoder.
    if is_cdg:
        vcodec = "libx264"
    elif fr.file_extension == ".mp4" and is_safe_for_direct_play(fr.file_path):
        vcodec = "copy"
    else:
        vcodec = default_vcodec

    # Optimize bitrate: CDG is simple graphics (500k), video files need more.
    # Keep Pi output at 2M and cap spikes with maxrate/bufsize below.
    if is_cdg and not is_cdg_composite:
        vbitrate = "500k"
    elif using_hardware_encoder or is_raspberry_pi():
        vbitrate = "2M"
    else:
        vbitrate = "5M"

    # Copy audio if no processing needed, otherwise re-encode with AAC
    # CDG always re-encodes audio for compatibility
    acodec = "aac" if is_cdg or is_transposed or normalize_audio or avsync != 0 else "copy"

    # Generate timestamps for container/codec combinations with VFR or bad pts.
    if is_cdg:
        input = ffmpeg.input(fr.file_path)
    else:
        input = ffmpeg.input(fr.file_path, **{"fflags": "+genpts"})
    audio = input.audio

    # Audio sync adjustment: delay or trim
    if avsync > 0:
        audio = audio.filter("adelay", f"{avsync * 1000}|{avsync * 1000}")
    elif avsync < 0:
        audio = audio.filter("atrim", start=-avsync)

    # Pitch shifting: 2^(semitones/12)
    if is_transposed:
        audio = audio.filter("rubberband", pitch=2 ** (semitones / 12))

    # Loudness normalization
    if normalize_audio:
        audio = audio.filter("loudnorm", i=-16, tp=-1.5, lra=11)

    # Video source: CDG input or original video stream
    if is_cdg:
        logging.info("Playing CDG/MP3 file: " + fr.file_path)
        if fr.cdg_stream is not None:
            # Decoded from an .mcg; the caller writes it to ffmpeg's stdin
            cdg_input = ffmpeg.input("pipe:", f="cdg", copyts=None)
        else:
            cdg_input = ffmpeg.input(fr.cdg_file_path, copyts=None)
        video = cdg_input.video.filter("fps", fps=25)
        # CDG graphics end 7-17s before the music, and Chromium 150+ stops at the
        # shorter track rather than playing through, so "ended" never fires (#942).
        # 600s is a ceiling on any outro; -t trims back to the audio length.
        video = video.filter("tpad", stop_mode="clone", stop_duration=600)
        # CDG is pixel art at a ~300x216 native canvas. A Chromium kiosk
        # pixel-scales the <video> itself (image-rendering, in splash.html), so
        # it is crisp with no server cost. Engines that ignore image-rendering
        # on video (WebKit, some smart TVs) leave CDG soft; for such a player an
        # admin opts into this server-side nearest-neighbor upscale to 1080 (1:1
        # on a 1080 panel). Off by default: it adds encode cost and a low-powered
        # kiosk (Pi 3B+) cannot software-decode 1080.
        if is_cdg_composite:
            background = _cdg_background_input(cdg_background_path, cdg_background_is_image)
            video = _composite_cdg_over_background(video, background)
        elif cdg_pixel_scaling:
            video = video.filter("scale", -1, 1080, flags="neighbor")
    else:
        video = input.video

    # Trim the padded output back to the audio. fr.duration is the exact probed
    # length (reused from the stored value on a replay, so no re-probe), and
    # avsync shifts the audio after the probe, so fold it into the cut.
    cdg_opts: dict[str, Any] = {}
    if vcodec != "copy":
        cdg_opts["pix_fmt"] = "yuv420p"
    if is_cdg and fr.duration:
        cdg_opts["t"] = fr.duration + avsync

    encode_opts: dict[str, Any] = {}
    if vcodec != "copy":
        encode_opts["preset"] = "ultrafast"
        if vcodec != "h264_v4l2m2m":
            encode_opts["profile:v"] = "main"
        if not is_cdg:
            encode_opts.update(
                {
                    "maxrate": vbitrate,
                    "bufsize": "4M",
                    "g": 60,
                }
            )

    # Build output based on format
    if force_mp4_encoding:
        movflags = (
            "+faststart" if buffer_fully_before_playback else "frag_keyframe+default_base_moof"
        )
        output = ffmpeg.output(
            audio,
            video,
            fr.output_file,
            vcodec=vcodec,
            acodec=acodec,
            listen=1,
            f="mp4",
            video_bitrate=vbitrate,
            movflags=movflags,
            **(encode_opts if vcodec != "copy" else {}),
            **cdg_opts,
        )
    else:
        # HLS format with fMP4 segments
        # Both MP4 and HLS streaming modes use this - difference is in serving:
        # - mp4: Stream concatenates init + segments for progressive playback
        # - hls: Browser requests segments via .m3u8 playlist
        # Segments can only start on a keyframe. When re-encoding, x264's default
        # 10s GOP overrides hls_time and playback buffers a far larger lead than
        # hls_time implies, so force a keyframe every hls_segment_seconds and tie
        # the two to one value. A copied stream (direct-play .mp4) has no encoder
        # to instruct and keeps its source keyframes, so the option is omitted
        # there rather than silently ignored.
        hls_segment_seconds = 3
        extra_opts = {
            _video_sync_option(): "cfr",
            "avoid_negative_ts": "make_zero",
        }
        if vcodec != "copy":
            extra_opts["force_key_frames"] = f"expr:gte(t,n_forced*{hls_segment_seconds})"
        output = ffmpeg.output(
            audio,
            video,
            fr.output_file,
            vcodec=vcodec,
            acodec="aac",
            audio_bitrate="192k",
            ac=2,  # Force stereo
            ar=48000,  # Standard sample rate
            f="hls",
            hls_time=hls_segment_seconds,
            hls_list_size=0,
            hls_playlist_type="event",
            hls_segment_type="fmp4",
            hls_fmp4_init_filename=fr.init_filename,
            hls_segment_filename=fr.segment_pattern,
            video_bitrate=vbitrate,
            **(encode_opts if vcodec != "copy" else {}),
            **cdg_opts,
            **extra_opts,
        )

    args = output.get_args()
    logging.debug(f"COMMAND: ffmpeg " + " ".join(args))
    return output


def get_ffmpeg_version() -> str:
    """Get the installed FFmpeg version string.

    Returns:
        Version string, or an error message if FFmpeg is not installed
        or version cannot be parsed.
    """
    try:
        # Execute the command 'ffmpeg -version'
        result = subprocess.run(
            ["ffmpeg", "-version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        # Parse the first line to get the version
        first_line = result.stdout.split("\n")[0]
        version_info = first_line.split(" ")[2]  # Assumes the version info is the third element
        return version_info
    except FileNotFoundError:
        return "FFmpeg is not installed"
    except IndexError:
        return "Unable to parse FFmpeg version"


def is_transpose_enabled() -> bool:
    """Check if FFmpeg has the rubberband filter for pitch shifting.

    Returns:
        True if rubberband filter is available, False otherwise.
    """
    try:
        filters = subprocess.run(["ffmpeg", "-filters"], capture_output=True)
    except FileNotFoundError:
        return False
    except IndexError:
        return False
    return "rubberband" in filters.stdout.decode()


def supports_hardware_h264_encoding() -> bool:
    """Check if hardware H.264 encoding (h264_v4l2m2m) is available.

    Only returns True on ARM architecture (Raspberry Pi) where h264_v4l2m2m
    is actually supported. On x86/Intel systems, returns False to use software encoding.

    Returns:
        True if hardware encoding is available, False otherwise.
    """
    # Check CPU architecture first - h264_v4l2m2m only works on ARM
    arch = platform.machine().lower()
    is_arm = any(arm_variant in arch for arm_variant in ["arm", "aarch"])

    if not is_arm:
        # Not ARM (probably Intel x86/x64), don't use h264_v4l2m2m
        logging.debug(f"CPU architecture {arch} is not ARM, using software encoder")
        return False

    if is_running_in_docker():
        # Docker containers do not have access to the GPU
        logging.debug("Running in Docker where GPU access is not available, using software encoder")
        return False

    # On ARM, check if h264_v4l2m2m is available
    try:
        codecs = subprocess.run(["ffmpeg", "-codecs"], capture_output=True)
    except FileNotFoundError:
        return False
    except IndexError:
        return False

    has_encoder = "h264_v4l2m2m" in codecs.stdout.decode()
    if not has_encoder:
        logging.debug("ARM platform but h264_v4l2m2m not available")
        return False

    # Codec listing is not proof that the V4L2 M2M device works. A broken
    # driver can stall or wedge the Pi, so run a tiny smoke encode first.
    try:
        smoke = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:d=0.1",
                "-c:v",
                "h264_v4l2m2m",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=5,
        )
        if smoke.returncode != 0:
            logging.warning("h264_v4l2m2m smoke test failed; using software encoder")
            return False
    except (OSError, subprocess.SubprocessError) as e:
        logging.warning(f"h264_v4l2m2m smoke test failed: {e}")
        return False

    logging.info("ARM platform detected, using h264_v4l2m2m hardware encoder")
    return True


def is_ffmpeg_installed() -> bool:
    """Check if FFmpeg is installed and accessible.

    Returns:
        True if FFmpeg is installed, False otherwise.
    """
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True)
    except FileNotFoundError:
        return False
    return True

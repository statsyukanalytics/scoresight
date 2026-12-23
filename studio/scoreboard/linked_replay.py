"""Resolve a stable replay ID on the worker that reads the media."""
import re

from yt_dlp import YoutubeDL


def _resolve(video_id, progressive):
    if not re.fullmatch(r"[0-9]{1,20}", video_id):
        raise ValueError("Invalid archive video ID")
    selector = "b[protocol=https]" if progressive else "b[height=720][protocol^=m3u8]/b[protocol=https]"
    with YoutubeDL({"quiet": True, "noplaylist": True, "format": selector, "socket_timeout": 20}) as ydl:
        return ydl.extract_info("https://ok.ru/video/" + video_id, download=False)


def resolve_replay(video_id, progressive=False):
    info = _resolve(video_id, progressive)
    return info["url"], info.get("http_headers", {}), float(info["duration"])


def ocr_source_info(video_id):
    info = _resolve(video_id, False)
    http_headers = dict(info.get("http_headers", {}))
    options = ffmpeg_headers(http_headers)
    protocol = info.get("protocol", "")
    if protocol.startswith("m3u8"):
        options += ["-http_persistent", "1", "-http_multiple", "1"]
    return info["url"], options, http_headers, protocol


def ocr_source(video_id):
    url, options, _, _ = ocr_source_info(video_id)
    return url, options


def ffmpeg_headers(headers):
    return ["-headers", "".join(f"{key}: {value}\r\n" for key, value in headers.items())]

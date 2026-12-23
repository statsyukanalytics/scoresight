"""Parallel VOD MPEG-TS HLS segment fetcher and direct-segment discovery helpers.

FFmpeg's built-in HLS demuxer fetches segments with limited HTTP concurrency and re-downloads
the full playlist on every seek probe. This stdlib-only helper:
1. Parses a VOD MPEG-TS `.m3u8` playlist once.
2. Lets early layout discovery probe single `.ts` segments directly in parallel.
3. Streams ordered segments from a bounded sliding-window HTTP worker pool into FFmpeg stdin
   (`-f mpegts -i pipe:0`) so hardware NVDEC cropping (`h264_cuvid -crop`) stays saturated.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class HlsPlaylist:
    url: str
    segments: tuple[tuple[float, float, str], ...]  # (start_s, dur_s, segment_url)
    total_duration: float
    http_headers: dict[str, str]


def _fetch_bytes(
    url: str, headers: dict[str, str], timeout: float = 20.0, retries: int = 4
) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        req = Request(url, headers=headers)
        try:
            with urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if (
                isinstance(exc, HTTPError)
                and 400 <= exc.code < 500
                and exc.code not in (408, 429)
            ):
                raise
            if attempt + 1 < retries:
                time.sleep(min(4.0, 0.35 * (2**attempt)))
    raise RuntimeError(
        f"HLS fetch failed after {retries} attempts: {url}: {last_err}"
    ) from last_err


def _is_fmp4_or_non_ts(seg_url: str) -> bool:
    path = urlparse(seg_url).path.lower()
    return path.endswith((".m4s", ".mp4", ".aac", ".mp3", ".webvtt", ".vtt"))


def load_vod_mpegts_playlist(
    playlist_url: str,
    http_headers: dict[str, str] | None = None,
    *,
    timeout: float = 15.0,
    _depth: int = 0,
) -> HlsPlaylist | None:
    """Parse a standard unencrypted VOD MPEG-TS playlist, or return None to fall back to FFmpeg."""
    if _depth > 2:
        return None
    hdrs = dict(http_headers or {})
    try:
        text = _fetch_bytes(playlist_url, hdrs, timeout=timeout, retries=3).decode(
            "utf-8", errors="replace"
        )
    except Exception:
        return None

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines or lines[0] != "#EXTM3U":
        return None

    # Handle one master playlist indirection if encountered
    if any(ln.startswith("#EXT-X-STREAM-INF:") for ln in lines):
        best_url = None
        best_score = -1
        for i, ln in enumerate(lines):
            if (
                ln.startswith("#EXT-X-STREAM-INF:")
                and i + 1 < len(lines)
                and not lines[i + 1].startswith("#")
            ):
                cand = urljoin(playlist_url, lines[i + 1])
                if "RESOLUTION=" in ln:
                    res = ln.split("RESOLUTION=", 1)[1].split(",", 1)[0]
                    try:
                        h = int(res.lower().split("x")[1])
                    except (IndexError, ValueError):
                        h = 720
                else:
                    h = 720
                score = h if h <= 720 else max(0, 1440 - h)
                if score > best_score:
                    best_score = score
                    best_url = cand
        if best_url is None:
            return None
        return load_vod_mpegts_playlist(
            best_url, hdrs, timeout=timeout, _depth=_depth + 1
        )

    if any(
        ln.startswith("#EXT-X-KEY:")
        or ln.startswith("#EXT-X-MAP:")
        or ln.startswith("#EXT-X-BYTERANGE:")
        for ln in lines
    ):
        return None
    if not any(ln == "#EXT-X-ENDLIST" for ln in lines):
        return None

    segments: list[tuple[float, float, str]] = []
    cur_start = 0.0
    pending_dur: float | None = None
    for ln in lines:
        if ln.startswith("#EXTINF:"):
            try:
                pending_dur = float(ln[8:].split(",", 1)[0].strip())
            except ValueError:
                return None
        elif not ln.startswith("#"):
            seg_url = urljoin(playlist_url, ln)
            if _is_fmp4_or_non_ts(seg_url):
                return None
            dur = pending_dur if pending_dur is not None else 0.0
            segments.append((cur_start, dur, seg_url))
            cur_start += dur
            pending_dur = None

    if len(segments) < 2 or cur_start <= 0.0:
        return None
    return HlsPlaylist(
        url=playlist_url,
        segments=tuple(segments),
        total_duration=cur_start,
        http_headers=hdrs,
    )


def segment_for_timestamp(
    playlist: HlsPlaylist, timestamp_s: float
) -> tuple[float, str]:
    """Return `(segment_start_s, segment_url)` covering `timestamp_s`."""
    lo, hi = 0, len(playlist.segments) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if playlist.segments[mid][0] <= timestamp_s:
            lo = mid
        else:
            hi = mid - 1
    start_s, _, seg_url = playlist.segments[lo]
    return start_s, seg_url


class HlsPipeWriter:
    """Bounded concurrent segment downloader streaming ordered MPEG-TS bytes to FFmpeg stdin."""

    def __init__(
        self,
        playlist: HlsPlaylist,
        pipe_stdin,
        *,
        workers: int = 12,
        window: int = 24,
        retries: int = 4,
        timeout: float = 20.0,
    ):
        self.playlist = playlist
        self._stdin = pipe_stdin
        self.workers = max(1, min(workers, len(playlist.segments)))
        self.window = max(self.workers, window)
        self.retries = retries
        self.timeout = timeout
        self._stop = threading.Event()
        self.error: BaseException | None = None
        self.bytes_downloaded = 0
        self.segments_downloaded = 0
        self._thread = threading.Thread(
            target=self._run, name="hls-pipe-writer", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        n = len(self.playlist.segments)
        hdrs = self.playlist.http_headers
        in_flight: dict[int, Future[bytes]] = {}
        next_submit = 0
        try:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                while next_submit < min(n, self.window) and not self._stop.is_set():
                    _, _, seg_url = self.playlist.segments[next_submit]
                    in_flight[next_submit] = pool.submit(
                        _fetch_bytes, seg_url, hdrs, self.timeout, self.retries
                    )
                    next_submit += 1

                for idx in range(n):
                    if self._stop.is_set():
                        break
                    fut = in_flight.pop(idx)
                    data = fut.result()
                    if self._stop.is_set():
                        break
                    self.bytes_downloaded += len(data)
                    self.segments_downloaded += 1
                    try:
                        self._stdin.write(data)
                    except (BrokenPipeError, OSError, ValueError):
                        break
                    if next_submit < n and not self._stop.is_set():
                        _, _, seg_url = self.playlist.segments[next_submit]
                        in_flight[next_submit] = pool.submit(
                            _fetch_bytes, seg_url, hdrs, self.timeout, self.retries
                        )
                        next_submit += 1
        except BaseException as exc:
            if not self._stop.is_set():
                self.error = exc
        finally:
            try:
                self._stdin.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)

    def join(self, timeout: float | None = 10.0) -> None:
        self._thread.join(timeout=timeout)

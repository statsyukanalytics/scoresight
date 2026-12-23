"""Unit tests for parallel VOD MPEG-TS HLS segment fetching and ordering."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import threading
import time
import unittest
from unittest.mock import patch

from studio.scoreboard.hls_stream import (
    HlsPipeWriter,
    HlsPlaylist,
    load_vod_mpegts_playlist,
    segment_for_timestamp,
)


class HlsStreamTests(unittest.TestCase):
    def test_parses_vod_mpegts_playlist_and_rejects_encrypted_or_live_or_fmp4(self):
        vod = (
            "#EXTM3U\n"
            "#EXT-X-VERSION:3\n"
            "#EXT-X-TARGETDURATION:6\n"
            "#EXTINF:5.5,\nseg0.ts\n"
            "#EXTINF:6.0,\nseg1.ts\n"
            "#EXTINF:4.2,\nhttps://cdn.example.com/seg2?sig=abc\n"
            "#EXT-X-ENDLIST\n"
        ).encode()
        with patch("studio.scoreboard.hls_stream._fetch_bytes", return_value=vod):
            pl = load_vod_mpegts_playlist("https://cdn.example.com/list/index.m3u8")
        self.assertIsNotNone(pl)
        self.assertEqual(len(pl.segments), 3)
        self.assertAlmostEqual(pl.total_duration, 15.7, places=5)
        self.assertEqual(pl.segments[0][2], "https://cdn.example.com/list/seg0.ts")
        self.assertEqual(pl.segments[2][2], "https://cdn.example.com/seg2?sig=abc")
        self.assertEqual(
            segment_for_timestamp(pl, 0.0)[1], "https://cdn.example.com/list/seg0.ts"
        )
        self.assertEqual(
            segment_for_timestamp(pl, 6.0)[1], "https://cdn.example.com/list/seg1.ts"
        )
        self.assertEqual(
            segment_for_timestamp(pl, 14.0)[1], "https://cdn.example.com/seg2?sig=abc"
        )

        for bad in (
            '#EXTM3U\n#EXT-X-KEY:METHOD=AES-128,URI="k"\n#EXTINF:5,\na.ts\n#EXTINF:5,\nb.ts\n#EXT-X-ENDLIST\n',
            '#EXTM3U\n#EXT-X-MAP:URI="init.mp4"\n#EXTINF:5,\na.m4s\n#EXTINF:5,\nb.m4s\n#EXT-X-ENDLIST\n',
            "#EXTM3U\n#EXTINF:5,\na.ts\n#EXTINF:5,\nb.ts\n",  # live (no ENDLIST)
        ):
            with patch(
                "studio.scoreboard.hls_stream._fetch_bytes", return_value=bad.encode()
            ):
                self.assertIsNone(
                    load_vod_mpegts_playlist("https://cdn.example.com/bad.m3u8")
                )

    def test_parallel_pipe_writer_preserves_exact_segment_order_over_http(self):
        payloads = {f"/seg{i}.ts": f"SEG-{i:02d}-DATA|".encode() for i in range(6)}

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/seg0.ts":
                    time.sleep(0.08)  # force later segments to finish first
                data = payloads.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            segs = tuple(
                (i * 2.0, 2.0, f"http://127.0.0.1:{port}/seg{i}.ts") for i in range(6)
            )
            pl = HlsPlaylist(
                url=f"http://127.0.0.1:{port}/index.m3u8",
                segments=segs,
                total_duration=12.0,
                http_headers={},
            )
            buf = io.BytesIO()
            # Wrap close so we can inspect written bytes
            buf.close = lambda: None  # type: ignore[method-assign]
            writer = HlsPipeWriter(pl, buf, workers=4, window=6)
            writer.join(timeout=5.0)
            self.assertIsNone(writer.error)
            self.assertEqual(writer.segments_downloaded, 6)
            expected = b"".join(payloads[f"/seg{i}.ts"] for i in range(6))
            self.assertEqual(buf.getvalue(), expected)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()

ARG BASE
FROM ${BASE}
RUN pip install --no-cache-dir yt-dlp==2026.10.26
COPY studio/scoreboard /app/studio/scoreboard
RUN SCORESIGHT_DEVICE=cpu python -c "from studio.scoreboard.dedicated_ocr import DedicatedScoreboardOcr; from studio.scoreboard.fast_layout import FastLayoutDetector; DedicatedScoreboardOcr(); FastLayoutDetector()"
ENV SCORESIGHT_ENGINE=dedicated NVIDIA_DRIVER_CAPABILITIES=compute,utility,video

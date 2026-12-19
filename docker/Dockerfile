# AskCam app image for NVIDIA Jetson (JetPack 6 / L4T R36, linux/arm64); also builds on x86-64.
# Base pinned by digest (python:3.10-slim-bookworm, multi-arch index).
FROM python:3.10-slim-bookworm@sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY docker/requirements-jetson.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

COPY pyproject.toml README.md LICENSE ./
COPY askcam ./askcam
RUN pip install --no-deps . \
 && useradd --create-home --uid 10001 askcam \
 && mkdir -p /app/models /app/data /app/media_in \
 && chown -R askcam:askcam /app
USER askcam

EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
  CMD curl -fs http://127.0.0.1:8080/api/health || exit 1
CMD ["askcam", "serve"]

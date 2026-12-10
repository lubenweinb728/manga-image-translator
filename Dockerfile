# syntax=docker/dockerfile:1
ARG OPENVINO_BASE=openvino/ubuntu22_runtime:2026.2.1@sha256:cc495d93ef439311f51324d7dd6c2ac1cec45ced14dcd0a89915646478a37da4
FROM ${OPENVINO_BASE} AS builder
USER root
RUN apt-get update && apt-get install -y --no-install-recommends g++ git python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv --system-site-packages /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"
COPY requirements-docker.txt /tmp/requirements-docker.txt
# CPU wheels are explicit; dependencies cannot replace them with CUDA builds.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install torch==2.12.1+cpu torchvision==0.27.1+cpu --index-url https://download.pytorch.org/whl/cpu
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r /tmp/requirements-docker.txt && python -m pip check
COPY docker/prune_runtime.py /tmp/prune_runtime.py
RUN python -m pip uninstall -y cython && python /tmp/prune_runtime.py

FROM ${OPENVINO_BASE} AS runtime
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libfreetype6 libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH="/app:/opt/intel/openvino/python:/opt/intel/openvino/python/python3" \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY manga_translator /app/manga_translator
COPY server /app/server
COPY dict /app/dict
COPY fonts/OFL* fonts/README.md /app/fonts/
COPY LICENSE /app/LICENSE
COPY docker/entrypoint.py /app/docker-entrypoint.py
RUN mkdir -p /app/models /app/result /config /imgs /imgs-translated \
    && chown -R 1000:1000 /app /config /imgs /imgs-translated
USER openvino
LABEL org.opencontainers.image.version="0.1.1-openvino" \
      org.opencontainers.image.licenses="GPL-3.0-only" \
      org.opencontainers.image.description="Manga translator v0.1.1: OpenVINO 2026.2.1 and CPU only"
ENTRYPOINT ["python", "/app/docker-entrypoint.py"]
CMD ["--help"]

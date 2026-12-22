# syntax=docker/dockerfile:1.7
#
# hailo418: HailoRT 4.18.0 userspace + ZMQ sidecar for Frigate
# Target: linux/amd64, Hailo-8L, host PCIe driver 4.18.0 (not built here)

ARG UBUNTU_VERSION=22.04

############################
# Stage 1: build HailoRT
############################
FROM ubuntu:${UBUNTU_VERSION} AS builder

ARG HAILORT_REPO=https://github.com/hailo-ai/hailort.git
ARG HAILORT_COMMIT=01e4c7f5a7463cc61ef1b2d22c31dd80a3a07d95
ARG HAILORT_VERSION=4.18.0

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates pkg-config \
      python3 python3-dev python3-venv \
 && rm -rf /var/lib/apt/lists/*

# Fetch exactly one commit and verify it
WORKDIR /src/hailort
RUN git init -q . \
 && git remote add origin "${HAILORT_REPO}" \
 && git fetch -q --depth 1 origin "${HAILORT_COMMIT}" \
 && git checkout -q FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "${HAILORT_COMMIT}"

# Build libhailort + hailortcli + Python binding (_pyhailort)
RUN cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DHAILO_BUILD_PYBIND=1 \
      -DPYBIND11_PYTHON_VERSION=3.10 \
      -DPYTHON_EXECUTABLE=/usr/bin/python3 \
 && cmake --build build --config release --parallel "$(nproc)" \
 && cmake --build build --config release --target _pyhailort --parallel "$(nproc)" \
 && cmake --install build \
 && ldconfig

# Python venv (same path and same base Python in runtime stage)
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --upgrade pip setuptools wheel \
 && /opt/venv/bin/pip install --no-cache-dir \
      numpy==1.26.4 \
      pyzmq==26.4.0 \
      argcomplete==3.5.1 \
      contextlib2==21.6.0 \
      future==1.0.0 \
      netaddr==1.3.0 \
      netifaces==0.11.0 \
      verboselogs==1.7

# Install hailo_platform package + compiled binding into the venv
RUN set -eu; \
    PY_SRC=hailort/libhailort/bindings/python/platform/hailo_platform; \
    test -d "$PY_SRC" || { echo "hailo_platform source not found: $PY_SRC" >&2; exit 1; }; \
    SO="$(find build -name '_pyhailort*.so' -print -quit)"; \
    test -n "$SO" || { echo "_pyhailort was not built" >&2; exit 1; }; \
    SITE="$(/opt/venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    cp -a "$PY_SRC" "$SITE/"; \
    cp -a "$SO" "$SITE/hailo_platform/pyhailort/"; \
    find "$SITE/hailo_platform" -name '__pycache__' -prune -exec rm -rf {} +

# Stage runtime files and fail fast on version mismatch
RUN set -eu; \
    mkdir -p /stage/usr/local/bin /stage/usr/local/lib; \
    cp -a "$(command -v hailortcli)" /stage/usr/local/bin/; \
    LIBS="$(find /usr/local/lib -maxdepth 2 -name 'libhailort.so*')"; \
    test -n "$LIBS" || { echo "libhailort not installed" >&2; exit 1; }; \
    cp -a $LIBS /stage/usr/local/lib/; \
    test -e "/stage/usr/local/lib/libhailort.so.${HAILORT_VERSION}" \
      || { echo "expected libhailort.so.${HAILORT_VERSION}" >&2; ls -l /stage/usr/local/lib >&2; exit 1; }; \
    hailortcli --version | tee /tmp/hailortcli.version; \
    grep -q "${HAILORT_VERSION}" /tmp/hailortcli.version; \
    /opt/venv/bin/python -c "import hailo_platform, numpy, zmq; print('imports OK:', hailo_platform.__file__)"

# No-hardware protocol tests
WORKDIR /app
COPY server.py backend.py test_protocol.py ./
RUN /opt/venv/bin/python -m unittest -v test_protocol

############################
# Stage 2: runtime
############################
FROM ubuntu:${UBUNTU_VERSION} AS runtime

ARG HAILORT_COMMIT=01e4c7f5a7463cc61ef1b2d22c31dd80a3a07d95
ARG HAILORT_VERSION=4.18.0

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=builder /stage/ /
COPY --from=builder /opt/venv /opt/venv
RUN ldconfig

WORKDIR /app
COPY server.py backend.py ./

# Runtime smoke test (no device needed)
RUN hailortcli --version \
 && python -c "import hailo_platform, numpy, zmq; print('runtime imports OK')"

LABEL org.opencontainers.image.title="hailo418" \
      org.opencontainers.image.description="HailoRT ${HAILORT_VERSION} ZMQ inference sidecar for Frigate" \
      io.hailo.hailort.version="${HAILORT_VERSION}" \
      io.hailo.hailort.commit="${HAILORT_COMMIT}"

EXPOSE 5555

ENTRYPOINT ["python", "/app/server.py"]
CMD ["--hef", "/models/camera.hef", "--bind", "tcp://*:5555"]

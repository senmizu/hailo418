# syntax=docker/dockerfile:1.7
#
# hailo418: HailoRT 4.18.0 userspace + ZMQ inference sidecar
# Target: linux/amd64, Hailo-8/8L, host PCIe driver 4.18.x (not built here)

############################
# Stage 1: build HailoRT
############################
FROM ubuntu:22.04 AS builder

ARG HAILORT_REPO=https://github.com/hailo-ai/hailort.git
# Upstream release tag (hailo-ai/hailort, Hailo-8/8L line)
ARG HAILORT_REF=v4.18.0
# Optional: full commit SHA to assert the tag has not moved (empty = no check)
ARG HAILORT_COMMIT=
ARG HAILORT_VERSION=4.18.0

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates pkg-config \
      python3 python3-dev python3-venv \
 && rm -rf /var/lib/apt/lists/*

# Fetch the release tag; record (and optionally assert) the resolved commit
WORKDIR /src/hailort
RUN set -eu; \
    git init -q .; \
    git remote add origin "${HAILORT_REPO}"; \
    git fetch -q --depth 1 origin "refs/tags/${HAILORT_REF}:refs/tags/${HAILORT_REF}"; \
    git checkout -q "refs/tags/${HAILORT_REF}"; \
    resolved="$(git rev-parse HEAD)"; \
    echo "HailoRT ${HAILORT_REF} -> ${resolved}"; \
    if [ -n "${HAILORT_COMMIT}" ] && [ "${resolved}" != "${HAILORT_COMMIT}" ]; then \
      echo "tag ${HAILORT_REF} resolves to ${resolved}, expected ${HAILORT_COMMIT}" >&2; exit 1; \
    fi; \
    mkdir -p /stage/usr/local/share/hailo418; \
    printf 'ref=%s\ncommit=%s\n' "${HAILORT_REF}" "${resolved}" \
      > /stage/usr/local/share/hailo418/hailort-source

# libhailort + hailortcli + Python binding (_pyhailort)
RUN cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DHAILO_BUILD_PYBIND=1 \
      -DPYBIND11_PYTHON_VERSION=3.10 \
      -DPYTHON_EXECUTABLE=/usr/bin/python3 \
 && cmake --build build --config release --parallel "$(nproc)" \
 && cmake --build build --config release --target _pyhailort --parallel "$(nproc)" \
 && cmake --install build \
 && ldconfig

# Python venv (same path + same base Python in the runtime stage)
COPY requirements.txt requirements-hailort.txt /tmp/
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --upgrade pip setuptools wheel \
 && /opt/venv/bin/pip install --no-cache-dir \
      -r /tmp/requirements.txt -r /tmp/requirements-hailort.txt

# hailo_platform package + compiled binding into the venv
RUN set -eu; \
    PY_SRC=hailort/libhailort/bindings/python/platform/hailo_platform; \
    test -d "$PY_SRC" || { echo "hailo_platform source not found: $PY_SRC" >&2; exit 1; }; \
    SO="$(find build -name '_pyhailort*.so' -print -quit)"; \
    test -n "$SO" || { echo "_pyhailort was not built" >&2; exit 1; }; \
    SITE="$(/opt/venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    cp -a "$PY_SRC" "$SITE/"; \
    cp -a "$SO" "$SITE/hailo_platform/pyhailort/"; \
    find "$SITE/hailo_platform" -name '__pycache__' -prune -exec rm -rf {} +

# Stage runtime files; fail fast on version mismatch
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
    /opt/venv/bin/python -c "import hailo_platform, numpy, zmq, paho.mqtt; print('imports OK:', hailo_platform.__file__)"

# No-hardware tests against the exact venv that ships
COPY app/ /app/
COPY tests/ /build-tests/
RUN cd /build-tests && PYTHONPATH=/app /opt/venv/bin/python -m unittest discover -s . -v

############################
# Stage 2: runtime
############################
FROM ubuntu:22.04 AS runtime

ARG HAILORT_REF=v4.18.0
ARG HAILORT_VERSION=4.18.0

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HAILO418_EXPECTED_DRIVER=4.18.

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=builder /stage/ /
COPY --from=builder /opt/venv /opt/venv
RUN ldconfig

WORKDIR /app
COPY app/ /app/

RUN cat /usr/local/share/hailo418/hailort-source \
 && hailortcli --version \
 && python -c "import hailo_platform, numpy, zmq, paho.mqtt; print('runtime imports OK')"

LABEL io.hailo.hailort.version="${HAILORT_VERSION}" \
      io.hailo.hailort.ref="${HAILORT_REF}"

EXPOSE 5555

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "/app/health.py", "--check"]

ENTRYPOINT ["python", "/app/server.py"]
CMD ["--hef", "/models/camera.hef", "--bind", "tcp://*:5555"]

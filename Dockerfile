FROM python:3.10-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir \
    "numpy==1.26.4" \
    "pyzmq==26.4.0"

COPY server.py backend.py test_protocol.py ./

CMD ["python3", "-m", "unittest", "-v", "test_protocol"]

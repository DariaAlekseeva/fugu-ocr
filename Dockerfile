# Fugu OCR as an HTTP service.
#
#   CPU (default):  docker build -t fugu-ocr .
#                   The quick path: the small reader, no PyTorch in the image.
#   GPU (CUDA):     docker build -t fugu-ocr:gpu --build-arg EXTRA=full --build-arg SERVE_ARGS="--reader full --gpu-mem-cap 4" .
#                   The full reader, with PyTorch and its CUDA libraries from PyPI.
#   Weights inside the image instead of a download at first start:  --build-arg BAKE_WEIGHTS=small   (or full, all)
#
#   docker run -p 8000:8000 -e FUGU_OCR_TOKEN=<secret> -v fugu-ocr-data:/data fugu-ocr
FROM python:3.12-slim

# the reader builds its small C++ helpers the first time it runs (without a compiler it takes a slower path)
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*

ARG EXTRA=""
WORKDIR /app
COPY pyproject.toml README.md LICENSE.md ./
COPY src ./src
RUN pip install --no-cache-dir ".${EXTRA:+[$EXTRA]}"

# weights and working files; mount a volume here to keep downloaded weights between containers
ENV FUGU_OCR_HOME=/data
ARG BAKE_WEIGHTS=""
RUN if [ -n "${BAKE_WEIGHTS}" ]; then fugu-ocr weights --reader "${BAKE_WEIGHTS}"; fi

ARG SERVE_ARGS="--quick"
ENV FUGU_OCR_SERVE_ARGS=${SERVE_ARGS}
EXPOSE 8000
# The server refuses to listen on 0.0.0.0 unless FUGU_OCR_TOKEN is set.
CMD ["sh", "-c", "exec fugu-ocr serve --host 0.0.0.0 --port 8000 $FUGU_OCR_SERVE_ARGS"]

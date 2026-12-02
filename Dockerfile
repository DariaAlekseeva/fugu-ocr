# Fugu OCR as an HTTP service.
#
#   CPU (default):  docker build -t fugu-ocr .
#   GPU (CUDA):     docker build -t fugu-ocr:gpu --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124 \
#                       --build-arg SERVE_ARGS="--reader full --gpu-mem-cap 4" .
#   Weights inside the image instead of a download at first start:  --build-arg BAKE_WEIGHTS=small   (or full, all)
#
#   docker run -p 8000:8000 -e FUGU_OCR_TOKEN=<secret> -v fugu-ocr-data:/data fugu-ocr
FROM python:3.12-slim

# the reader builds two small C++ helpers the first time it runs
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
WORKDIR /app
COPY pyproject.toml README.md LICENSE.md ./
COPY src ./src
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX} && pip install --no-cache-dir .

# weights and working files; mount a volume here to keep downloaded weights between containers
ENV FUGU_OCR_HOME=/data
ARG BAKE_WEIGHTS=""
RUN if [ -n "${BAKE_WEIGHTS}" ]; then fugu-ocr weights --reader "${BAKE_WEIGHTS}"; fi

# CPU default: the quick path (small reader). The full reader takes about 11 s a page on a CPU.
ARG SERVE_ARGS="--quick"
ENV FUGU_OCR_SERVE_ARGS=${SERVE_ARGS}
EXPOSE 8000
# The server refuses to listen on 0.0.0.0 unless FUGU_OCR_TOKEN is set.
CMD ["sh", "-c", "exec fugu-ocr serve --host 0.0.0.0 --port 8000 $FUGU_OCR_SERVE_ARGS"]

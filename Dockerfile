# Only llama-server and the CUDA 12 backend are taken from the Ollama image.
# CUDA 12 on purpose: it ships ready-made kernels for the RTX 20 series, while
# the CUDA 13 build recompiles them for a minute at every start.
FROM ollama/ollama:0.40.22 AS llama
RUN mkdir -p /out && cp -a /usr/lib/ollama/llama-server /usr/lib/ollama/lib*.so* /usr/lib/ollama/*LICENSE* /out/ \
    && cp -a /usr/lib/ollama/cuda_v12 /out/

FROM python:3.13-slim-trixie
LABEL org.opencontainers.image.source="https://github.com/legop3/slop-mrr-driver" \
      org.opencontainers.image.description="A local vision-language model that drives an MRR rover"
WORKDIR /app
COPY --from=llama /out /opt/llama
COPY requirements.txt .
RUN pip install --no-cache-dir --only-binary :all: -r requirements.txt \
    && useradd -m -u 10001 driver && mkdir /data && chown driver:driver /data
COPY slopdriver slopdriver
USER driver
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 DATA_DIR=/data HOST=0.0.0.0 PORT=8080 \
    LLAMA_SERVER=/opt/llama/llama-server LD_LIBRARY_PATH=/opt/llama:/opt/llama/cuda_v12 \
    GGML_BACKEND_PATH=/opt/llama/cuda_v12/libggml-cuda.so
EXPOSE 8080
HEALTHCHECK --interval=20s --timeout=4s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)"]
CMD ["python", "-m", "slopdriver"]

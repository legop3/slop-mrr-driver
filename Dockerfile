FROM ollama/ollama:latest
LABEL org.opencontainers.image.source="https://github.com/legop3/slop-mrr-driver" \
      org.opencontainers.image.description="Standalone local vision-driven MRR client"
USER root
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates libgomp1 && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv \
    && useradd -m -u 10001 driver \
    && mkdir -p /data/models && chown -R driver:driver /data
COPY requirements.txt .
RUN /opt/venv/bin/pip install --no-cache-dir -r requirements.txt
COPY driver.py policy.py player.py settings.py supervisor.py dashboard.html ./
USER driver
ENV PYTHONUNBUFFERED=1 DATA_DIR=/data OLLAMA_MODELS=/data/models OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0
EXPOSE 8080
HEALTHCHECK --interval=20s --timeout=4s CMD /opt/venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')"
ENTRYPOINT ["/opt/venv/bin/python","/app/supervisor.py"]
CMD []

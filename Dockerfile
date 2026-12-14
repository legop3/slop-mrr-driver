FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m -u 10001 driver && mkdir /data && chown driver:driver /data
COPY driver.py policy.py dashboard.html ./
USER driver
ENV PYTHONUNBUFFERED=1 DATA_DIR=/data
EXPOSE 8080
HEALTHCHECK --interval=20s --timeout=4s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')"
CMD ["python","driver.py"]

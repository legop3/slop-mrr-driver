"""Run both services in one container; fail together and shut down safely."""
import signal
import subprocess
import sys
import time

stopping=False
def stop(*_):
    global stopping
    stopping=True
for sig in (signal.SIGINT,signal.SIGTERM):
    signal.signal(sig,stop)
ollama=subprocess.Popen(["ollama","serve"])
driver=None
code=0
try:
    driver=subprocess.Popen([sys.executable,"/app/driver.py"])
    while not stopping:
        if ollama.poll() is not None or driver.poll() is not None:
            code=1
            break
        time.sleep(.2)
finally:
    # Let the driver stop and release before stopping the model service.
    if driver and driver.poll() is None:
        driver.terminate()
        try: driver.wait(timeout=12)
        except subprocess.TimeoutExpired: driver.kill();driver.wait()
    if ollama.poll() is None:
        ollama.terminate()
        try: ollama.wait(timeout=5)
        except subprocess.TimeoutExpired: ollama.kill();ollama.wait()
sys.exit(code)

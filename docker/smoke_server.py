import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

log = open('/tmp/server-smoke.log', 'w')
proc = subprocess.Popen([sys.executable, 'server/main.py', '--host', '127.0.0.1',
                         '--port', '18000', '--start-instance', '--use-igpu'],
                        stdout=log, stderr=log, start_new_session=True)
try:
    for attempt in range(90):
        if proc.poll() is not None:
            raise RuntimeError(Path('/tmp/server-smoke.log').read_text())
        try:
            with urllib.request.urlopen('http://127.0.0.1:18000/openapi.json', timeout=1) as response:
                assert response.status == 200
            print('Web backend with --use-igpu: HTTP 200')
            break
        except OSError:
            time.sleep(1)
    else:
        raise TimeoutError(Path('/tmp/server-smoke.log').read_text())
finally:
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=15)
    log.close()

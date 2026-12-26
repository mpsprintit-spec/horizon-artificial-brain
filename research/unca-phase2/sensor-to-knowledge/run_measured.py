"""Run one command and keep its exact logs, CPU, wall time and peak RSS."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

log = Path(sys.argv[1])
started = time.monotonic()
with log.open("w") as stream:
    process = subprocess.Popen(sys.argv[2:], stdout=stream, stderr=subprocess.STDOUT)
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
measurements = dict(
    command=sys.argv[2:],
    exit_code=process.returncode,
    wall_seconds=time.monotonic() - started,
    user_seconds=usage.ru_utime,
    system_seconds=usage.ru_stime,
    peak_rss_kib=usage.ru_maxrss,
)
log.with_suffix(".resources.json").write_text(json.dumps(measurements, indent=2) + "\n")
sys.exit(process.returncode)

import subprocess
import sys
import time

import psutil

assert len(sys.argv) >= 2

process = subprocess.Popen(sys.argv[1:])
root = psutil.Process(process.pid)

peak_kb = 0
peak_processes = 0 
metric = None
sample_interval = 0.2

errors = 0

while process.poll() is None:
    try:
        processes = [root] + root.children(recursive=True)
    except psutil.Error:
        processes = []

    total = 0
    measured = 0

    for p in processes:
        pss = 0
        try:
            with open(f"/proc/{p.pid}/smaps_rollup","rb") as f:
                for line in f:
                    if line.startswith(b"Pss:"):
                        pss = int(line.split()[1])
                        break

            total+=pss
            measured+=1
        except (PermissionError, ProcessLookupError, FileNotFoundError):
            errors+=1
            continue

    if total > peak_kb:
        peak_kb = total 
        peak_processes = measured

    time.sleep(sample_interval)

return_code = process.wait()

print(
    f"{peak_kb / 1024:.1f} MiB "
    f"across {peak_processes} processes "
    f"num errors: {errors}"
)

sys.exit(return_code)

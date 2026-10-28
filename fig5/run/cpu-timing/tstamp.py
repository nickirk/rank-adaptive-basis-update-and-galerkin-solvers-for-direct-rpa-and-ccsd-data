"""Prefix every line of stdin with the Unix time, so PySCF's per-cycle lines carry wall-clock stamps."""
import sys
import time

for line in sys.stdin:
    sys.stdout.write(f"{time.time():.1f} {line}")
    sys.stdout.flush()

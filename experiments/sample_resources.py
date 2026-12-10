"""Sample CPU and memory of every compose container (docker stats) into a CSV until stopped.

    python experiments/sample_resources.py --out experiments/results/resources.csv
Each row: UTC timestamp, container, compose service, CPU %, memory MiB. Rows are flushed as written.
"""
import argparse
import csv
import os
import re
import subprocess
import time
from datetime import datetime, timezone

DOCKER = os.getenv("DOCKER_EXE", "docker")
UNITS = {"B": 1 / 2**20, "KiB": 1 / 1024, "MiB": 1, "GiB": 1024, "kB": 1e3 / 2**20, "MB": 1e6 / 2**20,
         "GB": 1e9 / 2**20}


def to_mib(text: str) -> float:
    m = re.match(r"([\d.]+)\s*([A-Za-z]+)", text.strip())
    return round(float(m.group(1)) * UNITS.get(m.group(2), 1), 1) if m else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--project", default="insurance-ragops")
    a = ap.parse_args()
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["utc", "container", "service", "cpu_percent", "mem_mib"])
        while True:
            ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
            out = subprocess.run([DOCKER, "stats", "--no-stream", "--format", "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}"],
                                 capture_output=True, text=True, timeout=60).stdout
            for line in out.splitlines():
                name, cpu, mem = line.split("|")
                if not name.startswith(a.project + "-"):
                    continue
                service = re.sub(r"-\d+$", "", name[len(a.project) + 1:])
                w.writerow([ts, name, service, cpu.rstrip("%"), to_mib(mem.split("/")[0])])
            fh.flush()


if __name__ == "__main__":
    main()

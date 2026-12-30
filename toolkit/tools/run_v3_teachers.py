#!/usr/bin/env python3
"""Train both 11-class High-Res Stride-4 Teachers in parallel:
  - <peer host> (8x H20): ConvNeXt-Large CLIP @ 576x384 -> 36x24
  - <local host> (8x H20): Swin-Base IN22K @ 384x384 -> 36x24
Always restores GPU daemons in finally block."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

MON_LOCK = threading.Lock()
LOCAL_HOST = os.environ.get("A7R4_LOCAL_HOST", "node-b")
H28 = os.environ.get("A7R4_PEER_HOST", "node-a")
WORK = os.environ.get("A7R4_AI_WORKDIR", "a7r4_ai_train")
TORCHRUN = os.environ.get("A7R4_TORCHRUN", "torchrun")
SOCK28 = os.path.join(tempfile.gettempdir(), "taiji-monitor-28-7-195-85.sock")


def monitor_api(action: str, host: str | None = None, retries: int = 12) -> dict:
    url = f"http://localhost/monitor/api/{action}"
    for attempt in range(retries):
        with MON_LOCK:
            data = json.dumps({"host": host}).encode() if host else None
            req = urllib.request.Request(
                url, data=data,
                headers={"X-GPU-Monitor": "1", "Content-Type": "application/json"},
                method="POST" if data else "GET",
            )
            try:
                with urllib.request.urlopen(req, timeout=25) as r:
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")
                if e.code == 409 and attempt + 1 < retries:
                    pass
                else:
                    raise RuntimeError(f"monitor {action} {host} HTTP {e.code}: {body}")
        time.sleep(2.5 + attempt * 0.5)
    raise RuntimeError(f"monitor {action} {host} failed")


def run_host(host: str, cmd: str, timeout: int = 2400) -> tuple[int, str]:
    if host == LOCAL_HOST:
        p = subprocess.run(["bash", "-lc", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
        return p.returncode, p.stdout
    p = subprocess.run(
        ["ssh", "-S", SOCK28, "-o", "ControlMaster=no", "-o", "BatchMode=yes",
         "-o", "StrictHostKeyChecking=no", "-p", "36000", f"root@{host}", cmd],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout,
    )
    return p.returncode, p.stdout


def wait_free(host: str, timeout_s: int = 90) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        rc, out = run_host(host, "nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l", timeout=20)
        if rc == 0 and out.strip().isdigit() and int(out.strip()) == 0:
            return True
        time.sleep(3)
    return False


def train_one(host: str, which: str, port: int) -> str:
    stopped = False
    try:
        print(f"[T:{which}@{host}] Stopping GPU daemon...", flush=True)
        monitor_api("stop", host)
        stopped = True
        if not wait_free(host, 90):
            raise RuntimeError(f"GPUs on {host} still busy")
        run_host(host, f"mkdir -p {WORK}/out_v3", timeout=15)
        cmd = (
            f"HF_HUB_OFFLINE=1 NCCL_DEBUG=WARN OMP_NUM_THREADS=4 "
            f"{TORCHRUN} --nproc_per_node=8 --master_port={port} "
            f"{WORK}/train_h20_v3_aircraft.py "
            f"--mode teachers --teacher-which {which} "
            f"> {WORK}/out_v3/teacher_{which}.log 2>&1"
        )
        t0 = time.time()
        print(f"[T:{which}@{host}] Launching 8x H20 teacher training...", flush=True)
        rc, _ = run_host(host, cmd, timeout=2400)
        _, tail = run_host(host, f"tail -n 12 {WORK}/out_v3/teacher_{which}.log", timeout=20)
        print(f"[T:{which}@{host}] Finished rc={rc} in {time.time()-t0:.0f}s:\n{tail}", flush=True)
        if rc != 0:
            raise RuntimeError(f"Teacher {which}@{host} failed rc={rc}")
        return f"OK:{which}"
    finally:
        if stopped:
            try:
                monitor_api("start", host)
                print(f"[T:{which}@{host}] Restarted GPU daemon.", flush=True)
            except Exception as e:
                print(f"[!!] Restart daemon failed on {host}: {e}", flush=True)


def main() -> int:
    # Pull extra_aircraft from peer host -> local host first!
    rsh = f"ssh -S {SOCK28} -o ControlMaster=no -o BatchMode=yes -o StrictHostKeyChecking=no -p 36000"
    print(f"[*] Syncing FGVC-Aircraft 640px from {H28} -> {LOCAL_HOST}...", flush=True)
    subprocess.check_call([
        "rsync", "-az", "-e", rsh,
        f"root@{H28}:{WORK}/data/extra_aircraft.json",
        f"{WORK}/data/",
    ])
    subprocess.check_call([
        "rsync", "-az", "-e", rsh,
        f"root@{H28}:{WORK}/data/fgvc_aircraft_640/",
        f"{WORK}/data/fgvc_aircraft_640/",
    ])

    with ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(train_one, H28, "convnext", 29531)
        f2 = ex.submit(train_one, LOCAL_HOST, "swin", 29532)
        r1, r2 = f1.result(), f2.result()
    print(f"[+] Both teachers finished: {r1}, {r2}", flush=True)

    # Pull teacher_v3_convnext_l_s4.pt to local host so fleet launcher fans both out!
    subprocess.check_call([
        "rsync", "-az", "-e", rsh,
        f"root@{H28}:{WORK}/out_v3/teacher_v3_convnext_l_s4.pt",
        f"{WORK}/out_v3/",
    ])
    print(f"[+] Both teacher checkpoints ready in {WORK}/out_v3/!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

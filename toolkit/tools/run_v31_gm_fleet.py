#!/usr/bin/env python3
"""
run_v31_gm_fleet.py — Round-2 High-Capacity Grandmaster v3.1 (48x H20 GPUs across 6 nodes):
Upgrades Aircraft Specialist (4 contenders: stride-4 144x96, stride-4 128x80, stride-8 144x96,
and pure-COCO ablation) + Sky Air+Bird + Bird Pro with 96-106 KB SPD2X + 3x MBConv(64->128->64),
80% natural hard negatives, Smooth-Max + Top-32 OHEM, and unclamped bias calibration.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

FORBIDDEN = {h.strip() for h in os.environ.get("A7R4_FORBIDDEN_HOSTS", "").split(",") if h.strip()}
MON_LOCK = threading.Lock()
LOCAL_HOST = os.environ.get("A7R4_LOCAL_HOST", "node-1")
WORK = os.environ.get("A7R4_AI_WORKDIR", "a7r4_ai_train")
TORCHRUN = os.environ.get("A7R4_TORCHRUN", "torchrun")
TRAIN_SCRIPT = Path(__file__).resolve().with_name("train_h20_v3_aircraft.py")

PY_BY_HOST = {
    host: TORCHRUN
    for host in (
        "node-1", "node-2", "node-3", "node-4", "node-5", "node-6",
    )
}

EXPERIMENTS = [
    ("node-1", "v31_air_gm_144_s4",      "v3_air_gm_144x96",    "aircraft_pro_v3", "--epochs 65 --batch-per-gpu 32 --lr 3.0e-3 --fg-weight 2.0 --neg-ratio 0.80 --fgvc-ratio 0.25 --aux-weight 0.10 --mosaic-prob 0.28 --zoomout-prob 0.25 --paste-prob 0.22"),
    ("node-2",  "v31_air_gm_128_s4",      "v3_air_gm_128x80",    "aircraft_pro_v3", "--epochs 65 --batch-per-gpu 32 --lr 3.0e-3 --fg-weight 2.0 --neg-ratio 0.80 --fgvc-ratio 0.25 --aux-weight 0.10 --mosaic-prob 0.28 --zoomout-prob 0.25 --paste-prob 0.22"),
    ("node-3", "v31_air_gm_144_s8",      "v3_air_gm_s8_144x96", "aircraft_pro_v3", "--epochs 65 --batch-per-gpu 32 --lr 3.0e-3 --fg-weight 2.2 --neg-ratio 0.78 --fgvc-ratio 0.25 --aux-weight 0.10 --mosaic-prob 0.28 --zoomout-prob 0.25 --paste-prob 0.22"),
    ("node-4", "v31_air_gm_144_s4_coco", "v3_air_gm_144x96",    "aircraft_pro_v3", "--epochs 65 --batch-per-gpu 32 --lr 3.0e-3 --fg-weight 2.0 --neg-ratio 0.80 --fgvc-ratio 0.00 --aux-weight 0.10 --mosaic-prob 0.28 --zoomout-prob 0.25 --paste-prob 0.22"),
    ("node-5", "v31_sky_air_bird_144",   "v3_air_gm_144x96",    "air_bird_sky_v3", "--epochs 65 --batch-per-gpu 32 --lr 3.0e-3 --fg-weight 2.4 --neg-ratio 0.72 --fgvc-ratio 0.20 --aux-weight 0.08 --mosaic-prob 0.28 --zoomout-prob 0.25 --paste-prob 0.22"),
    ("node-6", "v31_bird_pro_144",       "v3_air_gm_144x96",    "bird_pro_v3",     "--epochs 65 --batch-per-gpu 32 --lr 3.0e-3 --fg-weight 2.2 --neg-ratio 0.80 --fgvc-ratio 0.00 --aux-weight 0.10 --mosaic-prob 0.28 --zoomout-prob 0.25 --paste-prob 0.22"),
]


def ssh_args_for(host: str) -> list[str]:
    sock = os.path.join(tempfile.gettempdir(), f"taiji-monitor-{host.replace('.', '-')}.sock")
    base = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-p", "36000"]
    if os.path.exists(sock):
        base += ["-S", sock, "-o", "ControlMaster=no"]
    return base


def run_remote(host: str, cmd: str, timeout: int = 5400) -> tuple[int, str]:
    if host == LOCAL_HOST:
        p = subprocess.run(["bash", "-lc", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
        return p.returncode, p.stdout
    p = subprocess.run(ssh_args_for(host) + [f"root@{host}", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    return p.returncode, p.stdout


def monitor_api(action: str, host: str | None = None, retries: int = 12) -> dict:
    assert host is None or host not in FORBIDDEN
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


def wait_gpus_free(host: str, timeout_s: int = 90) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        rc, out = run_remote(host, "nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l", timeout=20)
        if rc == 0 and out.strip().isdigit() and int(out.strip()) == 0:
            return True
        time.sleep(3)
    return False


def run_one_exp(item):
    host, exp_name, arch, task, extra_args = item
    t0 = time.time()
    stopped = False
    try:
        if host != LOCAL_HOST:
            rsh = " ".join(ssh_args_for(host))
            subprocess.check_call(["rsync", "-az", "-e", rsh, str(TRAIN_SCRIPT), f"root@{host}:{WORK}/"])
        monitor_api("stop", host)
        stopped = True
        if not wait_gpus_free(host, 90):
            raise RuntimeError(f"GPUs on {host} still busy")
        tr = PY_BY_HOST[host]
        port = 29700 + (abs(hash(exp_name)) % 200)
        cmd = (
            f"HF_HUB_OFFLINE=1 NCCL_DEBUG=WARN OMP_NUM_THREADS=4 "
            f"{tr} --nproc_per_node=8 --master_port={port} "
            f"{str(TRAIN_SCRIPT) if host == LOCAL_HOST else f'{WORK}/train_h20_v3_aircraft.py'} "
            f"--mode student --exp-name {exp_name} --arch {arch} --task {task} {extra_args} "
            f"> {WORK}/exp_v3/{exp_name}.log 2>&1"
        )
        print(f"[{exp_name}@{host}] Launching 8x H20 ({arch}, {task})...", flush=True)
        rc, _ = run_remote(host, cmd, timeout=5400)
        if rc != 0:
            _, tail = run_remote(host, f"tail -n 30 {WORK}/exp_v3/{exp_name}.log", timeout=20)
            raise RuntimeError(f"rc={rc}:\n{tail}")
        if host != LOCAL_HOST:
            rsh = " ".join(ssh_args_for(host))
            subprocess.check_call(["rsync", "-az", "-e", rsh, f"root@{host}:{WORK}/exp_v3/{exp_name}/", f"{WORK}/exp_v3/{exp_name}/"])
        with open(f"{WORK}/exp_v3/{exp_name}/summary.json") as f:
            summ = json.load(f)
        print(f"[+] DONE {exp_name}@{host} ({time.time()-t0:.0f}s): F1={summ['val_qat_f1_58']} P={summ['val_qat_p_58']} R={summ['val_qat_r_58']} "
              f"FP58={summ['val_qat_fp_58']} S/M/L={summ['small_r_58']}/{summ['med_r_58']}/{summ['large_r_58']} "
              f"SAHI_F1={summ['sahi_f1']}(S={summ['sahi_small_r']}) LV={summ['lv_indoor_max_fg']}", flush=True)
        return {"ok": True, "host": host, "exp": exp_name, "summary": summ}
    except Exception as e:
        print(f"[!] FAIL {exp_name}@{host}: {e}", flush=True)
        return {"ok": False, "host": host, "exp": exp_name, "error": str(e)}
    finally:
        if stopped:
            try:
                monitor_api("start", host)
                print(f"[{exp_name}@{host}] Restarted GPU daemon cleanly.", flush=True)
            except Exception as e2:
                print(f"[!!] Restart daemon failed on {host}: {e2}", flush=True)


def main() -> int:
    os.makedirs(f"{WORK}/exp_v3", exist_ok=True)
    print(f"[*] Launching {len(EXPERIMENTS)} v3.1 Grandmaster experiments (48x H20 GPUs)...", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=len(EXPERIMENTS)) as ex:
        for f in as_completed([ex.submit(run_one_exp, j) for j in EXPERIMENTS]):
            results.append(f.result())
    time.sleep(8)
    st = monitor_api("status")
    used = {j[0] for j in EXPERIMENTS}
    print("\n=== FINAL GPU DAEMON VERIFICATION (ROUND 2) ===", flush=True)
    for s in st.get("servers", []):
        if s["host"] in used:
            w = s.get("watcher", {})
            print(f"  {s['host']:16s} running={w.get('running')} train_pids={w.get('train_pids')}", flush=True)
    with open(f"{WORK}/exp_v3/fleet_results_r2.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

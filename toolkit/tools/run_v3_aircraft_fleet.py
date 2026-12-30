#!/usr/bin/env python3
"""
run_v3_aircraft_fleet.py — Orchestrate 10-node (80x H20 GPU) v3 Small-Object
Aircraft Specialist Tournament on the H20 cluster (configure host aliases via
env), with strictly serialized /monitor/api/{stop,start} (MON_LOCK + retry-on-409)
and guaranteed GPU daemon restoration & verification.

Hosts listed in A7R4_FORBIDDEN_HOSTS (comma-separated) are never touched.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

FORBIDDEN = {h.strip() for h in os.environ.get("A7R4_FORBIDDEN_HOSTS", "").split(",") if h.strip()}
MON_LOCK = threading.Lock()
LOCAL_HOST = os.environ.get("A7R4_LOCAL_HOST", "node-3")
WORK = os.environ.get("A7R4_AI_WORKDIR", "a7r4_ai_train")
TORCHRUN = os.environ.get("A7R4_TORCHRUN", "torchrun")

PY_BY_HOST = {
    host: TORCHRUN
    for host in (
        "node-1", "node-2", "node-3", "node-4", "node-5",
        "node-6", "node-7", "node-8", "node-9", "node-10",
    )
}

EXPERIMENTS = [
    # 4 Aircraft Specialist v3 contenders (pick #1 for built-in default + fast variant for SD)
    ("node-3", "v3_e1_air_p2p3p4_144",   "v3_spd_p2p3p4_144x96",      "aircraft_pro_v3",   "--epochs 70 --batch-per-gpu 32 --lr 3.2e-3 --fg-weight 3.8 --neg-ratio 0.62 --aux-weight 0.12 --mosaic-prob 0.30 --zoomout-prob 0.25 --paste-prob 0.22"),
    ("node-4",  "v3_e2_air_p2p3p4_144w",  "v3_spd_p2p3p4_144x96_wide", "aircraft_pro_v3",   "--epochs 70 --batch-per-gpu 32 --lr 3.0e-3 --fg-weight 3.8 --neg-ratio 0.62 --aux-weight 0.12 --mosaic-prob 0.32 --zoomout-prob 0.28 --paste-prob 0.22"),
    ("node-5", "v3_e3_air_spdfpn_144",   "v3_spd_fpn_144x96",         "aircraft_pro_v3",   "--epochs 70 --batch-per-gpu 32 --lr 3.2e-3 --fg-weight 3.8 --neg-ratio 0.62 --aux-weight 0.12 --mosaic-prob 0.30 --zoomout-prob 0.25 --paste-prob 0.22"),
    ("node-6", "v3_e4_air_p2p3p4_128",   "v3_spd_p2p3p4_128x80",      "aircraft_pro_v3",   "--epochs 70 --batch-per-gpu 32 --lr 3.2e-3 --fg-weight 3.8 --neg-ratio 0.62 --aux-weight 0.12 --mosaic-prob 0.32 --zoomout-prob 0.28 --paste-prob 0.22"),
    # 6 Diverse Photographer v3 Models for SD card (/AI_MODELS/)
    ("node-7", "v3_e5_sky_air_bird_144", "v3_spd_p2p3p4_144x96",      "air_bird_sky_v3",   "--epochs 70 --batch-per-gpu 32 --lr 3.2e-3 --fg-weight 4.0 --neg-ratio 0.56 --aux-weight 0.10 --mosaic-prob 0.30 --zoomout-prob 0.25 --paste-prob 0.22"),
    ("node-8", "v3_e6_bird_pro_144",     "v3_spd_p2p3p4_144x96",      "bird_pro_v3",       "--epochs 70 --batch-per-gpu 32 --lr 3.2e-3 --fg-weight 4.0 --neg-ratio 0.62 --aux-weight 0.12 --mosaic-prob 0.30 --zoomout-prob 0.25 --paste-prob 0.22"),
    ("node-9", "v3_e7_bcp_univ_144",     "v3_spd_p2p3p4_144x96",      "bird_car_plane_v3", "--epochs 70 --batch-per-gpu 32 --lr 3.2e-3 --fg-weight 4.2 --neg-ratio 0.46 --aux-weight 0.0 --mosaic-prob 0.28 --zoomout-prob 0.22 --paste-prob 0.20"),
    ("node-10", "v3_e8_wildlife_pets_144","v3_spd_p2p3p4_144x96",      "wildlife_pets_v3",  "--epochs 70 --batch-per-gpu 32 --lr 3.2e-3 --fg-weight 4.2 --neg-ratio 0.44 --aux-weight 0.0 --mosaic-prob 0.28 --zoomout-prob 0.22 --paste-prob 0.20"),
    ("node-2",  "v3_e9_motorsport_144",   "v3_spd_p2p3p4_144x96",      "motorsport_v3",     "--epochs 70 --batch-per-gpu 32 --lr 3.2e-3 --fg-weight 4.2 --neg-ratio 0.44 --aux-weight 0.0 --mosaic-prob 0.28 --zoomout-prob 0.22 --paste-prob 0.20"),
    ("node-1",   "v3_e10_sports_act_144",  "v3_spd_p2p3p4_144x96",      "sports_action_v3",  "--epochs 70 --batch-per-gpu 32 --lr 3.2e-3 --fg-weight 4.2 --neg-ratio 0.38 --aux-weight 0.0 --mosaic-prob 0.28 --zoomout-prob 0.22 --paste-prob 0.18"),
]


def sock_for(host: str) -> str:
    return os.path.join(tempfile.gettempdir(), f"taiji-monitor-{host.replace('.', '-')}.sock")


def ssh_args_for(host: str) -> list[str]:
    sock = sock_for(host)
    base = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-p", "36000"]
    if os.path.exists(sock):
        base += ["-S", sock, "-o", "ControlMaster=no"]
    return base


def run_remote(host: str, cmd: str, timeout: int = 3600) -> tuple[int, str]:
    if host == LOCAL_HOST:
        p = subprocess.run(["bash", "-lc", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
        return p.returncode, p.stdout
    ssh_cmd = ssh_args_for(host) + [f"root@{host}", cmd]
    p = subprocess.run(ssh_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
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
    raise RuntimeError(f"monitor {action} {host} exhausted retries")


def wait_gpus_free(host: str, timeout_s: int = 90) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        rc, out = run_remote(host, "nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l", timeout=20)
        if rc == 0 and out.strip().isdigit() and int(out.strip()) == 0:
            return True
        time.sleep(3)
    return False


def sync_to_host(host: str) -> None:
    if host == LOCAL_HOST:
        return
    rsh = " ".join(ssh_args_for(host))
    run_remote(host, f"mkdir -p {WORK}/out_v3 {WORK}/exp_v3 {WORK}/data", timeout=20)
    subprocess.check_call([
        "rsync", "-az", "-e", rsh,
        f"{WORK}/train_h20_v3_aircraft.py",
        f"root@{host}:{WORK}/",
    ])
    subprocess.check_call([
        "rsync", "-az", "-e", rsh,
        f"{WORK}/out_v3/",
        f"root@{host}:{WORK}/out_v3/",
    ])
    if os.path.isfile(f"{WORK}/data/extra_aircraft.json"):
        subprocess.check_call([
            "rsync", "-az", "-e", rsh,
            f"{WORK}/data/extra_aircraft.json",
            f"root@{host}:{WORK}/data/",
        ])
    if os.path.isdir(f"{WORK}/data/fgvc_aircraft_640"):
        subprocess.check_call([
            "rsync", "-az", "-e", rsh,
            f"{WORK}/data/fgvc_aircraft_640/",
            f"root@{host}:{WORK}/data/fgvc_aircraft_640/",
        ])


def run_one_exp(item: tuple[str, str, str, str, str]) -> dict:
    host, exp_name, arch, task, extra_args = item
    assert host not in FORBIDDEN
    t0 = time.time()
    stopped = False
    try:
        print(f"[{exp_name}@{host}] Syncing script/teachers/extra_aircraft...", flush=True)
        sync_to_host(host)

        print(f"[{exp_name}@{host}] Stopping GPU daemon via monitor API...", flush=True)
        monitor_api("stop", host)
        stopped = True
        if not wait_gpus_free(host, timeout_s=90):
            raise RuntimeError(f"GPUs on {host} did not become free!")

        tr = PY_BY_HOST[host]
        port = 29600 + (abs(hash(exp_name)) % 200)
        cmd = (
            f"HF_HUB_OFFLINE=1 NCCL_DEBUG=WARN OMP_NUM_THREADS=4 "
            f"{tr} --nproc_per_node=8 --master_port={port} "
            f"{WORK}/train_h20_v3_aircraft.py "
            f"--mode student --exp-name {exp_name} --arch {arch} --task {task} {extra_args} "
            f"> {WORK}/exp_v3/{exp_name}.log 2>&1"
        )
        print(f"[{exp_name}@{host}] Launching 8x H20 training ({arch}, {task})...", flush=True)
        rc, out = run_remote(host, cmd, timeout=5400)
        if rc != 0:
            _, tail = run_remote(host, f"tail -n 30 {WORK}/exp_v3/{exp_name}.log", timeout=20)
            raise RuntimeError(f"train rc={rc}:\n{tail}")

        # Pull back results to LOCAL_HOST
        if host != LOCAL_HOST:
            rsh = " ".join(ssh_args_for(host))
            subprocess.check_call([
                "rsync", "-az", "-e", rsh,
                f"root@{host}:{WORK}/exp_v3/{exp_name}/",
                f"{WORK}/exp_v3/{exp_name}/",
            ])
        summary_p = f"{WORK}/exp_v3/{exp_name}/summary.json"
        with open(summary_p) as f:
            summ = json.load(f)
        print(f"[+] DONE {exp_name}@{host} ({time.time()-t0:.0f}s): F1={summ['val_qat_f1_58']} "
              f"S={summ['small_r_58']} M={summ['med_r_58']} L={summ['large_r_58']} "
              f"SAHI_F1={summ['sahi_f1']}(S={summ['sahi_small_r']}) FP58={summ['val_qat_fp_58']} LV={summ['lv_indoor_max_fg']}",
              flush=True)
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
                print(f"[!!] ERROR restarting daemon on {host}: {e2}", flush=True)


def main() -> int:
    # Check active 8-GPU hosts via monitor API
    st = monitor_api("status")
    avail = {s["host"] for s in st.get("servers", [])
             if len(s.get("gpus", [])) >= 8 and s["host"] not in FORBIDDEN}
    jobs = [e for e in EXPERIMENTS if e[0] in avail]
    print(f"[*] Launching {len(jobs)} experiments across {len(jobs)*8}x H20 GPUs: {[j[1] for j in jobs]}", flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = [ex.submit(run_one_exp, j) for j in jobs]
        for f in as_completed(futs):
            results.append(f.result())

    # Final verification of ALL GPU daemons!
    time.sleep(8)
    st_final = monitor_api("status")
    used_hosts = {j[0] for j in jobs}
    print("\n=== FINAL GPU DAEMON VERIFICATION ===", flush=True)
    for s in st_final.get("servers", []):
        if s["host"] in used_hosts:
            w = s.get("watcher", {})
            print(f"  {s['host']:16s} running={w.get('running')} train_pids={w.get('train_pids')}", flush=True)

    with open(f"{WORK}/exp_v3/fleet_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

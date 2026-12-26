#!/usr/bin/env python3
"""Self-contained Kaggle GPU kernel script: llama-server + auth-protected cloudflared tunnel.

Rendered by `kaggle-gpu start` / `external-gpu start kaggle-t4` with concrete config constants.
No Bionic, no LM Studio, no LM Link.
"""

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

MODEL_REPO = "__MODEL_REPO__"
MODEL_QUANT = "__MODEL_QUANT__"
MODEL_ALIAS = "__MODEL_ALIAS__"
CONTEXT_LENGTH = int("__CONTEXT_LENGTH__")
KV_CACHE_TYPE = "__KV_CACHE_TYPE__"
REMOTE_PORT = int("__REMOTE_PORT__")
API_KEY = "__API_KEY__"
MAX_RUNTIME_MIN = int("__MAX_RUNTIME_MIN__")
IDLE_STOP_MIN = int("__IDLE_STOP_MIN__")

WORK_DIR = "/kaggle/working/external-gpu"
MODEL_DIR = os.path.join("/tmp/external-gpu/models", MODEL_REPO.replace("/", "__"))
LLAMA_BIN_DIR = "/tmp/external-gpu/llama-bin"
LOG_FILE = os.path.join(WORK_DIR, "llama-server.log")
TUNNEL_LOG = os.path.join(WORK_DIR, "cloudflared.log")
CLOUDFLARED_BIN = "/tmp/external-gpu/cloudflared"


def check_gpu() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    lines = [l for l in out.splitlines() if l.strip()]
    print(f"GPU(s) [{len(lines)}]: {out}", flush=True)
    return len(lines)


def install_llama_server() -> tuple[str, dict]:
    os.makedirs(LLAMA_BIN_DIR, exist_ok=True)
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
        headers={"User-Agent": "external-gpu-kaggle"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        releases = json.loads(resp.read().decode("utf-8"))

    llama_asset = None
    cudart_asset = None
    for rel in releases:
        assets = rel.get("assets", [])
        for preferred in ("ubuntu-cuda-12.8-x64.tar.gz", "ubuntu-cuda-"):
            cand = next(
                (
                    a
                    for a in assets
                    if a.get("name", "").startswith("llama-")
                    and preferred in a.get("name", "")
                    and "x64" in a.get("name", "")
                    and a.get("name", "").endswith(".tar.gz")
                ),
                None,
            )
            if cand:
                llama_asset = cand
                tag_suffix = cand["name"].split("bin-", 1)[-1]
                cudart_asset = next(
                    (
                        a
                        for a in assets
                        if a.get("name", "").startswith("cudart-llama-")
                        and tag_suffix in a.get("name", "")
                    ),
                    None,
                )
                break
        if llama_asset:
            break

    if not llama_asset:
        raise RuntimeError("Could not find prebuilt Ubuntu CUDA llama.cpp tarball.")

    for asset in [a for a in (llama_asset, cudart_asset) if a]:
        archive = os.path.join(LLAMA_BIN_DIR, asset["name"])
        print(f"Downloading {asset['name']}...", flush=True)
        urllib.request.urlretrieve(asset["browser_download_url"], archive)
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(LLAMA_BIN_DIR)

    found = glob.glob(os.path.join(LLAMA_BIN_DIR, "**", "llama-server"), recursive=True)
    if not found:
        raise RuntimeError("llama-server binary not found after extraction.")
    llama_bin = found[0]
    os.chmod(llama_bin, 0o755)

    lib_dirs = {os.path.dirname(llama_bin)}
    for so in glob.glob(os.path.join(LLAMA_BIN_DIR, "**", "*.so*"), recursive=True):
        lib_dirs.add(os.path.dirname(so))
    for sys_dir in ("/usr/lib64-nvidia", "/usr/local/cuda/lib64"):
        if os.path.isdir(sys_dir):
            lib_dirs.add(sys_dir)
    env = os.environ.copy()
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs) + ([existing_ld] if existing_ld else []))

    dev_check = subprocess.run([llama_bin, "--list-devices"], capture_output=True, text=True, env=env)
    dev_out = (dev_check.stdout + dev_check.stderr).strip()
    print(f"Devices: {dev_out}", flush=True)
    if "CUDA" not in dev_out.upper() and "NVIDIA" not in dev_out.upper() and "TESLA" not in dev_out.upper():
        raise RuntimeError(f"No CUDA device visible to llama-server:\n{dev_out}")
    return llama_bin, env


def download_model() -> str:
    os.makedirs(MODEL_DIR, exist_ok=True)
    free_gb = shutil.disk_usage(MODEL_DIR).free / (1024**3)
    print(f"Free disk at {MODEL_DIR}: {free_gb:.1f} GB", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
    from huggingface_hub import hf_hub_download, list_repo_files

    files = list_repo_files(MODEL_REPO)
    matches = sorted(
        f
        for f in files
        if "/" not in f
        and not os.path.basename(f).lower().startswith("mmproj")
        and MODEL_QUANT.lower() in f.lower()
        and f.endswith(".gguf")
    )
    if not matches:
        raise RuntimeError(f"No top-level GGUF matching '{MODEL_QUANT}' in {MODEL_REPO}")
    single = [f for f in matches if "-of-" not in f]
    shards = [single[0]] if single else matches
    print(f"Downloading {len(shards)} shard(s): {shards}", flush=True)
    paths = []
    for shard in shards:
        p = hf_hub_download(repo_id=MODEL_REPO, filename=shard, local_dir=MODEL_DIR)
        print(f"Saved: {p} ({os.path.getsize(p)/(1024**3):.2f} GB)", flush=True)
        paths.append(p)
    return paths[0]


def install_cloudflared() -> str:
    if os.path.exists(CLOUDFLARED_BIN):
        return CLOUDFLARED_BIN
    os.makedirs(os.path.dirname(CLOUDFLARED_BIN), exist_ok=True)
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    print("Downloading cloudflared...", flush=True)
    urllib.request.urlretrieve(url, CLOUDFLARED_BIN)
    os.chmod(CLOUDFLARED_BIN, 0o755)
    return CLOUDFLARED_BIN


def start_llama(llama_bin: str, model_path: str, env: dict, gpu_count: int = 1) -> subprocess.Popen:
    cmd = [
        llama_bin,
        "-m", model_path,
        "--alias", MODEL_ALIAS,
        "--host", "127.0.0.1",
        "--port", str(REMOTE_PORT),
        "-c", str(CONTEXT_LENGTH),
        "-ngl", "999",
        "--parallel", "1",
        "--jinja",
        "-fa", "on",
        "-ctk", KV_CACHE_TYPE,
        "-ctv", KV_CACHE_TYPE,
        "--api-key", API_KEY,
        "--metrics",
    ]
    if gpu_count >= 2:
        # Spread layers evenly across all GPUs (e.g. Kaggle T4x2) instead of overloading CUDA0.
        split = ",".join(["1"] * gpu_count)
        cmd.extend(["--split-mode", "layer", "--tensor-split", split])
        print(f"Multi-GPU detected ({gpu_count} GPUs): --split-mode layer --tensor-split {split}", flush=True)
    print(f"Starting llama-server on 127.0.0.1:{REMOTE_PORT} alias={MODEL_ALIAS} ctx={CONTEXT_LENGTH}", flush=True)
    log_f = open(LOG_FILE, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    health_url = f"http://127.0.0.1:{REMOTE_PORT}/health"
    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{open(LOG_FILE).read()[-2000:]}")
        try:
            with urllib.request.urlopen(health_url, timeout=3) as r:
                if r.status == 200:
                    print("llama-server healthy!", flush=True)
                    return proc
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"Timed out waiting for llama-server /health:\n{open(LOG_FILE).read()[-2000:]}")


def start_tunnel(cf_bin: str) -> tuple[subprocess.Popen, str]:
    cmd = [cf_bin, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{REMOTE_PORT}"]
    log_f = open(TUNNEL_LOG, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    deadline = time.time() + 60
    url_re = re.compile(r"(https://[a-z0-9-]+\.trycloudflare\.com)")
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"cloudflared exited early:\n{open(TUNNEL_LOG).read()[-1500:]}")
        txt = open(TUNNEL_LOG).read()
        m = url_re.search(txt)
        if m:
            base_url = f"{m.group(1)}/v1"
            print(f"EXTERNAL_GPU_URL={base_url}", flush=True)
            print(f"EXTERNAL_GPU_MODEL={MODEL_ALIAS}", flush=True)
            return proc, base_url
        time.sleep(1)
    raise RuntimeError(f"Timed out waiting for trycloudflare URL:\n{open(TUNNEL_LOG).read()[-1500:]}")


def main() -> None:
    os.makedirs(WORK_DIR, exist_ok=True)
    gpu_count = check_gpu()
    llama_bin, env = install_llama_server()
    model_path = download_model()
    cf_bin = install_cloudflared()
    llama_proc = start_llama(llama_bin, model_path, env, gpu_count=gpu_count)
    cf_proc, base_url = start_tunnel(cf_bin)
    print(
        f"READY: serving {MODEL_ALIAS} at {base_url} "
        f"(idle_stop={IDLE_STOP_MIN}m, max_runtime={MAX_RUNTIME_MIN}m)",
        flush=True,
    )

    end_time = time.time() + MAX_RUNTIME_MIN * 60
    idle_limit_sec = IDLE_STOP_MIN * 60
    idle_sec = 0
    tick = 0
    try:
        while time.time() < end_time:
            if llama_proc.poll() is not None:
                print(f"llama-server exited ({llama_proc.returncode}); stopping.", flush=True)
                break
            if cf_proc.poll() is not None:
                print("cloudflared exited; stopping.", flush=True)
                break
            time.sleep(60)
            tick += 1

            # Check local /slots to auto-stop after IDLE_STOP_MIN minutes idle.
            if IDLE_STOP_MIN > 0:
                busy = False
                try:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{REMOTE_PORT}/slots",
                        headers={"Authorization": f"Bearer {API_KEY}"},
                    )
                    with urllib.request.urlopen(req, timeout=5) as r:
                        slots = json.loads(r.read().decode("utf-8"))
                    if isinstance(slots, list):
                        busy = any(s.get("is_processing") is True for s in slots)
                except Exception:
                    busy = False

                if busy:
                    idle_sec = 0
                    print(f"ACTIVE: min={tick} (reset idle timer)", flush=True)
                else:
                    idle_sec += 60
                    if idle_sec >= idle_limit_sec:
                        print(
                            f"IDLE_STOP: no active requests for {IDLE_STOP_MIN}m; shutting down cleanly.",
                            flush=True,
                        )
                        break
                    if tick % 5 == 0:
                        print(
                            f"HEARTBEAT: min={tick} idle={idle_sec}s/{idle_limit_sec}s url={base_url}",
                            flush=True,
                        )
            elif tick % 5 == 0:
                print(f"HEARTBEAT: min={tick} url={base_url}", flush=True)
    finally:
        for p in (cf_proc, llama_proc):
            if p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    main()

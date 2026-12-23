#!/usr/bin/env python3
"""Bootstrap and run llama-server (OpenAI-compatible) on a remote Colab VM.

No LM Studio, no Bionic, no LM Link, no public tunnels.
Intended to run on the Colab VM via `colab exec -s <session> -f remote_serve.py`.
Listens strictly on 127.0.0.1:<REMOTE_PORT> for private SSH port forwarding.
"""

import glob
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

MODEL_REPO = os.environ.get(
    "MODEL_REPO", "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF"
)
MODEL_QUANT = os.environ.get("MODEL_QUANT", "UD-Q3_K_XL")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "qwen4-35b-a3b-uncensored-heretic-v3")
CONTEXT_LENGTH = int(os.environ.get("CONTEXT_LENGTH", "65536"))
REMOTE_PORT = int(os.environ.get("REMOTE_PORT", "8080"))
MIN_FREE_VRAM_GB = float(os.environ.get("MIN_FREE_VRAM_GB", "12.0"))
PARALLEL = int(os.environ.get("PARALLEL", "1"))

WORK_DIR = "/content/gpu-llm"
MODEL_DIR = os.path.join(WORK_DIR, "models", MODEL_REPO.replace("/", "__"))
LOG_FILE = os.path.join(WORK_DIR, "llama-server.log")
PID_FILE = os.path.join(WORK_DIR, "llama-server.pid")
LLAMA_BIN_DIR = os.path.join(WORK_DIR, "llama-bin")


def check_gpu() -> None:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    name, total_mib, free_mib = [x.strip() for x in out.splitlines()[0].split(",")]
    total_gb = float(total_mib) / 1024.0
    free_gb = float(free_mib) / 1024.0
    print(f"GPU: {name} | Total: {total_gb:.2f} GB | Free: {free_gb:.2f} GB", flush=True)
    if free_gb < MIN_FREE_VRAM_GB:
        raise RuntimeError(
            f"Only {free_gb:.2f} GB free VRAM (need >= {MIN_FREE_VRAM_GB:.1f} GB)."
        )


def ensure_llama_server() -> str:
    existing = shutil.which("llama-server")
    if existing:
        print(f"Found llama-server: {existing}", flush=True)
        return existing

    cached = glob.glob(os.path.join(LLAMA_BIN_DIR, "**", "llama-server"), recursive=True)
    if cached:
        os.chmod(cached[0], 0o755)
        print(f"Found cached llama-server: {cached[0]}", flush=True)
        return cached[0]

    os.makedirs(LLAMA_BIN_DIR, exist_ok=True)
    print("Installing llama-server (trying prebuilt binary, then cmake build)...", flush=True)

    # Try prebuilt Ubuntu x64 CUDA binary via GitHub API, fallback to compiling CUDA target.
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest",
            headers={"User-Agent": "gpu-llm-bootstrap"},
        )
        import json

        with urllib.request.urlopen(req, timeout=20) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
        asset = None
        for a in rel.get("assets", []):
            n = a.get("name", "").lower()
            if "ubuntu" in n and "x64" in n and ("cuda" in n) and n.endswith((".tar.gz", ".zip")):
                asset = a
                break
        if asset:
            url = asset["browser_download_url"]
            archive = os.path.join(LLAMA_BIN_DIR, asset["name"])
            print(f"Downloading {asset['name']}...", flush=True)
            urllib.request.urlretrieve(url, archive)
            if archive.endswith(".tar.gz"):
                with tarfile.open(archive, "r:gz") as tf:
                    tf.extractall(LLAMA_BIN_DIR)
            else:
                subprocess.run(["unzip", "-q", "-o", archive, "-d", LLAMA_BIN_DIR], check=True)
            found = glob.glob(os.path.join(LLAMA_BIN_DIR, "**", "llama-server"), recursive=True)
            if found:
                os.chmod(found[0], 0o755)
                print(f"Installed prebuilt llama-server: {found[0]}", flush=True)
                return found[0]
    except Exception as e:
        print(f"Prebuilt download failed ({e}); falling back to cmake CUDA build.", flush=True)

    src_dir = os.path.join(WORK_DIR, "llama.cpp")
    if not os.path.isdir(src_dir):
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", src_dir],
            check=True,
        )
    build_dir = os.path.join(src_dir, "build")
    subprocess.run(
        [
            "cmake",
            "-B",
            build_dir,
            "-S",
            src_dir,
            "-DGGML_CUDA=ON",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
        ],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", build_dir, "--target", "llama-server", "-j"],
        check=True,
    )
    built = os.path.join(build_dir, "bin", "llama-server")
    if not os.path.exists(built):
        raise RuntimeError(f"llama-server binary not found at {built}")
    print(f"Built llama-server: {built}", flush=True)
    return built


def download_model() -> str:
    os.makedirs(MODEL_DIR, exist_ok=True)
    free_gb = shutil.disk_usage(MODEL_DIR).free / (1024**3)
    print(f"Free disk at {MODEL_DIR}: {free_gb:.1f} GB", flush=True)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
    from huggingface_hub import hf_hub_download, list_repo_files

    files = list_repo_files(MODEL_REPO)
    # Top-level only to avoid pulling duplicate subdirectories like v2/
    shards = sorted(
        f for f in files if "/" not in f and MODEL_QUANT.lower() in f.lower() and f.endswith(".gguf")
    )
    if not shards:
        raise RuntimeError(f"No top-level GGUF matching '{MODEL_QUANT}' in {MODEL_REPO}")
    print(f"Downloading {len(shards)} shard(s): {shards}", flush=True)

    paths = []
    for shard in shards:
        target = os.path.join(MODEL_DIR, shard)
        if os.path.exists(target):
            print(f"Cached: {target} ({os.path.getsize(target)/(1024**3):.2f} GB)", flush=True)
            paths.append(target)
        else:
            p = hf_hub_download(repo_id=MODEL_REPO, filename=shard, local_dir=MODEL_DIR)
            print(f"Saved: {p} ({os.path.getsize(p)/(1024**3):.2f} GB)", flush=True)
            paths.append(p)
    return paths[0]


def start_server(llama_bin: str, model_path: str) -> None:
    # Stop any previous gpu-llm llama-server instance on this VM only.
    if os.path.exists(PID_FILE):
        try:
            old_pid = int(open(PID_FILE).read().strip())
            os.kill(old_pid, 15)
            time.sleep(1)
        except Exception:
            pass

    cmd = [
        llama_bin,
        "-m",
        model_path,
        "--alias",
        MODEL_ALIAS,
        "--host",
        "127.0.0.1",
        "--port",
        str(REMOTE_PORT),
        "-c",
        str(CONTEXT_LENGTH),
        "-ngl",
        "999",
        "--parallel",
        str(PARALLEL),
        "--metrics",
    ]
    print(f"Starting: {' '.join(cmd)}", flush=True)
    log_f = open(LOG_FILE, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    with open(PID_FILE, "w") as f:
        f.write(str(proc.pid))

    health_url = f"http://127.0.0.1:{REMOTE_PORT}/health"
    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = open(LOG_FILE).read()[-2000:]
            raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(health_url, timeout=3) as r:
                if r.status == 200:
                    print(f"READY: llama-server pid={proc.pid} on 127.0.0.1:{REMOTE_PORT} alias={MODEL_ALIAS}", flush=True)
                    return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"Timed out waiting for {health_url}. Log tail:\n{open(LOG_FILE).read()[-2000:]}")


def main() -> None:
    os.makedirs(WORK_DIR, exist_ok=True)
    check_gpu()
    llama_bin = ensure_llama_server()
    model_path = download_model()
    start_server(llama_bin, model_path)


if __name__ == "__main__":
    main()

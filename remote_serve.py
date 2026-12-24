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
CONTEXT_LENGTH = int(os.environ.get("CONTEXT_LENGTH", "98304"))
REMOTE_PORT = int(os.environ.get("REMOTE_PORT", "8089"))
MIN_FREE_VRAM_GB = float(os.environ.get("MIN_FREE_VRAM_GB", "12.0"))
PARALLEL = int(os.environ.get("PARALLEL", "1"))
KV_CACHE_TYPE = os.environ.get("KV_CACHE_TYPE", "q8_0")

WORK_DIR = "/content/external-gpu"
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

    # Query recent releases (releases/latest may only contain nightly-tag.txt with no binaries).
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
            headers={"User-Agent": "external-gpu-bootstrap"},
        )
        import json

        with urllib.request.urlopen(req, timeout=20) as resp:
            releases = json.loads(resp.read().decode("utf-8"))

        llama_asset = None
        cudart_asset = None
        for rel in releases:
            assets = rel.get("assets", [])
            # Prefer CUDA 12.8 x64 Ubuntu tarball (Colab default), fallback to any Ubuntu CUDA x64.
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

        if llama_asset:
            for asset in [a for a in (llama_asset, cudart_asset) if a]:
                archive = os.path.join(LLAMA_BIN_DIR, asset["name"])
                print(f"Downloading {asset['name']}...", flush=True)
                urllib.request.urlretrieve(asset["browser_download_url"], archive)
                with tarfile.open(archive, "r:gz") as tf:
                    tf.extractall(LLAMA_BIN_DIR)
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
    # Top-level only to avoid pulling duplicate subdirectories like v2/ or vision mmproj files.
    all_matches = sorted(
        f
        for f in files
        if "/" not in f
        and not os.path.basename(f).lower().startswith("mmproj")
        and MODEL_QUANT.lower() in f.lower()
        and f.endswith(".gguf")
    )
    if not all_matches:
        raise RuntimeError(f"No top-level GGUF matching '{MODEL_QUANT}' in {MODEL_REPO}")
    # If repo offers both a single-file GGUF and split shards, prefer the single file.
    single = [f for f in all_matches if "-00001-of-" not in f and "-of-" not in f]
    shards = [single[0]] if single else all_matches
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
    # Stop any previous external-gpu llama-server instance on this VM only.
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
        "--jinja",
        "-fa",
        "on",
        "-ctk",
        KV_CACHE_TYPE,
        "-ctv",
        KV_CACHE_TYPE,
        "--metrics",
    ]
    print(f"Starting: {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    # Include llama-server dir, any extracted cudart sibling dirs, and Colab's NVIDIA driver dir.
    lib_dirs = {os.path.dirname(llama_bin)}
    for so in glob.glob(os.path.join(LLAMA_BIN_DIR, "**", "*.so*"), recursive=True):
        lib_dirs.add(os.path.dirname(so))
    if os.path.isdir("/usr/lib64-nvidia"):
        lib_dirs.add("/usr/lib64-nvidia")
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(sorted(lib_dirs) + ([existing_ld] if existing_ld else []))
    print(f"LD_LIBRARY_PATH={env['LD_LIBRARY_PATH']}", flush=True)

    # Verify CUDA device is actually visible so we never silently fall back to CPU.
    dev_check = subprocess.run([llama_bin, "--list-devices"], capture_output=True, text=True, env=env)
    dev_out = (dev_check.stdout + dev_check.stderr).strip()
    print(f"Devices: {dev_out}", flush=True)
    if "CUDA" not in dev_out.upper() and "NVIDIA" not in dev_out.upper() and "TESLA" not in dev_out.upper():
        raise RuntimeError(f"No CUDA device visible to llama-server (refusing CPU fallback):\n{dev_out}")

    log_f = open(LOG_FILE, "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True, env=env)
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

# external-gpu

Standalone CLI for running OpenAI-compatible GGUF models on external GPUs (Google Colab paid `L4` / `A100`, free `T4` fallback, and optional Kaggle `T4`) over a **private SSH port-forward** — no LM Studio, no Bionic, no LM Link, and no public tunnels.

Provides intuitive provider commands backed by one single script:
- **`colab-gpu`** — Google Colab (`--paid`, `--free`, `--gpu L4|A100|T4`, `--model <key>`, `--wait`)
- **`kaggle-gpu`** — Kaggle (`--free`, `--gpu T4`, `--model <key>`)
- **`external-gpu`** — provider-agnostic entry point (`auto`, `status`, `stop`, `profiles`, `models`)

> **Status:** End-to-end verified on **Colab T4** (`llama-server` prebuilt CUDA binary, single-file GGUF download, private `colab ssh` tunnel, `/health`, idempotent `ensure`, `/v1/models`, `/v1/chat/completions`, and clean `stop`). `colab-l4` uses the exact same flow; L4 was temporarily HTTP 503 during testing.

## Why

- **Agent-friendly overnight lifecycle:** Any agent (`agy`, `pi`, OpenCode, Hermes, scripts) can call `external-gpu ensure auto` to start/reuse compute, `external-gpu status --json` to inspect state, `external-gpu health` for a quick exit-code check, and `external-gpu stop` to shut down when finished so compute units aren't wasted.
- **Automatic paid → free downgrade:** Walks `FALLBACK_CHAIN` (`colab-l4:qwen4,kaggle-t4:inkling-2-mini,colab-t4:qwen2.5-coder-7b` by default) — tries paid **Colab L4** (35B Qwen4), falls back to **free Kaggle T4×2** (Inkling 2 Mini, 30 GB total VRAM), and finally **Colab T4** (7B Qwen2.5-Coder).
- **Private transport:** Uses `colab ssh --proxy-mode` + OpenSSH `-L 127.0.0.1:1236:127.0.0.1:8089` (remote port `8089` avoids Colab's reserved `8080`). No desktop app, no pairing codes, no public URL.
- **Idle watchdog with hard-timeout keep-alive:** Polls `llama-server`'s `/slots` endpoint so active generation resets the idle timer, restarts dropped SSH tunnels, sends a `timeout 25`-bounded Colab kernel ping so Colab doesn't reclaim an active VM, and shuts down after `IDLE_STOP_MIN` minutes idle.

## Requirements

- Linux/macOS with `bash`, `ssh`, `curl`, `jq`, and an SSH public key (`~/.ssh/id_ed25519.pub`)
- Authenticated `colab` CLI (`uv tool install google-colab-cli && colab usage`) — `external-gpu` checks for it and prints install instructions if missing
- Optional (for future `kaggle-t4` support): `kaggle` CLI + `~/.kaggle/kaggle.json` + `KAGGLE_KERNEL_SLUG`

## Install

### Linux

```bash
git clone https://github.com/theAfricanQuant/external-gpu.git
cd external-gpu
./install.sh
```

### macOS

```bash
brew install jq
git clone https://github.com/theAfricanQuant/external-gpu.git
cd external-gpu
./install.sh
```

*(Everything heavy runs on the Linux Colab VM. `setsid` and `timeout` are already guarded in `external-gpu`.)*

### Windows

- **WSL2 (recommended):** Install Ubuntu via `wsl --install`, install `jq`, `curl`, `openssh-client`, and the **Linux** `colab` CLI (`uv tool install google-colab-cli && colab usage`) inside WSL, generate an SSH key (`ssh-keygen -t ed25519`), then run the Linux install steps above. Windows apps can reach `http://127.0.0.1:1236/v1` directly through WSL2 localhost forwarding.
- **PowerShell wrapper:** Use `.\external-gpu.ps1 ensure auto` to auto-detect WSL2 first and fall back to Git Bash if installed.
- **Git Bash (workaround, untested):** Install `jq` (`winget install jqlang.jq`) and the Windows `colab` CLI (`winget install astral-sh.uv && uv tool install google-colab-cli`), ensure `ssh` is on your `PATH`, and run `./external-gpu` from Git Bash. `setsid` is absent so background detachment/cleanup behaves less reliably than WSL2.
- **Native PowerShell/CMD:** Not supported directly (the CLI is Bash-based). Use `.\external-gpu.ps1` with WSL2 or Git Bash.

## Usage

```bash
# Intuitive provider commands
colab-gpu start --paid                    # Colab L4 (Qwen4 35B, 96k q8_0 KV)
colab-gpu start --paid --wait             # keep retrying every 30s until L4 allocates
colab-gpu start --gpu A100 --model qwen4  # explicit GPU + model
colab-gpu start --free                    # Colab T4 (Qwen2.5-Coder 7B)
kaggle-gpu start --free                   # Kaggle T4 (requires kaggle CLI + kernel slug)

# Provider-agnostic / auto fallback
external-gpu ensure auto                  # walks FALLBACK_CHAIN (L4 -> T4)
external-gpu status --json                # machine-readable status for agents
external-gpu stop                         # clean shutdown (tunnel + watchdog + session)

# List profiles and built-in model keys
external-gpu profiles
external-gpu models

# Export OpenAI-compatible env vars
eval "$(external-gpu env)"                # http://127.0.0.1:1236/v1, API key: local
```


## Profiles

| Profile | GPU | Default Model | Context |
|---|---|---|---|
| `colab-l4` (default) | Colab L4 (24 GB paid) | `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF` (`UD-Q3_K_XL`) | `98304` (`q8_0` KV) |
| `colab-a100` | Colab A100 (40/80 GB) | Same as `colab-l4` | `98304` (`q8_0` KV) |
| `colab-t4` | Colab T4 (15 GB free) | `Qwen/Qwen2.5-Coder-7B-Instruct-GGUF` (`Q4_K_M`) | `32768` |
| `kaggle-t4` | Kaggle T4 (free) | Same as `colab-t4` *(requires `kaggle` CLI + kernel slug)* | `32768` |
| `auto` | L4 if balance ≥ `5.0` | Falls back to `colab-t4` on low balance or L4 HTTP 503 | — |

Customize models, ports, thresholds, or idle timeout in `~/.config/external-gpu/config.env` (copied from `config.env.example`).

## Kaggle support (verified on T4×2)

`kaggle-gpu start --free` pushes a private Kaggle GPU kernel (`kaggle_serve.py`) that installs prebuilt CUDA `llama-server`, downloads your chosen GGUF model, and exposes it through an **auth-protected `cloudflared` quick tunnel** (per-session random bearer `--api-key`).

Setup:
```bash
uv tool install kaggle
kaggle auth login   # browser OAuth (no API key needed)
# If an older ~/.kaggle/kaggle.json shadows OAuth, rename it:
# mv ~/.kaggle/kaggle.json ~/.kaggle/kaggle.json.bak
kaggle-gpu start --free
```

- **Status:** Verified live on Kaggle **dual Tesla T4 (`2× 15 GB` VRAM, ~2.5 TB temp disk)** — unauthenticated requests return `HTTP 401`; authenticated OpenAI requests return normally.
- **Stop:** Auto-stops itself after `IDLE_STOP_MIN` minutes idle (default `20m`, polling local `/slots`). To cancel manually in Kaggle's UI: open `https://www.kaggle.com/code/<username>/external-gpu-serve` → **`⋮`** (top-right next to Download) → **View versions** → **`⋮`** on the running version → **Cancel**.
- **Phone verification:** Required by Kaggle to enable GPU + Internet inside kernels.

# external-gpu

Run OpenAI-compatible GGUF models on external GPUs — **Google Colab** (`L4` / `A100` / `T4`) and **Kaggle** (free dual `T4×2`, `30 GB` total VRAM) — without LM Studio, Bionic, or LM Link.

- **`colab-gpu`** — Google Colab (`--paid`, `--free`, `--gpu L4|A100|T4`, `--model <key>`, `--wait`) via a **private SSH port-forward**
- **`kaggle-gpu`** — Kaggle free `T4×2` (`--free`, `--model <key>`) via an **auth-protected `cloudflared` tunnel** (per-session bearer API key)
- **`external-gpu`** — provider-agnostic entry point (`ensure auto`, `status`, `health`, `stop`, `profiles`, `models`)

> **Status:** Verified end-to-end on **Colab L4** (`qwen4` 35B at `96k` `q8_0` KV), **Colab T4** (`qwen2.5-coder-7b`), and **Kaggle T4×2** (`qwen2.5-coder-7b` at `31 tok/s`, unauth returns `HTTP 401`).

## Quick Start

### 1. Install `uv` first

- **Linux / macOS / WSL2:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Windows (PowerShell):**
  ```powershell
  winget install astral-sh.uv
  ```

### 2. Install both CLIs with `uv`

```bash
uv tool install google-colab-cli
uv tool install kaggle
```

*(Also make sure `jq`, `curl`, and `ssh` are available — on Ubuntu/WSL2: `sudo apt install -y jq curl openssh-client`; on macOS: `brew install jq`.)*

### 3. Sign into Colab and/or Kaggle

```bash
# Google Colab (opens browser OAuth — pick the account with your Colab/Gemini subscription)
colab usage

# Kaggle (opens browser OAuth — no API key file needed)
kaggle auth login
# Note: if an older ~/.kaggle/kaggle.json shadows OAuth in Kaggle CLI v2+, rename it:
# mv ~/.kaggle/kaggle.json ~/.kaggle/kaggle.json.bak
```

*(For Colab SSH tunneling, make sure `~/.ssh/id_ed25519.pub` exists; if not, run `ssh-keygen -t ed25519`. For Kaggle GPU + Internet, enable **phone verification** in your Kaggle account settings.)*

### 4. Clone and install `external-gpu`

```bash
git clone https://github.com/theAfricanQuant/external-gpu.git
cd external-gpu
./install.sh
```

On **Windows**:
- **WSL2 (recommended):** run steps 1–4 inside Ubuntu WSL2. Windows apps can reach `http://127.0.0.1:1236/v1` via localhost forwarding.
- **PowerShell wrapper:** `.\external-gpu.ps1 ensure auto` auto-detects WSL2 first and falls back to Git Bash.

### 5. Run it

```bash
external-gpu ensure auto
```

## Smart auth & fallback notices (`auto`)

`external-gpu ensure auto` automatically checks which providers are signed in and walks **`FALLBACK_CHAIN`**:

`colab-l4:qwen4` → `kaggle-t4:qwen2.5-coder-32b` → `colab-t4:qwen2.5-coder-7b`

| What's detected | What `external-gpu` does |
|---|---|
| **Neither Colab nor Kaggle signed in** | Exits cleanly and prints the exact `uv` install + sign-in commands |
| **Only Kaggle signed in** | Notifies you and runs on free **Kaggle T4×2** (press `Ctrl+C` and run `colab usage` if you want Colab L4) |
| **Only Colab signed in** | Notifies you and skips Kaggle entries (run `kaggle auth login` anytime to enable free `T4×2` fallback) |
| **Colab L4 unavailable / ineligible / low balance** | Notifies you and moves to free **Kaggle T4×2 (`30 GB` total VRAM — larger than a single Colab T4)** |
| **Kaggle unavailable too** | Falls back to single **Colab T4 (`15 GB` VRAM)** with `qwen2.5-coder-7b` |

## Common commands

```bash
# Intuitive provider commands
colab-gpu start --paid                    # Colab L4 (Qwen4 35B, 96k q8_0 KV)
colab-gpu start --paid --wait             # keep retrying every 30s until L4 allocates (never downgrades)
colab-gpu start --gpu A100 --model qwen4  # explicit GPU + model
colab-gpu start --free                    # Colab T4 (Qwen2.5-Coder 7B)
kaggle-gpu start --free                   # Kaggle T4x2 (Qwen2.5-Coder 7B by default)
kaggle-gpu start --free --model inkling-2-mini

# Provider-agnostic commands
external-gpu ensure auto                  # smart auth check + fallback chain
external-gpu status                       # human-readable status (balance, PIDs, endpoint)
external-gpu status --json                # machine-readable status for agents
external-gpu health                       # prints ok (exit 0) or down (exit 1)
external-gpu profiles                     # list GPU profiles
external-gpu models                       # list model keys + active FALLBACK_CHAIN
eval "$(external-gpu env)"                # export OPENAI_BASE_URL / OPENAI_API_KEY / EXTERNAL_GPU_MODEL
external-gpu stop                         # clean shutdown (tunnel + watchdog + Colab session)
```

## Wiring into Pi & OpenCode (automatic)

Whenever `external-gpu` starts a **Colab** or **Kaggle** session, it **automatically** updates whichever clients are installed (`~/.pi/agent/models.json` and/or `~/.config/opencode/opencode.json`) — preserving your other providers — and prints the exact launch command.

*(Set `AUTO_SYNC=0` in `~/.config/external-gpu/config.env` to disable, or `pi` / `opencode` to sync only one. You can still run `external-gpu sync-pi` or `external-gpu sync-opencode` manually anytime.)*

It writes the right provider entry and prints the exact launch command:

- **Colab** (stable local URL `http://127.0.0.1:1236/v1`, key `local`):
  ```bash
  pi --provider external-gpu --model qwen4-35b-a3b-uncensored-heretic-v3
  # or on Colab T4:
  pi --provider external-gpu --model qwen2.5-coder-7b-instruct
  ```
- **Kaggle** (refreshes the rotated `trycloudflare` URL and per-session bearer key every run):
  ```bash
  pi --provider kaggle-gpu --model qwen2.5-coder-7b-instruct
  # or with Inkling 2 Mini:
  pi --provider kaggle-gpu --model inkling-2-mini
  ```

For **OpenCode**, run:
```bash
external-gpu sync-opencode
# updates ~/.config/opencode/opencode.json and prints:
#   opencode -m external-gpu/<model>   (Colab)
#   opencode -m kaggle-gpu/<model>     (Kaggle)
```

For **any other OpenAI-compatible client** (Hermes, `curl`, Python SDK), run:
```bash
eval "$(external-gpu env)"
```

## Built-in models & profiles

| Profile | GPU | Default Model | Context |
|---|---|---|---|
| `colab-l4` (default) | Colab L4 (24 GB paid) | `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF` (`UD-Q3_K_XL`) | `98304` (`q8_0` KV) |
| `colab-a100` | Colab A100 (40/80 GB) | Same as `colab-l4` | `98304` (`q8_0` KV) |
| `kaggle-t4` | Kaggle T4×2 (30 GB free) | `lmstudio-community/Inkling-2-Mini-GGUF` (`Q4_K_M`, via `auto`) / `Qwen2.5-Coder-7B` | `32768` |
| `colab-t4` | Colab T4 (15 GB free) | `Qwen/Qwen2.5-Coder-7B-Instruct-GGUF` (`Q4_K_M`) | `32768` |

Customize defaults, ports, `IDLE_STOP_MIN` (default `20m`), `RETRY_DELAY_SEC`, or `FALLBACK_CHAIN` in `~/.config/external-gpu/config.env` (copied from `config.env.example`).

## Stopping Kaggle runs

Both Colab and Kaggle **auto-stop after `IDLE_STOP_MIN` minutes idle** (default `20m`, polling local `/slots`). Because Kaggle CLI v2 has no cancel-run command, to stop a Kaggle run immediately in the browser:

Open `https://www.kaggle.com/code/<username>/external-gpu-serve` → **`⋮`** (top-right next to Download) → **View versions** → **`⋮`** on the running version → **Cancel**.

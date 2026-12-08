# Qwen4-35B-A3B on Google Colab (High-RAM T4 / L4 / G4) — Dynamic GPU MoE Cache

A clean, Qwen4-only setup for running **`unsloth/Qwen4-35B-A3B-GGUF`** with **`llama.app` / `llama.cpp`** on Google Colab—live-tuned for **coding agents, 128K context, and 2 concurrent slots** on a 15 GB **High-RAM Tesla T4**, with automatic presets for **L4 (24 GB)** and **G4 / A100 (32 GB+)**.

> **Zero tunnel binaries bundled:** serves a clean OpenAI-compatible API on `http://127.0.0.1:8000/v1` so you can expose it however you prefer (SSH port forwarding, Tailscale, ngrok, reverse proxy, etc.).

---

## Why This Config Is 1.8×–2.1× Faster on T4

Most T4 MoE setups use static layer splitting (`--n-cpu-moe 20 --moe-cache-mib 512`), which locks ~6 GiB of VRAM to 20 layers (including cold experts that rarely fire) and forces the other 20 layers onto Colab's slow 4-vCPU host every token.

Switching to **Unsloth's dynamic GPU LRU expert cache** across all 40 layers + stripping unused vision weights (`--no-mmproj`) more than doubles multi-agent throughput while using **less peak VRAM headroom risk**:

- **`cpu-moe = 1` (`-cmoe`) + `moe-cache-mib = 8704`** — Dynamically caches the hottest MoE experts across *all* 40 layers inside T4 VRAM.
- **`override-tensor = per_layer_token_embd=CPU` + `mmap` + `lazy-mode = on`** — Streams Qwen4's ~20.5B Engram lookup table from Colab's **51 GB High-RAM** OS page cache instead of GPU VRAM or slow disk.
- **`no-mmproj = 1`** — Frees ~861 MiB of VRAM when running text/coding workloads, feeding it straight back into the GPU MoE cache.
- **`cache-type-k/v = q8_0` + `flash-attn = on` + `kv-unified = 1` + `parallel = 2`** — Shares a single 128K `q8_0` KV pool dynamically across 2 concurrent coding agents (Qwen4's hybrid Gated DeltaNet + 10 sparse attention layers keep 128K KV compact).
- **`spec-type = draft-mtp` + `spec-draft-n-max = 2`** — Multi-Token Prediction speculative decoding (`55%–92%` live draft acceptance).

---

## Live-Verified Benchmarks (Google Colab High-RAM T4, 15 GiB VRAM / 51 GiB RAM)

All numbers below were measured live on **Tesla T4 High-RAM** (`UD-IQ3_XXS`, `ctx = 131072`, `parallel = 2`, `kv-unified = 1`, `no-mmproj = 1`, MTP enabled):

### 1. Synthetic Benchmark Progression (1024-token streaming + 2-slot concurrent)

| Mode | Solo Decode | 2-Agent Per-Slot | 2-Agent Combined | Live VRAM Used |
| :--- | :---: | :---: | :---: | :---: |
| Static Split (`n-cpu-moe=20`, `cache=512M`) | `23.32 tok/s` | `13.91 tok/s` | `26.33 tok/s` | `13.81 / 15.00 GiB` |
| Dynamic Cache (`cpu-moe=1`, `cache=7168M`) | `37.95 tok/s` | `25.46 tok/s` | `46.02 tok/s` | `12.68 / 15.00 GiB` |
| **Dynamic Cache (`cpu-moe=1`, `cache=8704M`)** | **`41.96 tok/s`** | **`31.09 tok/s`** | **`55.64 tok/s`** | **`14.20 / 15.00 GiB`** |

### 2. Real-World Multi-Agent Stress Test (`cache=8704M`)

| Workload | Context Depth | Sustained Decode | Prompt Prefill | MTP Acceptance | VRAM / Stability |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Short solo turn | `~3K` tokens | `41.5–43.8 tok/s` | `273 tok/s` | `65%–70%` | Flat `14.20 / 15.00 GiB` |
| Deep solo coding loop (4,781-tok turn) | `72.3K–77.5K` | `29.2–33.5 tok/s` | `190–275 tok/s` | `55%–87%` | `0` OOM, `0` truncation, `f_keep = 1.00` |
| **2 heavy agents simultaneously** | **`121.4K` combined** (`55.6K` + `65.8K`) | **`16.1 + 17.9 tok/s`** (`~34–39 tok/s` live combined) | `190–222 tok/s` | `65%–70%` | **Flat `14.20 / 15.00 GiB`**, `0` OOM, `0` graph-size reallocs |

---

## Auto-Detected GPU Profiles

Both the notebook and CLI launcher automatically read `nvidia-smi` and select the matching profile:

| GPU Tier | Usable VRAM | Quant | Context | MoE Strategy | Status |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **T4 High-RAM** | `15.0 GiB` | `UD-IQ3_XXS` | `128K` | `cpu-moe=1`, `moe-cache-mib=8704` | **Live-verified** |
| **L4** | `~22.5 GiB` | `UD-IQ4_XS` | `128K` | `cpu-moe=1`, `moe-cache-mib=14336` | Auto-configured *(tune up to ~15360–15872 if >2 GiB free)* |
| **G4 (RTX PRO 6000) / A100 / H100** | `40–96 GB` | `UD-Q4_K_XL` | `256K` | `n-cpu-moe=0` (**100% GPU**) | Auto-configured *(optional `UD-Q8_K_XL` on 96 GB G4)* |

---

## Requirements

1. **Colab Runtime:** **T4 with High-RAM (~51 GB)** *(or L4 / G4 / A100)*.
   - **Important:** Do **not** use Standard 12 GB RAM on Colab T4. Qwen4's `UD-IQ3_XXS` GGUF (~28.7 GB including the 20.5B Engram table) will thrash Colab's disk via `mmap` on 12 GB RAM and drop speed dramatically.
2. **Latest `llama.app` (`llama.cpp`):** Installed automatically by the notebook/script (`curl -LsSf https://llama.app/install.sh | sh`).

---

## Files Included

- **`Qwen4_35B_A3B_Colab_T4_L4_G4.ipynb`** — Self-contained Google Colab notebook (install, auto-detect, serve, 2-pass warmup, coding test, 2-agent concurrency benchmark, clean shutdown).
- **`run_qwen4_colab.py`** — Standalone Python launcher for `colab-cli` or any Linux CUDA machine.
- **`models-preset.ini`** — Copy-pasteable `llama serve --models-preset` config for High-RAM T4 (plus commented L4 and G4/A100 profiles).

---

## Quickstart

### Option A: Google Colab Web UI
1. Upload `Qwen4_35B_A3B_Colab_T4_L4_G4.ipynb` to Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU + High-RAM** (or L4 / G4).
3. *(Optional)* Add `LLAMA_API_KEY` in Colab's **Secrets** panel if you plan to expose the API externally.
4. Run Cells **1 → 11** in order. Run the warmup cell (2 passes included automatically) so the GPU hot-expert LRU cache and RAM `mmap` cache are warm before benchmarking.

### Option B: CLI / Any Linux CUDA Host
```bash
# Install llama.app if needed
curl -LsSf https://llama.app/install.sh | sh

# Launch directly with the standalone preset
llama serve \
  --host 0.0.0.0 \
  --port 8000 \
  --models-preset models-preset.ini \
  --no-webui \
  --models-max 1 \
  --models-memory-margin 512
```

Or run the auto-configuring launcher:
```bash
python3 run_qwen4_colab.py

# Optional overrides:
# OVERRIDE_QWEN4_CTX=262144 OVERRIDE_QWEN4_CACHE_MIB=6656 python3 run_qwen4_colab.py
# OVERRIDE_BATCH_SIZE=512 python3 run_qwen4_colab.py
```

---

## Connecting Coding Agents (OpenAI-Compatible)

- **Base URL:** `http://127.0.0.1:8000/v1` *(or your own forwarded/tunneled URL)*
- **Model ID:** `qwen4-35b-a3b`
- **API Key:** your `LLAMA_API_KEY` *(or any placeholder string if auth is disabled)*

**Remote access (Bring Your Own Tunnel):** This repo intentionally omits tunnel binaries. To reach port `8000` from your local IDE/agent, attach whichever method you prefer (e.g., SSH port forwarding, Tailscale, ngrok, or a reverse proxy), and always enable `LLAMA_API_KEY` when exposing the port outside localhost.

---

## Practical Tuning Tips

- **Thinking vs. Fast Edits:** Qwen4 supports per-request toggling via `"chat_template_kwargs": {"enable_thinking": false}`. When thinking is enabled, set `max_tokens >= 4096` so reasoning tokens don't cut off the final response.
- **Multi-Agent Prefill Stalls (`batch-size`):** Default `batch-size = 2048` maximizes prefill speed (~220 tok/s on T4), but a huge cold prefill on Slot 0 pauses Slot 1 for ~9s per chunk. If two agents frequently trigger large cold prefills and your client hits stream timeouts, set `OVERRIDE_BATCH_SIZE = 512` (cuts the pause gap to ~2.3s with minimal prefill overhead since `ubatch-size` is already `512`).
- **256K Context on T4:** Set `OVERRIDE_QWEN4_CTX = 262144` — the script automatically lowers `moe-cache-mib` from `8704` → `6656` to keep ~0.8 GiB VRAM headroom.
- **Vision Support:** Set `ENABLE_QWEN4_VISION = True` (`ENABLE_QWEN4_VISION=1`) — automatically removes `no-mmproj` and lowers `moe-cache-mib` by `1024 MiB` to leave room for `mmproj-BF16.gguf`.
- **OOM Safety Fallback:** If you ever hit OOM under extreme workloads, lower `OVERRIDE_QWEN4_CACHE_MIB` from `8704` → `8192` (or `7168`).

"""
Clean Qwen4-35B-A3B OpenAI-compatible server launcher for Google Colab (T4 High-RAM / L4 / G4 / A100)
or any Linux CUDA host using llama.app / llama.cpp.

No tunnel software bundled: serves an OpenAI-compatible API on http://127.0.0.1:8000/v1
(expose port 8000 with your own port-forwarding, SSH tunnel, Tailscale, ngrok, or reverse proxy).

Optional API key (never printed):
  1. Temporary VM file (/content/.llama_api_key — auto-deleted after read)
  2. Environment variable LLAMA_API_KEY
  3. google.colab.userdata ("LLAMA_API_KEY")
  If none is provided, the server runs without API key auth (suitable for localhost / private tunnels).

Optional tuning environment variables:
  OVERRIDE_QWEN4_QUANT       e.g. "UD-IQ3_XXS", "UD-IQ4_XS", "UD-Q4_K_XL"
  OVERRIDE_QWEN4_CTX         e.g. "131072" (128K default on T4/L4) or "262144" (256K)
  QWEN4_MOE_MODE             "cache" (default: cpu-moe=1 + large GPU LRU cache) or "split" (static n-cpu-moe)
  OVERRIDE_QWEN4_N_CPU_MOE   only used when QWEN4_MOE_MODE=split (e.g. "20", "4", "0")
  OVERRIDE_QWEN4_CACHE_MIB   override --moe-cache-mib (e.g. "8704" on T4, "14336" on L4)
  OVERRIDE_BATCH_SIZE        override logical batch size (e.g. "512" or "1024" for smoother 2-slot prefill)
  PARALLEL_SLOTS             default "2"
  ENABLE_QWEN4_VISION        "0" (default, saves ~860 MiB VRAM via --no-mmproj) or "1"
  QWEN4_ENABLE_THINKING      "1" (default) or "0"
  ENABLE_QWEN4_MTP           "1" (default) or "0"
  QWEN4_MTP_DRAFT_MAX        default "2"
  ENABLE_KV_UNIFIED          "1" (default) or "0"
  API_HOST                   default "0.0.0.0"
  API_PORT                   default "8000"
  WORK_DIR                   default "/content" if it exists, else current directory
"""

import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests


def _read_optional_api_key(file_path: str) -> str:
    p = Path(file_path)
    if p.exists():
        val = p.read_text(encoding="utf-8").strip()
        try:
            p.unlink()
        except OSError:
            pass
        if val:
            return val
    val = os.environ.get("LLAMA_API_KEY", "").strip()
    if val:
        return val
    try:
        from google.colab import userdata  # type: ignore
        uval = (userdata.get("LLAMA_API_KEY") or "").strip()
        if uval:
            return uval
    except Exception:
        pass
    return ""


def get_hw_usage():
    gpu_out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()[0]
    parts = [x.strip() for x in gpu_out.split(",")]
    gpu_name = parts[0]
    vram_used_mib, vram_total_mib, gpu_util = int(parts[1]), int(parts[2]), int(parts[3])

    meminfo = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            toks = line.split()
            if len(toks) >= 2:
                meminfo[toks[0].rstrip(":")] = int(toks[1])
    ram_total_gib = meminfo.get("MemTotal", 0) / (1024 ** 2)
    ram_avail_gib = meminfo.get("MemAvailable", 0) / (1024 ** 2)
    ram_cache_gib = (meminfo.get("Buffers", 0) + meminfo.get("Cached", 0)) / (1024 ** 2)
    ram_used_gib = max(ram_total_gib - ram_avail_gib, 0.0)
    return {
        "gpu_name": gpu_name,
        "vram_used_mib": vram_used_mib,
        "vram_total_mib": vram_total_mib,
        "vram_used_gib": vram_used_mib / 1024,
        "vram_total_gib": vram_total_mib / 1024,
        "vram_free_gib": (vram_total_mib - vram_used_mib) / 1024,
        "gpu_util": gpu_util,
        "ram_used_gib": ram_used_gib,
        "ram_cache_gib": ram_cache_gib,
        "ram_total_gib": ram_total_gib,
        "ram_avail_gib": ram_avail_gib,
    }


def print_hw(label: str):
    hw = get_hw_usage()
    vp = 100.0 * hw["vram_used_gib"] / max(hw["vram_total_gib"], 1e-6)
    rp = 100.0 * hw["ram_used_gib"] / max(hw["ram_total_gib"], 1e-6)
    print(f"\n[{label}]")
    print(
        f"  GPU ({hw['gpu_name']}): {hw['vram_used_gib']:.2f} / {hw['vram_total_gib']:.2f} GiB "
        f"({vp:.1f}% used, {hw['vram_free_gib']:.2f} GiB free) | util={hw['gpu_util']}%"
    )
    print(
        f"  Host RAM: {hw['ram_used_gib']:.2f} / {hw['ram_total_gib']:.2f} GiB "
        f"({rp:.1f}% proc, {hw['ram_cache_gib']:.2f} GiB mmap/cache, {hw['ram_avail_gib']:.2f} GiB avail)"
    )
    if hw["ram_total_gib"] < 20:
        print("  WARNING: Standard RAM (<20 GiB) detected. Enable High-RAM (~51 GiB) to avoid disk mmap thrashing.")
    return hw


def ensure_llama():
    llama_bin = Path(os.path.expanduser("~/.local/bin/llama"))
    if not llama_bin.exists():
        print("Installing llama.app...")
        subprocess.run("curl -LsSf https://llama.app/install.sh | sh", shell=True, check=True)
    os.environ["PATH"] = os.path.expanduser("~/.local/bin") + ":" + os.environ.get("PATH", "")
    ver = subprocess.check_output([str(llama_bin), "--version"], text=True).strip()
    print("llama.app:", ver.splitlines()[0])
    serve_help = subprocess.run([str(llama_bin), "serve", "--help"], capture_output=True, text=True).stdout
    caps = {
        "models_preset": "--models-preset" in serve_help,
        "n_cpu_moe": ("--n-cpu-moe" in serve_help) or ("-ncmoe" in serve_help),
        "cpu_moe": ("--cpu-moe" in serve_help) or ("-cmoe" in serve_help),
        "moe_cache_mib": "--moe-cache-mib" in serve_help,
        "flash_attn": ("--flash-attn" in serve_help) or ("-fa" in serve_help),
        "kv_quant": ("--cache-type-k" in serve_help) or ("-ctk" in serve_help),
        "kv_unified": "--kv-unified" in serve_help,
        "batch_size": ("--batch-size" in serve_help) or ("-b " in serve_help),
        "ubatch_size": ("--ubatch-size" in serve_help) or ("-ub " in serve_help),
        "jinja": "--jinja" in serve_help,
        "chat_template_kwargs": "--chat-template-kwargs" in serve_help,
        "spec_mtp": ("--spec-type" in serve_help) and ("--spec-draft-n-max" in serve_help),
        "no_mmproj": "--no-mmproj" in serve_help,
        "models_memory_margin": "--models-memory-margin" in serve_help,
    }
    return str(llama_bin), caps


def main():
    default_work_dir = "/content" if Path("/content").exists() else os.getcwd()
    work_dir = Path(os.environ.get("WORK_DIR", default_work_dir))
    work_dir.mkdir(parents=True, exist_ok=True)

    api_key = _read_optional_api_key(str(work_dir / ".llama_api_key"))
    print(f"API key auth: {'enabled' if api_key else 'disabled (localhost / private network mode)'}")

    hw0 = print_hw("Initial Hardware State")
    is_big_gpu = hw0["vram_total_mib"] >= 30000      # G4 (96 GB), A100 (40-80 GB), H100 (80 GB)
    is_l4_or_bigger = hw0["vram_total_mib"] >= 20000 # L4 (~23034 MiB)

    override_quant = os.environ.get("OVERRIDE_QWEN4_QUANT") or None
    override_ctx = int(os.environ["OVERRIDE_QWEN4_CTX"]) if os.environ.get("OVERRIDE_QWEN4_CTX") else None
    override_cpu_moe = (
        int(os.environ["OVERRIDE_QWEN4_N_CPU_MOE"]) if os.environ.get("OVERRIDE_QWEN4_N_CPU_MOE") else None
    )
    override_cache_mib = (
        int(os.environ["OVERRIDE_QWEN4_CACHE_MIB"]) if os.environ.get("OVERRIDE_QWEN4_CACHE_MIB") else None
    )
    override_batch = int(os.environ["OVERRIDE_BATCH_SIZE"]) if os.environ.get("OVERRIDE_BATCH_SIZE") else None
    moe_mode = os.environ.get("QWEN4_MOE_MODE", "cache").strip().lower()
    parallel_slots = int(os.environ.get("PARALLEL_SLOTS", "2"))
    enable_vision = os.environ.get("ENABLE_QWEN4_VISION", "0") == "1"
    enable_thinking = os.environ.get("QWEN4_ENABLE_THINKING", "1") == "1"
    enable_mtp = os.environ.get("ENABLE_QWEN4_MTP", "1") == "1"
    mtp_draft_max = int(os.environ.get("QWEN4_MTP_DRAFT_MAX", "2"))
    enable_kv_unified = os.environ.get("ENABLE_KV_UNIFIED", "1") == "1"
    api_host = os.environ.get("API_HOST", "0.0.0.0")
    api_port = int(os.environ.get("API_PORT", "8000"))

    if is_big_gpu:
        gpu_profile = "G4 / A100 / 32GB+"
        qwen4_quant = override_quant or "UD-Q4_K_XL"
        qwen4_ctx = override_ctx or 262144
        batch_size, ubatch_size = override_batch or 2048, 1024
        moe_mode = "full_gpu"
        qwen4_n_cpu_moe = 0 if override_cpu_moe is None else override_cpu_moe
        qwen4_moe_cache_mib = 0
        memory_margin_mib = 512
    elif is_l4_or_bigger:
        gpu_profile = "L4 / 24GB"
        qwen4_quant = override_quant or "UD-IQ4_XS"
        qwen4_ctx = override_ctx or 131072
        batch_size, ubatch_size = override_batch or 2048, 1024
        if moe_mode == "cache" and override_cpu_moe is None:
            qwen4_n_cpu_moe = -1
            base_cache = 12288 if qwen4_ctx >= 200000 else 14336
            if enable_vision:
                base_cache -= 1024
            qwen4_moe_cache_mib = override_cache_mib or base_cache
        else:
            moe_mode = "split"
            qwen4_n_cpu_moe = 4 if override_cpu_moe is None else override_cpu_moe
            qwen4_moe_cache_mib = (
                override_cache_mib if override_cache_mib is not None else (1024 if qwen4_n_cpu_moe > 0 else 0)
            )
        memory_margin_mib = 512
    else:
        gpu_profile = "T4 / 15GB"
        qwen4_quant = override_quant or "UD-IQ3_XXS"
        qwen4_ctx = override_ctx or 131072
        batch_size, ubatch_size = override_batch or 2048, 512
        if moe_mode == "cache" and override_cpu_moe is None:
            qwen4_n_cpu_moe = -1
            base_cache = 6656 if qwen4_ctx >= 200000 else 8704
            if enable_vision:
                base_cache -= 1024
            qwen4_moe_cache_mib = override_cache_mib or base_cache
        else:
            moe_mode = "split"
            base_cpu_moe = 28 if qwen4_ctx >= 200000 else 20
            if enable_vision:
                base_cpu_moe += 4
            qwen4_n_cpu_moe = base_cpu_moe if override_cpu_moe is None else override_cpu_moe
            qwen4_moe_cache_mib = (
                override_cache_mib if override_cache_mib is not None else (512 if qwen4_n_cpu_moe > 0 else 0)
            )
        memory_margin_mib = 512

    qwen4_model = f"unsloth/Qwen4-35B-A3B-GGUF:{qwen4_quant}"
    qwen4_alias = "qwen4-35b-a3b"

    print(
        f"\nProfile: {gpu_profile} | Model: {qwen4_model} | ctx={qwen4_ctx} | "
        f"parallel={parallel_slots} | batch={batch_size}/{ubatch_size} | "
        f"moe_mode={moe_mode} | n_cpu_moe={qwen4_n_cpu_moe} | "
        f"moe_cache_mib={qwen4_moe_cache_mib} | vision={enable_vision}"
    )

    llama, caps = ensure_llama()

    # Stop any previous llama serve instance
    subprocess.run(["pkill", "-f", "llama serve"], check=False)
    time.sleep(2)

    global_lines = [
        "version = 1",
        "",
        "[*]",
        "n-gpu-layers = all",
        f"parallel = {parallel_slots}",
        "load-mode = mmap",
        "lazy-mode = on",
    ]
    if caps["flash_attn"]:
        global_lines.append("flash-attn = on")
    if caps["kv_quant"]:
        global_lines.append("cache-type-k = q8_0")
        global_lines.append("cache-type-v = q8_0")
    if enable_kv_unified and caps["kv_unified"]:
        global_lines.append("kv-unified = 1")
    if caps["batch_size"]:
        global_lines.append(f"batch-size = {batch_size}")
    if caps["ubatch_size"]:
        global_lines.append(f"ubatch-size = {ubatch_size}")
    if caps["jinja"]:
        global_lines.append("jinja = 1")

    qwen_lines = [
        "",
        f"[{qwen4_alias}]",
        f"hf-repo = {qwen4_model}",
        f"ctx-size = {qwen4_ctx}",
        "override-tensor = per_layer_token_embd=CPU",
    ]
    if moe_mode == "cache" and caps["cpu_moe"]:
        qwen_lines.append("cpu-moe = 1")
        if caps["moe_cache_mib"] and qwen4_moe_cache_mib > 0:
            qwen_lines.append(f"moe-cache-mib = {qwen4_moe_cache_mib}")
    elif caps["n_cpu_moe"] and qwen4_n_cpu_moe > 0:
        qwen_lines.append(f"n-cpu-moe = {qwen4_n_cpu_moe}")
        if caps["moe_cache_mib"] and qwen4_moe_cache_mib > 0:
            qwen_lines.append(f"moe-cache-mib = {qwen4_moe_cache_mib}")
    if enable_mtp and caps["spec_mtp"]:
        qwen_lines.append("spec-type = draft-mtp")
        qwen_lines.append(f"spec-draft-n-max = {mtp_draft_max}")
    if (not enable_thinking) and caps["chat_template_kwargs"]:
        qwen_lines.append('chat-template-kwargs = {"enable_thinking": false}')
    if (not enable_vision) and caps["no_mmproj"]:
        qwen_lines.append("no-mmproj = 1")
    qwen_lines.append("")

    preset_path = work_dir / "models-preset.ini"
    preset_path.write_text("\n".join(global_lines + qwen_lines), encoding="utf-8")
    print(f"\n=== {preset_path} ===")
    print(preset_path.read_text(encoding="utf-8"))

    server_env = os.environ.copy()
    if api_key:
        server_env["LLAMA_API_KEY"] = api_key

    server_cmd = [
        llama, "serve",
        "--host", api_host,
        "--port", str(api_port),
        "--models-preset", str(preset_path),
        "--no-webui",
        "--models-max", "1",
    ]
    if caps["models_memory_margin"]:
        server_cmd += ["--models-memory-margin", str(memory_margin_mib)]

    log_path = work_dir / "llama-server.log"
    server_log = open(log_path, "w", encoding="utf-8")
    server_proc = subprocess.Popen(
        server_cmd,
        stdout=server_log,
        stderr=subprocess.STDOUT,
        env=server_env,
        start_new_session=True,
    )
    print(f"Server PID: {server_proc.pid} | Log: {log_path}")

    ready = False
    t0 = time.time()
    while time.time() - t0 < 180:
        if server_proc.poll() is not None:
            print("Server exited early with code:", server_proc.returncode)
            break
        try:
            r = requests.get(f"http://127.0.0.1:{api_port}/health", timeout=4)
            if r.status_code == 200:
                print("Server health:", r.text.strip())
                ready = True
                break
        except requests.RequestException:
            pass
        time.sleep(2)

    if not ready:
        print(log_path.read_text(encoding="utf-8")[-3000:])
        raise RuntimeError("llama.app server failed to become ready.")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    local_v1 = f"http://127.0.0.1:{api_port}/v1"
    models = requests.get(f"{local_v1}/models", headers=headers, timeout=30).json()
    model_ids = [m["id"] for m in models.get("data", [])]
    print("Available models:", model_ids)

    # 2-pass warmup: pass 1 downloads/loads weights; pass 2 warms GPU hot-expert LRU cache & RAM mmap
    warmup_prompts = [
        "Write a one-line TypeScript function that adds two numbers.",
        "Write a concise Python function to check if a string is a palindrome.",
    ]
    print("\nWarming up Qwen4 (2 passes; first run downloads GGUF weights)...")
    for idx, wp in enumerate(warmup_prompts, 1):
        t_w = time.perf_counter()
        w = requests.post(
            f"{local_v1}/chat/completions",
            headers=headers,
            json={
                "model": qwen4_alias,
                "messages": [{"role": "user", "content": wp}],
                "temperature": 0,
                "max_tokens": 96,
                "chat_template_kwargs": {"enable_thinking": False},
                "timings_per_token": True,
            },
            timeout=900,
        )
        w_elapsed = time.perf_counter() - t_w
        print(f"Warmup pass {idx} HTTP: {w.status_code} | Elapsed: {w_elapsed:.2f}s")
        if w.status_code == 200:
            wt = w.json().get("timings", {})
            print(
                f"  Pass {idx} speed: {wt.get('predicted_per_second', 0):.2f} tok/s "
                f"(prompt: {wt.get('prompt_per_second', 0):.2f} tok/s)"
            )
            if wt.get("draft_n"):
                acc, tot = wt.get("draft_n_accepted", 0), wt.get("draft_n", 1)
                print(f"  MTP accepted : {acc}/{tot} ({100.0 * acc / tot:.1f}%)")
        else:
            print(w.text[:1500])
            print(log_path.read_text(encoding="utf-8")[-2500:])
            raise RuntimeError(f"Warmup pass {idx} failed.")

    print_hw("After Warmup (Qwen4 + KV + GPU MoE Cache Loaded)")

    # Quick 2-agent concurrency verification
    def _one_call(prompt: str):
        t_s = time.perf_counter()
        r = requests.post(
            f"{local_v1}/chat/completions",
            headers=headers,
            json={
                "model": qwen4_alias,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 256,
                "chat_template_kwargs": {"enable_thinking": False},
                "timings_per_token": True,
            },
            timeout=300,
        )
        r.raise_for_status()
        data = r.json()
        dt = time.perf_counter() - t_s
        t = data.get("timings", {})
        return dt, t.get("predicted_n", 0), t.get("predicted_per_second", 0.0)

    print(f"\nRunning 2-agent concurrency smoke test (PARALLEL_SLOTS={parallel_slots})...")
    t_c = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_one_call, "Write a TypeScript debounce function with JSDoc.")
        f2 = pool.submit(_one_call, "Write a Python LRU cache class using OrderedDict.")
        r1, r2 = f1.result(), f2.result()
    wall = time.perf_counter() - t_c
    print(f"  Agent 1: {r1[1]} tok in {r1[0]:.2f}s ({r1[2]:.2f} tok/s)")
    print(f"  Agent 2: {r2[1]} tok in {r2[0]:.2f}s ({r2[2]:.2f} tok/s)")
    print(f"  Combined throughput: {(r1[1] + r2[1]) / max(wall, 1e-6):.2f} tok/s (wall: {wall:.2f}s)")

    print_hw("After 2-Agent Concurrency Test")
    print("\nREADY:")
    print(f"  OpenAI Base URL : http://127.0.0.1:{api_port}/v1")
    print(f"  Model ID        : {qwen4_alias}")
    print(f"  Health Check    : http://127.0.0.1:{api_port}/health")


if __name__ == "__main__":
    main()

# DGX Spark + Open WebUI 1-Second Cache Kit

By **[FreeholdLabs](https://github.com/FreeholdLabs)** · **[Hugging Face](https://huggingface.co/FreeholdLabs)** · **[Live KV-Cache Calculator Space](https://huggingface.co/spaces/FreeholdLabs/dgx-spark-kv-calculator)**

Turn **60+ second multi-turn waits** on long Open WebUI conversations into **~0.3–1.3 second** warm responses (up to **99.9% KV prefix cache hit**) on **1× or 2× NVIDIA DGX Spark (GB10)** — without disabling RAG memory, thinking mode, or multi-slot serving.

> Built and verified on **2× NVIDIA DGX Spark (GB10, dual-rail 200 GbE ConnectX-7 RoCEv2)** serving **DeepSeek-V4.1-Flash-1214 (EXL3 `mul1`)** via TensorFold + **Open WebUI 0.11+**, and works equally well with **vLLM**, **SGLang**, **Qwen 4**, and **llama.cpp** backends.

---

## Verified Before / After Benchmarks

| Workload | Before (`cached=0`) | After (`99.0–99.9%` cached) | Speedup |
|---|---:|---:|---:|
| **Real 151K-token Open WebUI chat** *(thinking ON, effort=high)* | **64.51 s** TTFT (`cached=0`) | **1.28 s** TTFT (`cached=149,456 / 151,014`) | **50.4× faster** |
| **24.2K-token multi-turn chat** *(thinking ON, effort=high)* | **8.71 s** TTFT (`cached=0`) | **0.33 s** TTFT (`cached=24,240 / 24,265`) | **26.3× faster** |
| **19.3K-token multi-turn chat** *(thinking ON, effort=high)* | **6.57 s** TTFT (`cached=0`) | **0.35 s** TTFT (`cached=19,264 / 19,304`) | **18.8× faster** |
| **Board temperature spikes on 145K+ chats** | ~90–92 °C every turn | ~55 °C (only new tokens prefilled) | Dramatically cooler |

---

## Why Long Open WebUI Chats Hit `cached=0` (The 3 Silent Cache-Killers)

Even when your inference engine supports KV prefix caching, three silent defaults routinely force a **100% cold re-prefill** on every turn:

```mermaid
flowchart LR
    A["Open WebUI Turn N"] --> B{"Killer 1: Built-in memories.system_context.enable=true"}
    B -->|"Mutates messages[0] every turn"| X["KV Cache Miss at System Prompt End (cached=0)"]
    A --> C{"Killer 2: Custom RAG Filter mutating messages[0] or un-replayed last user turn"}
    C -->|"Prefix diverges on Turn N+1"| X
    A --> D{"Killer 3: TensorFold PARALLEL > 1 without TF_DSV41_SESSION_SLOTS=1"}
    D -->|"Sessions silently disabled"| X
    A --> E["1-Second Cache Kit"]
    E -->|"messages[0..N-1] 100% byte-identical + multi-slot sessions ON"| Y["99%+ KV Cache Hit (~0.3-1.3s TTFT)"]
```

1. **Open WebUI 0.11+ built-in `memories.system_context.enable = true`**
   On every turn, Open WebUI's `add_memory_context()` runs a vector query over context memories using the last 7 user messages and appends a changing `<memory_context>` block directly to the end of `messages[0]` (the system prompt). Changing a single token at the end of `messages[0]` invalidates **every conversation token that follows** (e.g. `cache=prompt_changed at=9216`, throwing away 136K+ cached tokens).
   - **Fix:** Run `scripts/audit-openwebui-cache.py --db /path/to/webui.db --fix` to inspect your DB and safely disable `memories.system_context.enable` (with an automatic backup) while keeping `memories.enable = true` and tool-based memory queries intact.

2. **Custom RAG / Memory Inlet Filters mutating `messages[0]` (or transient user turns)**
   Standard Open WebUI RAG filters append per-turn retrieved context to `messages[0]`, invalidating the entire KV prefix. Even naively moving the injection to the *latest* user message still breaks snapshot-based KV caches on the next turn because Open WebUI does not persist `inlet()` mutations into chat history — so Turn N+1 strips Turn N's injected block and diverges before Turn N's checkpoint.
   - **Fix:** Use [`openwebui/prefix_safe_memory_filter.py`](openwebui/prefix_safe_memory_filter.py). It injects only **newly retrieved, deduplicated** memories into the latest user message, and **persistently replays exact earlier injections** onto prior user turns of the same `chat_id`. All prior turns remain 100% byte-identical across turns and even across Open WebUI restarts.

3. **Engine-side multi-slot prefix cache disabled (TensorFold / `PARALLEL > 1`)**
   Older DeepSeek TensorFold configs enabled `TF_DSV41_SESSIONS=1` without `TF_DSV41_SESSION_SLOTS=1`, silently disabling session caching whenever `PARALLEL > 1`. Ensure both ranks receive:
   ```bash
   SESSIONS=1
   SESSION_SLOTS=1
   SESSION_RAM_MIB=512
   SESSION_MARKS=1
   ```
   *(Fixed upstream in MiaAI-Lab `v1.4.3+`; also verify `--enable-prefix-caching` if running vLLM.)*

---

## What's Included

| File | Purpose |
|---|---|
| [`openwebui/prefix_safe_memory_filter.py`](openwebui/prefix_safe_memory_filter.py) | Drop-in Open WebUI global inlet filter: prefix-cache-safe RAG memory injection with persistent per-chat turn replay, deduplication, and multimodal safety |
| [`scripts/audit-openwebui-cache.py`](scripts/audit-openwebui-cache.py) | Audits any Open WebUI `webui.db` for cache-busting settings (`memories.system_context.enable`, dynamic `{{CURRENT_TIME}}` prompt variables, system-mutating filters) with safe backup-first `--fix` |
| [`scripts/bench-prefix-cache.py`](scripts/bench-prefix-cache.py) | Reproducible multi-turn cold vs. warm KV prefix cache benchmark (supports thinking ON/OFF and an optional `--compare-busted` mode) |
| [`scripts/hf-lowram-download.sh`](scripts/hf-lowram-download.sh) | `earlyoom`-safe Hugging Face model downloader for DGX Sparks (`HF_HUB_DISABLE_XET=1 --max-workers 2`, ~120 MiB RSS instead of ~2.2 GiB Xet spikes) + optional ConnectX-7 peer sync |
| [`scripts/verify-hf-lfs-sha256.py`](scripts/verify-hf-lfs-sha256.py) | Verifies every downloaded shard directly against Hugging Face's authoritative Git LFS SHA-256 `oid` digests at a pinned commit |
| [`huggingface-space/`](huggingface-space/) | Companion static Hugging Face Space: **DGX Spark KV-Cache & Memory Fit Calculator** |
| [`tests/test_prefix_replay.py`](tests/test_prefix_replay.py) | Unit tests verifying byte-identical prefix preservation across turns and restarts |

---

## Quick Start

### 1. Audit your Open WebUI database (read-only first)
```bash
python3 scripts/audit-openwebui-cache.py --db /var/lib/open-webui/webui.db
```
To safely apply the `memories.system_context.enable = false` fix (stop Open WebUI first; creates a timestamped backup automatically):
```bash
python3 scripts/audit-openwebui-cache.py --db /var/lib/open-webui/webui.db --fix
```

### 2. Install the Prefix-Safe Memory Filter in Open WebUI
1. In Open WebUI, open **Admin Panel → Functions → + New Function**.
2. Paste the contents of [`openwebui/prefix_safe_memory_filter.py`](openwebui/prefix_safe_memory_filter.py).
3. Configure your RAG collection IDs in the filter **Valves** and enable it globally.

### 3. Verify your KV cache hit rate live
```bash
python3 scripts/bench-prefix-cache.py \
  --url http://127.0.0.1:8888/v1 \
  --model DeepSeek-V4.1-Flash-1214 \
  --thinking \
  --target-tokens 20000
```
Expected result on Turn 2 & Turn 3: **`99%+` cached tokens** and **sub-second TTFT**.

### 4. Download large checkpoints safely alongside a live server (`earlyoom`-safe)
On a 128 GB DGX Spark with ~6–8 GiB free RAM while serving a large model, Hugging Face's default Xet downloader can spike ~2 GiB in RAM and trigger `earlyoom` (`SIGTERM`). Use:
```bash
./scripts/hf-lowram-download.sh \
  Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
  ~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
  --revision <pinned-commit-sha>

python3 scripts/verify-hf-lfs-sha256.py \
  --repo Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
  --revision <pinned-commit-sha> \
  --dir ~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw
```

---

## Credits & Attribution
- **[ashhart/TensorFold](https://github.com/ashhart/TensorFold)** — Native Zig/CUDA inference engine and multi-tier KV session store.
- **[MiaAI-Lab](https://github.com/MiaAI-Lab)** — DGX Spark recipes and Blackwell `sm_121` optimizations.
- **[Open WebUI](https://github.com/open-webui/open-webui)** — Self-hosted chat frontend and filter plugin API.

## Licence
Released under the **MIT Licence** — see [`LICENSE`](LICENSE).

---

*Independent air-gap attestation, custom MCP PII vault connectors, or sovereign enclave deployment: [freeholdlabs.org/advisory](https://freeholdlabs.org/advisory) · `advisory@freeholdlabs.org` (4-field zero-tracker scoping brief; optional PGP key).*

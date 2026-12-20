#!/usr/bin/env python3
"""
Reproducible multi-turn KV prefix-cache benchmark for OpenAI-compatible servers
(TensorFold, vLLM, SGLang, llama.cpp).

Measures Turn 1 (cold prefill) vs Turn 2 & Turn 3 (warm cached follow-ups), with optional
--thinking and --compare-busted (demonstrates the penalty of mutating messages[0]).

Example:
  python3 scripts/bench-prefix-cache.py \
    --url http://127.0.0.1:8888/v1 \
    --model DeepSeek-V4.1-Flash-1214 \
    --thinking \
    --target-tokens 20000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request


def make_filler(target_tokens: int) -> str:
    # ~15 tokens per sentence; deterministic and clean
    sentence = (
        "Reference engineering log entry detailing thermal margins, memory bandwidth, "
        "RDMA latency, and paged KV cache block reuse across multi-turn sessions. "
    )
    repeats = max(10, target_tokens // 22)
    return "You are a concise technical assistant.\n\n" + (sentence * repeats)


def send_turn(
    url: str,
    model: str,
    api_key: str | None,
    messages: list[dict],
    thinking: bool,
    max_tokens: int,
    timeout: int,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if not thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        f"{url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0

    usage = data.get("usage") or {}
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    content = (msg.get("content") or "").strip()
    return {
        "elapsed": elapsed,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "cached_tokens": cached,
        "hit_pct": (100.0 * cached / pt) if pt else 0.0,
        "content": content,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark cold vs warm KV prefix cache hits.")
    ap.add_argument("--url", default="http://127.0.0.1:8888/v1", help="OpenAI-compatible base URL")
    ap.add_argument("--model", required=True, help="Served model ID")
    ap.add_argument("--api-key", default=None, help="Optional Bearer token")
    ap.add_argument("--target-tokens", type=int, default=20000, help="Approximate prompt length (tokens)")
    ap.add_argument("--max-tokens", type=int, default=64, help="Max completion tokens per turn")
    ap.add_argument("--thinking", action="store_true", help="Keep model thinking enabled (default: off)")
    ap.add_argument("--compare-busted", action="store_true", help="Also run Turn 4 mutating messages[0]")
    ap.add_argument("--timeout", type=int, default=300, help="HTTP timeout per turn (seconds)")
    args = ap.parse_args()

    sys_prompt = make_filler(args.target_tokens)
    m1 = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "What is 17 * 19? Answer in one short sentence."},
    ]

    r1 = send_turn(args.url, args.model, args.api_key, m1, args.thinking, args.max_tokens, args.timeout)
    print(
        f"TURN 1 (cold)  : elapsed={r1['elapsed']:6.2f}s | prompt={r1['prompt_tokens']:6d} | "
        f"cached={r1['cached_tokens']:6d} ({r1['hit_pct']:5.1f}%) | ans={r1['content'][:40]!r}"
    )

    m2 = m1 + [
        {"role": "assistant", "content": r1["content"] or "17 * 19 = 323."},
        {"role": "user", "content": "What is 23 * 29? Answer in one short sentence."},
    ]
    r2 = send_turn(args.url, args.model, args.api_key, m2, args.thinking, args.max_tokens, args.timeout)
    print(
        f"TURN 2 (warm)  : elapsed={r2['elapsed']:6.2f}s | prompt={r2['prompt_tokens']:6d} | "
        f"cached={r2['cached_tokens']:6d} ({r2['hit_pct']:5.1f}%) | ans={r2['content'][:40]!r}"
    )

    m3 = m2 + [
        {"role": "assistant", "content": r2["content"] or "23 * 29 = 667."},
        {"role": "user", "content": "What is 13 * 17? Answer in one short sentence."},
    ]
    r3 = send_turn(args.url, args.model, args.api_key, m3, args.thinking, args.max_tokens, args.timeout)
    print(
        f"TURN 3 (warm)  : elapsed={r3['elapsed']:6.2f}s | prompt={r3['prompt_tokens']:6d} | "
        f"cached={r3['cached_tokens']:6d} ({r3['hit_pct']:5.1f}%) | ans={r3['content'][:40]!r}"
    )

    if args.compare_busted:
        m4 = [
            {"role": "system", "content": sys_prompt + "\n\n<memory_context>Mutated turn-4 note</memory_context>"},
            *m3[1:],
        ]
        r4 = send_turn(args.url, args.model, args.api_key, m4, args.thinking, args.max_tokens, args.timeout)
        print(
            f"TURN 4 (busted): elapsed={r4['elapsed']:6.2f}s | prompt={r4['prompt_tokens']:6d} | "
            f"cached={r4['cached_tokens']:6d} ({r4['hit_pct']:5.1f}%) | ans={r4['content'][:40]!r}"
        )

    if r2["hit_pct"] < 90.0 or r3["hit_pct"] < 90.0:
        print("\nWARNING: Warm turns hit under 90% prefix cache — check engine session flags!", file=sys.stderr)
        return 1

    speedup = r1["elapsed"] / max(r2["elapsed"], 0.01)
    print(f"\nPASS: Warm turn speedup = {speedup:.1f}x ({r1['elapsed']:.2f}s -> {r2['elapsed']:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

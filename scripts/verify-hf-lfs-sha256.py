#!/usr/bin/env python3
"""
Verify every downloaded Git LFS shard in a local directory directly against Hugging Face's
authoritative tree API SHA-256 `oid` digests at a pinned commit revision.

Why: Quantized community repos sometimes carry an upstream SHA256SUMS file from the unquantized
base model rather than the quantized shards. Checking Hugging Face's own LFS `oid` digests
verifies the exact files actually shipped in the repo.

Usage:
  python3 scripts/verify-hf-lfs-sha256.py \
    --repo Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
    --revision <commit-sha> \
    --dir ~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request


def fetch_lfs_digests(repo: str, revision: str) -> list[tuple[str, str]]:
    url = f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true"
    with urllib.request.urlopen(url, timeout=60) as resp:
        entries = json.loads(resp.read().decode("utf-8"))
    out: list[tuple[str, str]] = []
    for item in entries:
        lfs = item.get("lfs")
        if isinstance(lfs, dict) and lfs.get("oid") and item.get("path"):
            out.append((str(lfs["oid"]).lower(), str(item["path"])))
    return out


def sha256_file(path: str, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify local HF repo files against authoritative LFS SHA-256 digests.")
    ap.add_argument("--repo", required=True, help="Hugging Face repo ID (org/name)")
    ap.add_argument("--revision", default="main", help="Pinned commit SHA or branch (prefer a full commit SHA)")
    ap.add_argument("--dir", required=True, help="Local directory containing the downloaded files")
    ap.add_argument("--write-manifest", default=None, help="Optional path to save sha256sum-compatible manifest")
    args = ap.parse_args()

    digests = fetch_lfs_digests(args.repo, args.revision)
    if not digests:
        print("ERROR: No LFS files found in Hugging Face tree API response.", file=sys.stderr)
        return 2

    if args.write_manifest:
        with open(args.write_manifest, "w", encoding="utf-8") as fh:
            for oid, relpath in digests:
                fh.write(f"{oid}  {relpath}\n")
        print(f"Wrote {len(digests)} digests to {args.write_manifest}")

    failed = 0
    for idx, (expected, relpath) in enumerate(digests, 1):
        full = os.path.join(args.dir, relpath)
        if not os.path.isfile(full):
            print(f"[{idx}/{len(digests)}] MISSING: {relpath}", file=sys.stderr)
            failed += 1
            continue
        actual = sha256_file(full)
        if actual != expected:
            print(f"[{idx}/{len(digests)}] MISMATCH: {relpath} (expected {expected[:12]}, got {actual[:12]})", file=sys.stderr)
            failed += 1
        else:
            print(f"[{idx}/{len(digests)}] OK: {relpath}")

    if failed:
        print(f"\nFAIL: {failed}/{len(digests)} LFS file(s) failed verification.", file=sys.stderr)
        return 1

    print(f"\nPASS: All {len(digests)}/{len(digests)} LFS files matched Hugging Face SHA-256 digests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

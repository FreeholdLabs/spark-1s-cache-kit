#!/usr/bin/env python3
"""
Audit an Open WebUI SQLite database (webui.db) for KV prefix-cache killers:
  1. Built-in memories.system_context.enable=true (appends per-turn vector search to messages[0])
  2. Dynamic {{CURRENT_TIME}} / {{CURRENT_DATETIME}} variables inside model system prompts
  3. Active global inlet filters that mutate messages[0] / system prompts on every turn

Run read-only first:
  python3 scripts/audit-openwebui-cache.py --db /var/lib/open-webui/webui.db

Apply safe fix (stop Open WebUI first; automatic timestamped backup is created):
  python3 scripts/audit-openwebui-cache.py --db /var/lib/open-webui/webui.db --fix
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import sqlite3
import sys

DYNAMIC_TEMPLATE_RE = re.compile(r"\{\{\s*CURRENT_(?:TIME|DATETIME|DATE)\s*\}\}", re.IGNORECASE)
SYSTEM_MUTATION_RE = re.compile(
    r"(?:msgs|messages)\s*\[\s*(?:0|sys_idx)\s*\]\s*\[\s*['\"]content['\"]\s*\]\s*=|"
    r"add_or_update_system_message",
    re.IGNORECASE,
)


def read_config_map(conn: sqlite3.Connection) -> tuple[str, dict[str, str]]:
    """Support both Open WebUI 0.11+ key/value config table and older JSON blob config table."""
    cols = [r[1] for r in conn.execute("PRAGMA table_info(config)").fetchall()]
    if "key" in cols and "value" in cols:
        rows = conn.execute("SELECT key, value FROM config").fetchall()
        return "kv", {str(k): str(v) for k, v in rows}
    if "data" in cols:
        row = conn.execute("SELECT data FROM config ORDER BY id DESC LIMIT 1").fetchone()
        data = json.loads(row[0]) if row and row[0] else {}
        return "json", data
    return "unknown", {}


def audit_db(db_path: str, apply_fix: bool) -> int:
    if not os.path.isfile(db_path):
        print(f"ERROR: database not found: {db_path}", file=sys.stderr)
        return 2

    conn = sqlite3.connect(db_path)
    issues = 0

    # 1. Check memories.system_context.enable
    schema_kind, cfg = read_config_map(conn)
    sys_ctx_enabled = False
    if schema_kind == "kv":
        raw = cfg.get("memories.system_context.enable", "").strip().lower()
        sys_ctx_enabled = raw in ("true", '"true"', "1")
        mem_enabled = cfg.get("memories.enable", "").strip().lower()
        print(f"[config] schema=kv memories.enable={mem_enabled or 'unset'} memories.system_context.enable={raw or 'unset'}")
    elif schema_kind == "json":
        mem = cfg.get("memories") or {}
        sys_ctx_enabled = bool((mem.get("system_context") or {}).get("enable"))
        print(f"[config] schema=json memories.system_context.enable={sys_ctx_enabled}")
    else:
        print("[config] WARN: unrecognised config table schema")

    if sys_ctx_enabled:
        issues += 1
        print(
            "  [FAIL] memories.system_context.enable is TRUE — Open WebUI appends per-turn "
            "vector-retrieved memories onto messages[0], invalidating the KV prefix cache on every turn."
        )
    else:
        print("  [PASS] memories.system_context.enable is disabled (or not set).")

    # 2. Check model system prompts for {{CURRENT_TIME}} / {{CURRENT_DATETIME}}
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if "model" in tables:
        bad_models = []
        for mid, params_raw in conn.execute("SELECT id, params FROM model").fetchall():
            try:
                params = json.loads(params_raw or "{}")
            except Exception:
                continue
            sys_text = str(params.get("system") or "")
            hits = DYNAMIC_TEMPLATE_RE.findall(sys_text)
            if hits:
                bad_models.append((mid, sorted(set(hits))))
        if bad_models:
            issues += len(bad_models)
            print(f"[models] [FAIL] {len(bad_models)} model(s) embed dynamic date/time tokens in system prompt:")
            for mid, hits in bad_models:
                print(f"    - {mid}: {', '.join(hits)}")
        else:
            print("[models] [PASS] No model system prompts contain dynamic {{CURRENT_TIME}} / {{CURRENT_DATE}} tags.")

    # 3. Check active global inlet filters for messages[0] / system-prompt mutation
    if "function" in tables:
        risky_filters = []
        for fid, name, content in conn.execute(
            "SELECT id, name, content FROM function WHERE type='filter' AND is_active=1 AND is_global=1"
        ).fetchall():
            if SYSTEM_MUTATION_RE.search(content or ""):
                risky_filters.append((fid, name))
        if risky_filters:
            issues += len(risky_filters)
            print(f"[filters] [WARN] {len(risky_filters)} active global filter(s) appear to mutate messages[0]/system:")
            for fid, name in risky_filters:
                print(f"    - {fid} ({name}) — consider replacing with openwebui/prefix_safe_memory_filter.py")
        else:
            print("[filters] [PASS] No active global filters mutate messages[0] directly.")

    # Optional --fix for memories.system_context.enable
    if apply_fix and sys_ctx_enabled:
        if schema_kind != "kv":
            print("  [SKIP] --fix currently supports Open WebUI 0.11+ key/value config schema only.")
        else:
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            backup_path = f"{db_path}.bak-cache-audit-{stamp}"
            conn.close()
            shutil.copy2(db_path, backup_path)
            print(f"[backup] Saved backup to {backup_path}")
            conn = sqlite3.connect(db_path)
            conn.execute(
                "UPDATE config SET value='false' WHERE key='memories.system_context.enable'"
            )
            conn.commit()
            check = conn.execute(
                "SELECT value FROM config WHERE key='memories.system_context.enable'"
            ).fetchone()
            print(f"[fixed] memories.system_context.enable is now: {check[0] if check else 'missing'}")
            print("        Restart Open WebUI for the change to take effect.")

    conn.close()
    print(f"\nSummary: {issues} potential KV cache issue(s) found.")
    return 1 if (issues > 0 and not apply_fix) else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Open WebUI webui.db for KV prefix-cache killers.")
    parser.add_argument("--db", required=True, help="Path to Open WebUI webui.db")
    parser.add_argument(
        "--fix",
        action="store_true",
        help="Safely disable memories.system_context.enable (creates backup first; stop Open WebUI before running)",
    )
    args = parser.parse_args()
    return audit_db(args.db, args.fix)


if __name__ == "__main__":
    raise SystemExit(main())

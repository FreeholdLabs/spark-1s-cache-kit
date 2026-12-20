"""
title: Prefix-Cache-Safe RAG Memory Injector
author: FreeholdLabs (spark-1s-cache-kit)
description: Injects retrieved RAG memory into the latest user turn while persistently
  replaying exact prior injections on earlier user turns of the same chat and deduplicating
  already-seen memories. Keeps messages[0..N-1] 100% byte-identical across turns and
  Open WebUI restarts so LLM KV prefix caches hit ~99%+ instead of re-prefilling from token 0.
version: 1.0.0
required_open_webui_version: 0.5.0
license: MIT
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any

try:
    import aiohttp
except ImportError:  # Allows offline unit testing outside Open WebUI
    aiohttp = None

try:
    from pydantic import BaseModel, Field
except ImportError:  # Allows offline unit testing outside Open WebUI
    class BaseModel:  # type: ignore[no-redef]
        pass

    def Field(default=None, **_kwargs):  # type: ignore[no-redef]
        return default

try:
    from open_webui.utils.auth import create_token
except ImportError:  # Allows offline unit testing outside Open WebUI
    create_token = None


ADDENDUM = (
    "When MEMORY CONTEXT is provided, weave relevant items into your response naturally "
    "and proactively connect relevant details from past context. Do not mention the memory "
    "mechanism itself."
)


class PrefixMemoryStateStore:
    """Bounded, atomic JSON store tracking per-chat injected memory blocks and seen snippets."""

    def __init__(self, state_path: str | None = None, max_chats: int = 250) -> None:
        self._explicit_path = state_path
        self._max_chats = max_chats
        self._state: dict[str, dict[str, Any]] = {}
        self._loaded = False

    def resolve_path(self) -> str:
        if self._explicit_path:
            parent = os.path.dirname(self._explicit_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            return self._explicit_path
        for base in (
            os.environ.get("DATA_DIR"),
            "/app/backend/data",
            "/var/lib/open-webui",
        ):
            if base and os.path.isdir(base):
                d = os.path.join(base, "cache", "functions")
                try:
                    os.makedirs(d, exist_ok=True)
                    return os.path.join(d, "prefix_safe_memory_pins.json")
                except OSError:
                    pass
        return "/tmp/prefix_safe_memory_pins.json"

    def load(self) -> dict[str, dict[str, Any]]:
        if self._loaded:
            return self._state
        self._loaded = True
        try:
            path = self.resolve_path()
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, dict):
                    self._state = data
        except Exception:
            self._state = {}
        return self._state

    def save(self) -> None:
        try:
            if len(self._state) > self._max_chats:
                drop_keys = list(self._state.keys())[: -self._max_chats]
                for key in drop_keys:
                    self._state.pop(key, None)
            path = self.resolve_path()
            tmp = f"{path}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self._state, fh, ensure_ascii=False)
            os.replace(tmp, path)
        except Exception:
            pass


def normalize_doc(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def message_turn_key(idx: int, content: Any) -> str:
    if isinstance(content, list):
        parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        raw = "\n".join(parts)
    else:
        raw = str(content or "")
    digest = hashlib.sha256(raw[:2000].encode("utf-8", errors="ignore")).hexdigest()[:16]
    return f"{idx}:{digest}"


def prepend_memory_block(msg: dict[str, Any], mem_block: str) -> None:
    """Prepend <memory_context> to a user message cleanly for both text and multimodal payloads."""
    if not mem_block:
        return
    content = msg.get("content")
    if isinstance(content, list):
        already = (
            bool(content)
            and isinstance(content[0], dict)
            and content[0].get("type") == "text"
            and str(content[0].get("text", "")).startswith("<memory_context>")
        )
        if not already:
            msg["content"] = [{"type": "text", "text": mem_block}] + content
    else:
        text = str(content or "")
        if not text.startswith("<memory_context>"):
            msg["content"] = f"{mem_block}{text}"


def apply_prefix_safe_memory(
    messages: list[dict[str, Any]],
    chat_id: str | None,
    candidate_docs: list[str],
    store: PrefixMemoryStateStore,
    top_k: int = 4,
    max_doc_chars: int = 600,
    label: str = "RETRIEVED MEMORY",
) -> tuple[list[dict[str, Any]], int]:
    """
    Core pure-Python prefix-preserving injection algorithm.

    1. Replays exact saved <memory_context> blocks onto earlier user turns so messages[0..last_u-1]
       remain 100% byte-identical across turns and Open WebUI restarts.
    2. For the latest user turn, reuses any saved block on regenerate/retry, or builds a new
       <memory_context> containing only deduplicated docs not already shown earlier in the chat.
    Returns (updated_messages, newly_injected_doc_count).
    """
    last_u = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"),
        None,
    )
    if last_u is None:
        return messages, 0

    state = store.load()
    cstate = state.get(chat_id) if chat_id else None
    if not isinstance(cstate, dict):
        cstate = {"turns": {}, "seen": []}
    turns_map: dict[str, str] = cstate.setdefault("turns", {})
    seen_list: list[str] = cstate.setdefault("seen", [])
    seen_set = set(seen_list)

    # Step 1: Replay exact previous injections onto earlier user messages
    for idx in range(last_u):
        if messages[idx].get("role") == "user":
            key = message_turn_key(idx, messages[idx].get("content"))
            prev_block = turns_map.get(key)
            if prev_block:
                prepend_memory_block(messages[idx], prev_block)

    # Step 2: Handle latest user message (idempotent on retry/regenerate)
    last_key = message_turn_key(last_u, messages[last_u].get("content"))
    if last_key in turns_map:
        saved_block = turns_map[last_key]
        if saved_block:
            prepend_memory_block(messages[last_u], saved_block)
        return messages, 0

    # Deduplicate against both current batch and all prior turns of this chat
    new_docs: list[str] = []
    batch_seen = set(seen_set)
    for doc in candidate_docs:
        norm = normalize_doc(doc)[:200]
        if not norm or norm in batch_seen:
            continue
        batch_seen.add(norm)
        new_docs.append(str(doc).strip())
        if len(new_docs) >= top_k:
            break

    if not new_docs:
        if chat_id:
            turns_map[last_key] = ""
            state[chat_id] = cstate
            store.save()
        return messages, 0

    items = "\n".join(f"{i + 1}. {d[:max_doc_chars]}" for i, d in enumerate(new_docs))
    inject = f"{ADDENDUM}\n\n{label}:\n{items}"
    mem_block = f"<memory_context>\n{inject}\n</memory_context>\n\n"
    prepend_memory_block(messages[last_u], mem_block)

    if chat_id:
        turns_map[last_key] = mem_block
        for doc in new_docs:
            norm = normalize_doc(doc)[:200]
            if norm not in seen_set:
                seen_set.add(norm)
                seen_list.append(norm)
        state[chat_id] = cstate
        store.save()

    return messages, len(new_docs)


_DEFAULT_STORE = PrefixMemoryStateStore()


class Filter:
    class Valves(BaseModel):
        priority: int = Field(default=5, description="Filter priority (lower runs first)")
        enabled: bool = Field(default=True, description="Enable prefix-safe RAG memory injection")
        openwebui_base_url: str = Field(
            default="http://127.0.0.1:8080",
            description="Local Open WebUI URL used to query internal retrieval collections",
        )
        collection_ids: str = Field(
            default="",
            description="Comma-separated Open WebUI Knowledge collection UUIDs to query",
        )
        top_k: int = Field(default=4, description="Maximum new memory snippets per turn")
        max_doc_chars: int = Field(default=600, description="Character cap per memory snippet")
        timeout_seconds: float = Field(default=4.0, description="Retrieval HTTP timeout in seconds")

    def __init__(self) -> None:
        self.valves = self.Valves()

    async def _fetch_collection(self, collection_id: str, query: str, token: str) -> list[str]:
        url = f"{self.valves.openwebui_base_url.rstrip('/')}/api/v1/retrieval/query/collection"
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        payload = {"collection_names": [collection_id], "query": query, "k": self.valves.top_k}
        timeout = aiohttp.ClientTimeout(total=self.valves.timeout_seconds)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(url, json=payload, headers=headers) as resp:
                    if resp.status != 200:
                        return []
                    data = await resp.json()
        except Exception:
            return []

        docs = data.get("documents") if isinstance(data, dict) else None
        if isinstance(docs, list) and docs and isinstance(docs[0], list):
            docs = docs[0]
        if not isinstance(docs, list):
            return []
        return [str(x).strip() for x in docs if str(x).strip()]

    async def inlet(
        self,
        body: dict[str, Any],
        __user__: dict[str, Any] | None = None,
        __metadata__: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.valves.enabled or not __user__ or create_token is None:
            return body

        collections = [c.strip() for c in self.valves.collection_ids.split(",") if c.strip()]
        if not collections:
            return body

        messages = body.get("messages") or []
        user_msgs = [m for m in messages if m.get("role") == "user"]
        if not user_msgs:
            return body

        latest_content = user_msgs[-1].get("content", "")
        if isinstance(latest_content, list):
            query = " ".join(
                str(p.get("text", ""))
                for p in latest_content
                if isinstance(p, dict) and p.get("type") == "text"
            )[:2000]
        else:
            query = str(latest_content)[:2000]

        if not query.strip():
            return body

        try:
            token = create_token({"id": __user__["id"]})
            docs: list[str] = []
            for coll_id in collections:
                docs.extend(await self._fetch_collection(coll_id, query, token))

            chat_id = (__metadata__ or {}).get("chat_id")
            updated_msgs, _ = apply_prefix_safe_memory(
                messages=messages,
                chat_id=chat_id,
                candidate_docs=docs,
                store=_DEFAULT_STORE,
                top_k=self.valves.top_k,
                max_doc_chars=self.valves.max_doc_chars,
            )
            body["messages"] = updated_msgs
        except Exception:
            # Never break a chat turn on retrieval errors
            pass
        return body

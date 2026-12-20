"""Unit tests verifying byte-identical KV prefix preservation across turns, retries, and restarts."""

from __future__ import annotations

import copy
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "openwebui")))

from prefix_safe_memory_filter import PrefixMemoryStateStore, apply_prefix_safe_memory


class TestPrefixSafeMemory(unittest.TestCase):
    def test_multi_turn_prefix_remains_byte_identical_across_turns_and_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_file = os.path.join(tmp, "pins.json")
            store = PrefixMemoryStateStore(state_path=state_file)
            chat_id = "chat-test-001"
            sys_msg = {"role": "system", "content": "Static system prompt v1."}

            # Turn 1
            t1_raw = [copy.deepcopy(sys_msg), {"role": "user", "content": "Question one"}]
            t1_out, added1 = apply_prefix_safe_memory(t1_raw, chat_id, ["Fact A", "Fact B"], store)
            self.assertEqual(added1, 2)
            self.assertEqual(t1_out[0]["content"], sys_msg["content"], "messages[0] must never be mutated")
            self.assertIn("Fact A", t1_out[1]["content"])

            # Turn 2: Open WebUI sends raw Turn 1 user message (without injected memory) + Turn 1 assistant + Turn 2 user
            t2_raw = [
                copy.deepcopy(sys_msg),
                {"role": "user", "content": "Question one"},
                {"role": "assistant", "content": "Answer one"},
                {"role": "user", "content": "Question two"},
            ]
            # RAG returns Fact A again (duplicate -> skipped!) + new Fact C
            t2_out, added2 = apply_prefix_safe_memory(t2_raw, chat_id, ["Fact A", "Fact C"], store)
            self.assertEqual(added2, 1)
            # Crucial KV cache invariant: messages[0..1] on Turn 2 MUST equal messages[0..1] sent on Turn 1 byte-for-byte!
            self.assertEqual(t2_out[:2], t1_out[:2])
            self.assertNotIn("Fact A", t2_out[3]["content"])
            self.assertIn("Fact C", t2_out[3]["content"])

            # Simulate Open WebUI process restart with a brand-new store instance reading from disk
            store_after_restart = PrefixMemoryStateStore(state_path=state_file)
            t3_raw = [
                copy.deepcopy(sys_msg),
                {"role": "user", "content": "Question one"},
                {"role": "assistant", "content": "Answer one"},
                {"role": "user", "content": "Question two"},
                {"role": "assistant", "content": "Answer two"},
                {"role": "user", "content": "Question three"},
            ]
            # RAG returns only duplicates -> 0 new tokens injected, yet Turn 1 & Turn 2 blocks replay identically!
            t3_out, added3 = apply_prefix_safe_memory(t3_raw, chat_id, ["Fact A", "Fact C"], store_after_restart)
            self.assertEqual(added3, 0)
            self.assertEqual(t3_out[:4], t2_out[:4])
            self.assertEqual(t3_out[5]["content"], "Question three")

    def test_multimodal_user_message_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PrefixMemoryStateStore(state_path=os.path.join(tmp, "pins.json"))
            msgs = [
                {"role": "system", "content": "Static system prompt."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                        {"type": "text", "text": "Describe this image."},
                    ],
                },
            ]
            out, added = apply_prefix_safe_memory(msgs, "chat-mm-1", ["Visual note"], store)
            self.assertEqual(added, 1)
            self.assertIsInstance(out[1]["content"], list)
            self.assertTrue(out[1]["content"][0]["text"].startswith("<memory_context>"))
            self.assertEqual(out[1]["content"][1]["type"], "image_url")


if __name__ == "__main__":
    unittest.main()

"""HTTP/storage contracts, with actual SQLite commits and no network."""

from __future__ import annotations

from contextlib import closing
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi.testclient import TestClient

from agent_loop_lab import Agent, Message, ModelResponse, build_default_registry
from agent_loop_lab.api import create_app
from agent_loop_lab.async_agent import AsyncAgent
from agent_loop_lab.coordination import SQLiteRequestJournal
from agent_loop_lab.memory import InMemoryConversationStore, SQLiteConversationStore


class LocalModel:
    def respond(self, messages, tools):
        return ModelResponse.final(f"seen={len(messages)}")


class TurnTests(unittest.TestCase):
    payload = {"session_id": "s", "request_id": "first", "message": "hello"}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "sessions.db"

    def client(self, store=None, model=None):
        store = store if store is not None else SQLiteConversationStore(self.path)
        app = create_app(lambda: Agent(model or LocalModel(), build_default_registry()), store=store)
        return TestClient(app, raise_server_exceptions=False)

    def test_failed_journal_write_rolls_back_and_retry_survives_restart(self):
        SQLiteRequestJournal(self.path)
        with self.client() as client, closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TRIGGER reject_result BEFORE INSERT ON request_results
                          BEGIN SELECT RAISE(ABORT, 'interruption'); END""")
            failed = client.post("/v1/chat", json=self.payload)
            self.assertGreaterEqual(failed.status_code, 500)
            self.assertEqual(client.get("/v1/sessions/s").json()["messages"], [])
            db.execute("DROP TRIGGER reject_result")
        with self.client() as client:
            saved = client.post("/v1/chat", json=self.payload).json()
            self.assertEqual(saved["retained_messages"], 2)
        with self.client() as client:
            self.assertEqual(client.post("/v1/chat", json=self.payload).json(), saved)
            different = dict(self.payload, message="other")
            self.assertEqual(client.post("/v1/chat", json=different).status_code, 409)

    def test_delete_and_successful_reset_forget_old_keys_but_replay_reset(self):
        for store in (InMemoryConversationStore(), SQLiteConversationStore(self.path)):
            with self.subTest(store=type(store).__name__), self.client(store) as client:
                old = client.post("/v1/chat", json=self.payload).json()
                self.assertTrue(client.delete("/v1/sessions/s").json()["deleted"])
                fresh = client.post("/v1/chat", json=self.payload).json()
                self.assertNotEqual(fresh["run_id"], old["run_id"])
                reset = dict(self.payload, reset=True, request_id="second")
                one = client.post("/v1/chat", json=reset).json()
                self.assertEqual(one["answer"], "seen=1")
                self.assertEqual(client.post("/v1/chat", json=reset).json(), one)
                again = client.post("/v1/chat", json=self.payload).json()
                self.assertEqual(again["retained_messages"], 4)
                self.assertNotEqual(again["run_id"], fresh["run_id"])

    def test_failed_reset_preserves_old_turn_and_result(self):
        class Broken:
            def respond(self, messages, tools):
                raise RuntimeError("model unavailable")

        with self.client() as client:
            old = client.post("/v1/chat", json=self.payload).json()
        with self.client(model=Broken()) as client:
            reset = dict(self.payload, reset=True, request_id="reset")
            self.assertEqual(client.post("/v1/chat", json=reset).status_code, 502)
            self.assertEqual(len(client.get("/v1/sessions/s").json()["messages"]), 2)
            self.assertEqual(client.post("/v1/chat", json=self.payload).json(), old)

    def test_delete_in_another_worker_rejects_an_inflight_first_turn(self):
        class Interrupted:
            def respond(inner, messages, tools):
                with self.client() as other:
                    other.delete("/v1/sessions/s")
                return ModelResponse.final("late")

        with self.client(model=Interrupted()) as client:
            self.assertEqual(client.post("/v1/chat", json=self.payload).status_code, 409)
            self.assertEqual(client.get("/v1/sessions/s").json()["messages"], [])

    def test_incomplete_async_reset_preserves_replay_and_allows_retry_after_restart(self):
        class Incomplete:
            async def respond(self, messages, tools):
                if failure is not None:
                    raise failure("provider details")
                return ModelResponse.call("calculator", {"expression": "2 + 2"})

        for failure, reason in ((RuntimeError, "model_error"),
                                (TimeoutError, "model_timeout"),
                                (None, "max_steps")):
            with self.subTest(reason=reason):
                payload = dict(self.payload, session_id=reason)
                reset = dict(payload, request_id="reset", message="new", reset=True)
                with self.client() as client:
                    original = client.post("/v1/chat", json=payload).json()
                app = create_app(
                    lambda: AsyncAgent(Incomplete(), build_default_registry(), max_steps=1),
                    store=SQLiteConversationStore(self.path),
                )
                with TestClient(app) as client:
                    failed = client.post("/v1/chat", json=reset)
                    self.assertEqual(failed.json()["stop_reason"], reason)
                    self.assertEqual(failed.json()["retained_messages"], 2)
                    self.assertNotIn("provider details", failed.text)
                with self.client() as client:
                    self.assertEqual(client.post("/v1/chat", json=payload).json(), original)
                    history = client.get(f"/v1/sessions/{reason}").json()["messages"]
                    self.assertEqual([m["content"] for m in history], ["hello", "seen=1"])
                    recovered = client.post("/v1/chat", json=reset).json()
                    self.assertEqual(recovered["stop_reason"], "final_answer")
                    self.assertEqual(client.post("/v1/chat", json=reset).json(), recovered)

    def test_append_reads_history_only_once(self):
        class Measured(SQLiteConversationStore):
            decodes = 0

            def _decode_message(self, data):
                self.decodes += 1
                return super()._decode_message(data)

        store = Measured(self.path)
        store.save("s", [Message("user", "u"), Message("assistant", "a")] * 50)
        with self.client(store) as client:
            result = client.post("/v1/chat", json=self.payload).json()
            self.assertEqual(result["retained_messages"], 102)
            self.assertLessEqual(store.decodes, 102)

    def test_conflicting_worker_cannot_append_a_duplicate_turn(self):
        class Race:
            def respond(inner, messages, tools):
                with self.client() as other:
                    inner.winner = other.post("/v1/chat", json=self.payload).json()
                return ModelResponse.final("late")

        model = Race()
        with self.client(model=model) as client:
            self.assertEqual(client.post("/v1/chat", json=self.payload).status_code, 409)
            self.assertEqual(client.post("/v1/chat", json=self.payload).json(), model.winner)
            self.assertEqual(len(client.get("/v1/sessions/s").json()["messages"]), 2)

    def test_rejects_separate_databases_instead_of_a_partial_commit(self):
        store = SQLiteConversationStore(self.path)
        journal = SQLiteRequestJournal(self.path.with_name("other.db"))
        with self.assertRaisesRegex(ValueError, "same database"):
            create_app(lambda: Agent(LocalModel(), build_default_registry()),
                       store=store, request_journal=journal)

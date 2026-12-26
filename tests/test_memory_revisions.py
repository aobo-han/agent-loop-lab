from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import sqlite3
import sys
import tempfile
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_loop_lab import long_term_memory as memory


START = "2026-12-01T00:00:00+00:00"
BEFORE = "2026-12-14T23:59:59+00:00"
EFFECTIVE = "2026-12-15T00:00:00+00:00"
AFTER = "2026-12-15T00:00:01+00:00"
EXPIRY = "2026-12-20T00:00:00+00:00"


class RevisionContract:
    def seed(self, **changes):
        record = memory.MemoryRecord(
            "owner", "fact", "pickup gate two", memory_id="gate",
            source_event_ids=("event-original",), created_at=START,
            expires_at=EXPIRY,
        )
        return self.store.remember(replace(record, **changes))

    def revise(self, **changes):
        args = dict(content="pickup gate three", effective_at=EFFECTIVE,
                    source_event_ids=("event-correction",))
        args.update(changes)
        return self.store.revise("owner", "gate", **args)

    def test_future_revision_preserves_old_value_until_exact_boundary(self):
        original = self.seed()
        revised = self.revise()
        before = self.store.search("owner", "pickup", as_of=BEFORE)
        at = self.store.search("owner", "pickup", as_of=EFFECTIVE)
        after = self.store.search("owner", "pickup", as_of=AFTER)
        self.assertEqual([r.memory_id for r in before], [original.memory_id])
        self.assertEqual([r.memory_id for r in at], [revised.memory_id])
        self.assertEqual(after, at)
        self.assertNotEqual(revised.memory_id, original.memory_id)
        self.assertEqual(revised.supersedes_id, original.memory_id)
        self.assertEqual(revised.valid_from, EFFECTIVE)
        self.assertEqual(before[0].expires_at, EFFECTIVE)

    def test_correction_keeps_unrelated_fact_and_old_provenance(self):
        self.seed()
        unrelated = self.store.remember(memory.MemoryRecord(
            "owner", "fact", "pickup window remains two to four", memory_id="window",
            source_event_ids=("event-window",), created_at=START,
        ))
        revised = self.revise()
        visible = {r.memory_id: r for r in self.store.list("owner", as_of=EFFECTIVE)}
        self.assertEqual(visible[unrelated.memory_id], unrelated)
        self.assertEqual(visible[revised.memory_id].source_event_ids, ("event-correction",))
        old = self.store.get("owner", "gate")
        self.assertEqual(old.content, "pickup gate two")
        self.assertEqual(old.source_event_ids, ("event-original",))

    def test_inherited_expiry_is_half_open_and_never_extended(self):
        self.seed()
        revised = self.revise()
        self.assertEqual(revised.expires_at, EXPIRY)
        self.assertEqual(self.store.list("owner", as_of=EXPIRY), ())
        self.assertEqual(self.store.list("owner", as_of="2026-12-19T23:59:59Z"), (revised,))

    def test_timezone_offsets_are_compared_as_instants(self):
        self.seed()
        revised = self.revise(effective_at="2026-12-15T08:00:00+08:00")
        self.assertEqual(self.store.search("owner", "pickup", as_of=EFFECTIVE), (revised,))
        self.assertEqual(self.store.search("owner", "pickup", as_of="2026-12-14T19:00:00-05:00"), (revised,))
        self.assertEqual(self.store.search("owner", "pickup", as_of=BEFORE)[0].memory_id, "gate")

    def test_default_now_and_explicit_as_of_agree(self):
        self.seed()
        with patch.object(memory, "_utc_now", return_value=EFFECTIVE):
            revised = self.revise(effective_at=None)
            self.assertEqual(self.store.search("owner", "pickup"), (revised,))
            self.assertEqual(self.store.list("owner"), self.store.list("owner", as_of=EFFECTIVE))

    def test_duplicate_or_stale_predecessor_cannot_fork(self):
        self.seed()
        revised = self.revise()
        with self.assertRaises(memory.MemoryRevisionConflictError):
            self.revise(content="pickup gate four")
        self.assertEqual(self.store.list("owner", as_of=EFFECTIVE), (revised,))

    def test_chained_future_revisions_keep_each_interval(self):
        self.seed()
        revised = self.revise()
        later = self.store.revise("owner", revised.memory_id, content="pickup gate four",
                                  effective_at="2026-12-17T00:00:00Z")
        self.assertEqual(self.store.list("owner", as_of=BEFORE)[0].memory_id, "gate")
        self.assertEqual(self.store.list("owner", as_of=EFFECTIVE)[0].memory_id, revised.memory_id)
        self.assertEqual(self.store.list("owner", as_of="2026-12-17T00:00:00Z"), (later,))
        self.assertEqual(later.expires_at, EXPIRY)

    def test_rejects_invalid_or_out_of_interval_revision_without_mutation(self):
        original = self.seed()
        for effective in ("2026-11-30T23:59:59Z", EXPIRY, "2026-12-21T00:00:00Z", "2026-12-15T00:00:00"):
            with self.subTest(effective=effective), self.assertRaises(ValueError):
                self.revise(effective_at=effective)
            self.assertEqual(self.store.get("owner", "gate"), original)
        with self.assertRaises(ValueError):
            self.revise(content=" ")
        self.assertEqual(self.store.get("owner", "gate"), original)

    def test_owner_scope_applies_to_revisions_and_audit(self):
        original = self.seed()
        with self.assertRaises(memory.MemoryRevisionConflictError):
            self.store.revise("other", "gate", content="wrong owner", effective_at=EFFECTIVE)
        self.assertIsNone(self.store.get("other", "gate"))
        self.assertEqual(self.store.get("owner", "gate"), original)
        other = self.store.remember(memory.MemoryRecord("other", "fact", "other gate", memory_id="gate", created_at=START))
        self.revise()
        self.assertEqual(self.store.get("other", "gate"), other)

    def test_explicit_future_initial_memory_is_not_visible_early(self):
        future = self.seed(valid_from=EFFECTIVE)
        self.assertEqual(self.store.list("owner", as_of=BEFORE), ())
        self.assertEqual(self.store.list("owner", as_of=EFFECTIVE), (future,))

    def test_equal_start_correction_retains_auditable_empty_old_interval(self):
        self.seed(valid_from=EFFECTIVE)
        revised = self.revise()
        old = self.store.get("owner", "gate")
        self.assertEqual(old.valid_from, old.expires_at)
        self.assertEqual(self.store.list("owner", as_of=EFFECTIVE), (revised,))

    def test_no_implicit_inheritance_of_new_evidence(self):
        self.seed()
        revised = self.revise(source_event_ids=())
        self.assertEqual(revised.source_event_ids, ())
        self.assertEqual(self.store.get("owner", "gate").source_event_ids, ("event-original",))

    def test_concurrent_revision_has_one_success_and_one_conflict(self):
        self.seed()
        ready = Barrier(2)

        def worker(content):
            ready.wait(timeout=3)
            try:
                return self.revise(content=content)
            except memory.MemoryRevisionConflictError:
                return "conflict"

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(worker, ("pickup gate three", "pickup gate four")))
        self.assertEqual(results.count("conflict"), 1)
        self.assertEqual(len(self.store.list("owner", as_of=EFFECTIVE)), 1)

    def test_naive_as_of_is_rejected_even_for_empty_store(self):
        with self.assertRaises(ValueError):
            self.store.list("owner", as_of="2026-12-15T00:00:00")

    def test_new_links_cannot_be_forged_through_remember(self):
        self.seed()
        with self.assertRaises(ValueError):
            self.store.remember(memory.MemoryRecord("owner", "fact", "forged", supersedes_id="gate"))

    def test_id_collision_rolls_back_without_overwriting_unrelated_fact(self):
        original = self.seed()
        unrelated = self.store.remember(memory.MemoryRecord("owner", "fact", "unchanged", memory_id="other", created_at=START))
        with patch.object(memory, "uuid4", return_value=SimpleNamespace(hex="other")):
            with self.assertRaises(memory.MemoryRevisionConflictError):
                self.revise()
        self.assertEqual(self.store.get("owner", "gate"), original)
        self.assertEqual(self.store.get("owner", "other"), unrelated)

    def test_deleted_predecessor_id_cannot_be_reused_to_forge_lineage(self):
        self.seed()
        revised = self.revise()
        self.assertTrue(self.store.forget("owner", "gate"))
        with self.assertRaises(ValueError):
            self.store.remember(memory.MemoryRecord("owner", "fact", "unrelated replacement", memory_id="gate"))
        self.assertIsNone(self.store.get("owner", "gate"))
        self.assertEqual(self.store.get("owner", revised.memory_id), revised)
        # Lineage is owner-scoped; another owner's same identifier is unrelated.
        other = self.store.remember(memory.MemoryRecord("other", "fact", "other fact", memory_id="gate"))
        self.assertEqual(self.store.get("other", "gate"), other)

    def test_deleting_current_revision_does_not_resurrect_old_value(self):
        self.seed()
        revised = self.revise()
        self.assertTrue(self.store.forget("owner", revised.memory_id))
        self.assertEqual(self.store.list("owner", as_of=AFTER), ())
        self.assertEqual(self.store.list("owner", as_of=BEFORE)[0].memory_id, "gate")


class InMemoryRevisionTests(RevisionContract, unittest.TestCase):
    def setUp(self):
        self.store = memory.InMemoryLongTermMemoryStore()

    def test_revision_does_not_silently_evict_history_at_capacity(self):
        self.store = memory.InMemoryLongTermMemoryStore(max_memories=1)
        original = self.seed()
        with self.assertRaises(ValueError):
            self.revise()
        self.assertEqual(self.store.get("owner", "gate"), original)


class SQLiteRevisionTests(RevisionContract, unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "memory.db"
        self.store = memory.SQLiteLongTermMemoryStore(self.path)

    def test_revision_survives_store_recreation(self):
        self.seed()
        revised = self.revise()
        reloaded = memory.SQLiteLongTermMemoryStore(self.path)
        self.assertEqual(reloaded.list("owner", as_of=EFFECTIVE), (revised,))
        self.assertEqual(reloaded.get("owner", "gate").source_event_ids, ("event-original",))

    def test_legacy_schema_migrates_without_losing_records(self):
        legacy_path = Path(self.directory.name) / "legacy.db"
        with closing(sqlite3.connect(legacy_path)) as connection:
            connection.execute("""CREATE TABLE long_term_memories (
                memory_id TEXT NOT NULL, owner_id TEXT NOT NULL, category TEXT NOT NULL,
                content TEXT NOT NULL, source_event_ids TEXT NOT NULL, confidence REAL NOT NULL,
                created_at TEXT NOT NULL, expires_at TEXT, PRIMARY KEY(owner_id, memory_id))""")
            connection.execute("INSERT INTO long_term_memories VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                               ("gate", "owner", "fact", "pickup gate two", "event-original", 0.7, START, EXPIRY))
            connection.commit()
        upgraded = memory.SQLiteLongTermMemoryStore(legacy_path)
        old = upgraded.get("owner", "gate")
        self.assertEqual(old.source_event_ids, ("event-original",))
        self.assertEqual(old.confidence, 0.7)
        self.assertIsNone(old.valid_from)
        self.assertIsNone(old.supersedes_id)
        revised = upgraded.revise("owner", "gate", content="pickup gate three", effective_at=EFFECTIVE)
        self.assertEqual(memory.SQLiteLongTermMemoryStore(legacy_path).list("owner", as_of=EFFECTIVE), (revised,))

    def test_concurrent_legacy_migration_is_serialized(self):
        legacy_path = Path(self.directory.name) / "concurrent-legacy.db"
        with closing(sqlite3.connect(legacy_path)) as connection:
            connection.execute("""CREATE TABLE long_term_memories (
                memory_id TEXT NOT NULL, owner_id TEXT NOT NULL, category TEXT NOT NULL,
                content TEXT NOT NULL, source_event_ids TEXT NOT NULL, confidence REAL NOT NULL,
                created_at TEXT NOT NULL, expires_at TEXT, PRIMARY KEY(owner_id, memory_id))""")
            connection.execute("INSERT INTO long_term_memories VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                               ("gate", "owner", "fact", "pickup gate two", "event-original", 0.7, START, EXPIRY))
            connection.commit()
        ready = Barrier(2)

        def migrate(_):
            ready.wait(timeout=3)
            return memory.SQLiteLongTermMemoryStore(legacy_path).get("owner", "gate")

        with ThreadPoolExecutor(max_workers=2) as pool:
            records = list(pool.map(migrate, range(2)))
        self.assertEqual(records[0], records[1])
        self.assertEqual(records[0].content, "pickup gate two")

    def test_connection_is_closed_when_wal_initialization_fails(self):
        connection = MagicMock()
        connection.execute.side_effect = sqlite3.OperationalError("permission denied")
        with patch.object(memory.sqlite3, "connect", return_value=connection):
            with self.assertRaises(sqlite3.OperationalError):
                with self.store._connect():
                    self.fail("connection setup should fail")
        connection.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()

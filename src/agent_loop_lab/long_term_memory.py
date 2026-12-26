"""Owner-scoped memory with explicit revisions and half-open validity intervals."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
from threading import RLock
from time import monotonic, sleep
from typing import Iterator, Protocol, Sequence
from uuid import uuid4


MEMORY_CATEGORIES = frozenset({"fact", "preference", "goal", "constraint", "summary"})
_MEMORY_COLUMNS = (
    "memory_id, owner_id, category, content, source_event_ids, "
    "confidence, created_at, expires_at, valid_from, supersedes_id"
)


class MemoryRevisionConflictError(ValueError):
    """The requested predecessor is missing or already has a successor."""


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    owner_id: str
    category: str
    content: str
    memory_id: str = ""
    source_event_ids: tuple[str, ...] = ()
    confidence: float = 1.0
    created_at: str = ""
    expires_at: str | None = None
    # None preserves legacy records: their validity starts at created_at.
    valid_from: str | None = None
    supersedes_id: str | None = None

    def __post_init__(self) -> None:
        _validate_owner(self.owner_id)
        if self.category not in MEMORY_CATEGORIES:
            raise ValueError(f"category must be one of: {', '.join(sorted(MEMORY_CATEGORIES))}")
        if not self.content.strip() or len(self.content) > 2_000:
            raise ValueError("content must contain 1-2000 characters")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if self.memory_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", self.memory_id):
            raise ValueError("memory_id must contain 1-64 letters, digits, _ or -")
        if len(self.source_event_ids) > 20:
            raise ValueError("source_event_ids cannot contain more than 20 items")
        if any(
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", event_id)
            for event_id in self.source_event_ids
        ):
            raise ValueError("source_event_ids contain an invalid identifier")
        if self.created_at:
            _parse_timestamp(self.created_at)
        if self.expires_at is not None:
            _parse_timestamp(self.expires_at)
        if self.valid_from is not None:
            start = _parse_timestamp(self.valid_from)
            if self.expires_at is not None and start > _parse_timestamp(self.expires_at):
                raise ValueError("valid_from must not be after expires_at")
        if self.supersedes_id is not None:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", self.supersedes_id):
                raise ValueError("supersedes_id must contain 1-64 letters, digits, _ or -")
            if self.supersedes_id == self.memory_id:
                raise ValueError("a memory cannot supersede itself")

    def normalized(self) -> "MemoryRecord":
        return replace(
            self,
            content=self.content.strip(),
            memory_id=self.memory_id or uuid4().hex,
            source_event_ids=tuple(self.source_event_ids),
            created_at=self.created_at or _utc_now(),
        )

    def render(self) -> str:
        return f"[{self.category}; confidence={self.confidence:.2f}] {self.content}"


class LongTermMemoryStore(Protocol):
    def remember(self, record: MemoryRecord) -> MemoryRecord: ...

    def get(self, owner_id: str, memory_id: str) -> MemoryRecord | None: ...

    def revise(
        self, owner_id: str, memory_id: str, *, content: str,
        effective_at: str | None = None, source_event_ids: Sequence[str] = (),
    ) -> MemoryRecord: ...

    def search(
        self, owner_id: str, query: str, *, limit: int = 5, as_of: str | None = None,
    ) -> tuple[MemoryRecord, ...]: ...

    def list(
        self, owner_id: str, *, limit: int = 20, as_of: str | None = None,
    ) -> tuple[MemoryRecord, ...]: ...

    def forget(self, owner_id: str, memory_id: str) -> bool: ...


class InMemoryLongTermMemoryStore:
    def __init__(self, *, max_memories: int = 10_000) -> None:
        if max_memories < 1:
            raise ValueError("max_memories must be positive")
        self._max_memories = max_memories
        self._records: OrderedDict[tuple[str, str], MemoryRecord] = OrderedDict()
        self._lock = RLock()

    def remember(self, record: MemoryRecord) -> MemoryRecord:
        _require_new_memory(record)
        normalized = record.normalized()
        with self._lock:
            key = (normalized.owner_id, normalized.memory_id)
            if key in self._records:
                raise ValueError(f"memory already exists: {normalized.memory_id}")
            if any(record.owner_id == normalized.owner_id and record.supersedes_id == normalized.memory_id
                   for record in self._records.values()):
                raise ValueError("memory id is still referenced by a revision")
            self._records[key] = normalized
            while len(self._records) > self._max_memories:
                self._records.popitem(last=False)
        return normalized

    def get(self, owner_id: str, memory_id: str) -> MemoryRecord | None:
        """Read an explicit version, including inactive versions, for audit."""
        _validate_owner(owner_id)
        with self._lock:
            return self._records.get((owner_id, memory_id))

    def revise(
        self, owner_id: str, memory_id: str, *, content: str,
        effective_at: str | None = None, source_event_ids: Sequence[str] = (),
    ) -> MemoryRecord:
        """Replace one version at a specified instant without rewriting other facts."""
        _validate_owner(owner_id)
        with self._lock:
            original = self._records.get((owner_id, memory_id))
            if original is None:
                raise MemoryRevisionConflictError("revision predecessor does not exist")
            if any(record.owner_id == owner_id and record.supersedes_id == memory_id
                   for record in self._records.values()):
                raise MemoryRevisionConflictError("revision predecessor already has a successor")
            if len(self._records) >= self._max_memories:
                raise ValueError("revision would exceed memory capacity; no records were evicted")
            closed, revised = _prepare_revision(original, content, effective_at, source_event_ids)
            if (owner_id, revised.memory_id) in self._records:
                raise MemoryRevisionConflictError("new revision id already exists")
            self._records[(owner_id, memory_id)] = closed
            self._records[(owner_id, revised.memory_id)] = revised
        return revised

    def search(
        self, owner_id: str, query: str, *, limit: int = 5, as_of: str | None = None,
    ) -> tuple[MemoryRecord, ...]:
        _validate_limit(limit)
        _validate_owner(owner_id)
        with self._lock:
            records = tuple(self._records.values())
        return _rank(records, owner_id, query, limit, as_of=as_of)

    def list(
        self, owner_id: str, *, limit: int = 20, as_of: str | None = None,
    ) -> tuple[MemoryRecord, ...]:
        return self.search(owner_id, "", limit=limit, as_of=as_of)

    def forget(self, owner_id: str, memory_id: str) -> bool:
        _validate_owner(owner_id)
        with self._lock:
            key = (owner_id, memory_id)
            record = self._records.get(key)
            if record is None:
                return False
            del self._records[key]
            return True


class SQLiteLongTermMemoryStore:
    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        self._initialize()

    def remember(self, record: MemoryRecord) -> MemoryRecord:
        _require_new_memory(record)
        normalized = record.normalized()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            reference = connection.execute(
                "SELECT 1 FROM long_term_memories WHERE owner_id = ? AND supersedes_id = ?",
                (normalized.owner_id, normalized.memory_id),
            ).fetchone()
            if reference is not None:
                raise ValueError("memory id is still referenced by a revision")
            try:
                self._insert(connection, normalized)
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"memory already exists: {normalized.memory_id}") from exc
        return normalized

    def get(self, owner_id: str, memory_id: str) -> MemoryRecord | None:
        _validate_owner(owner_id)
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT {_MEMORY_COLUMNS} FROM long_term_memories WHERE owner_id = ? AND memory_id = ?",
                (owner_id, memory_id),
            ).fetchone()
        return self._decode(row) if row is not None else None

    def revise(
        self, owner_id: str, memory_id: str, *, content: str,
        effective_at: str | None = None, source_event_ids: Sequence[str] = (),
    ) -> MemoryRecord:
        _validate_owner(owner_id)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                f"SELECT {_MEMORY_COLUMNS} FROM long_term_memories WHERE owner_id = ? AND memory_id = ?",
                (owner_id, memory_id),
            ).fetchone()
            if row is None:
                raise MemoryRevisionConflictError("revision predecessor does not exist")
            successor = connection.execute(
                "SELECT 1 FROM long_term_memories WHERE owner_id = ? AND supersedes_id = ?",
                (owner_id, memory_id),
            ).fetchone()
            if successor is not None:
                raise MemoryRevisionConflictError("revision predecessor already has a successor")
            closed, revised = _prepare_revision(self._decode(row), content, effective_at, source_event_ids)
            connection.execute(
                "UPDATE long_term_memories SET expires_at = ? WHERE owner_id = ? AND memory_id = ?",
                (closed.expires_at, owner_id, memory_id),
            )
            try:
                self._insert(connection, revised)
            except sqlite3.IntegrityError as exc:
                raise MemoryRevisionConflictError("new revision id or successor already exists") from exc
        return revised

    def search(
        self, owner_id: str, query: str, *, limit: int = 5, as_of: str | None = None,
    ) -> tuple[MemoryRecord, ...]:
        _validate_limit(limit)
        _validate_owner(owner_id)
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT {_MEMORY_COLUMNS} FROM long_term_memories WHERE owner_id = ?",
                (owner_id,),
            ).fetchall()
        records = tuple(self._decode(row) for row in rows)
        return _rank(records, owner_id, query, limit, as_of=as_of)

    def list(
        self, owner_id: str, *, limit: int = 20, as_of: str | None = None,
    ) -> tuple[MemoryRecord, ...]:
        return self.search(owner_id, "", limit=limit, as_of=as_of)

    def forget(self, owner_id: str, memory_id: str) -> bool:
        _validate_owner(owner_id)
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM long_term_memories WHERE owner_id = ? AND memory_id = ?",
                (owner_id, memory_id),
            )
        return cursor.rowcount > 0

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS long_term_memories (
                    memory_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source_event_ids TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT,
                    valid_from TEXT,
                    supersedes_id TEXT,
                    PRIMARY KEY (owner_id, memory_id)
                )
                """
            )
            # Nullable additive columns preserve every V0.10/V0.11 record.
            columns = {row[1] for row in connection.execute("PRAGMA table_info(long_term_memories)")}
            if "valid_from" not in columns:
                connection.execute("ALTER TABLE long_term_memories ADD COLUMN valid_from TEXT")
            if "supersedes_id" not in columns:
                connection.execute("ALTER TABLE long_term_memories ADD COLUMN supersedes_id TEXT")
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_owner ON long_term_memories(owner_id)"
            )
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_successor "
                "ON long_term_memories(owner_id, supersedes_id) WHERE supersedes_id IS NOT NULL"
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self._path, timeout=5.0)
        try:
            # Two first-openers can race when converting a legacy DELETE-mode
            # database to WAL. SQLite may report BUSY immediately for this
            # pragma rather than honoring the regular busy timeout.
            deadline = monotonic() + 5.0
            while True:
                try:
                    connection.execute("PRAGMA journal_mode = WAL")
                    break
                except sqlite3.OperationalError as exc:
                    if not any(word in str(exc).lower() for word in ("locked", "busy")) or monotonic() >= deadline:
                        raise
                    sleep(0.01)
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _insert(connection: sqlite3.Connection, record: MemoryRecord) -> None:
        connection.execute(
            f"INSERT INTO long_term_memories({_MEMORY_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (record.memory_id, record.owner_id, record.category, record.content,
             "\n".join(record.source_event_ids), record.confidence, record.created_at,
             record.expires_at, record.valid_from, record.supersedes_id),
        )

    @staticmethod
    def _decode(row: Sequence[object]) -> MemoryRecord:
        source_ids = tuple(str(row[4]).splitlines()) if row[4] else ()
        return MemoryRecord(
            memory_id=str(row[0]),
            owner_id=str(row[1]),
            category=str(row[2]),
            content=str(row[3]),
            source_event_ids=source_ids,
            confidence=float(row[5]),
            created_at=str(row[6]),
            expires_at=str(row[7]) if row[7] is not None else None,
            valid_from=str(row[8]) if row[8] is not None else None,
            supersedes_id=str(row[9]) if row[9] is not None else None,
        )


def _rank(
    records: Sequence[MemoryRecord],
    owner_id: str,
    query: str,
    limit: int,
    *,
    as_of: str | None = None,
) -> tuple[MemoryRecord, ...]:
    now = _parse_timestamp(_utc_now() if as_of is None else as_of)
    live = [
        record
        for record in records
        if record.owner_id == owner_id
        and _parse_timestamp(record.valid_from or record.created_at) <= now
        and (record.expires_at is None or _parse_timestamp(record.expires_at) > now)
    ]
    # Keep individual Han characters searchable alongside Unicode words.
    spaced = re.sub(r"([\u4e00-\u9fff])", r" \1 ", query.casefold())
    terms = set(re.findall(r"\w+", spaced))

    def score(record: MemoryRecord) -> tuple[float, datetime, str]:
        haystack = f"{record.category} {record.content}".casefold()
        matches = sum(term in haystack for term in terms)
        return (matches * record.confidence, _parse_timestamp(record.created_at), record.memory_id)

    if query.strip():
        live = [record for record in live if score(record)[0] > 0]
    live.sort(key=score, reverse=True)
    return tuple(live[:limit])


def _require_new_memory(record: MemoryRecord) -> None:
    if record.supersedes_id is not None:
        raise ValueError("use revise() to create a linked memory version")


def _prepare_revision(
    original: MemoryRecord, content: str, effective_at: str | None,
    source_event_ids: Sequence[str],
) -> tuple[MemoryRecord, MemoryRecord]:
    effective = _parse_timestamp(_utc_now() if effective_at is None else effective_at)
    start = _parse_timestamp(original.valid_from or original.created_at)
    if effective < start:
        raise ValueError("revision cannot take effect before its predecessor")
    if original.expires_at is not None and effective >= _parse_timestamp(original.expires_at):
        raise ValueError("revision must take effect before its predecessor expires")
    effective_text = effective.isoformat()
    revised = MemoryRecord(
        owner_id=original.owner_id, category=original.category, content=content,
        source_event_ids=tuple(source_event_ids), confidence=original.confidence,
        expires_at=original.expires_at, valid_from=effective_text,
        supersedes_id=original.memory_id,
    ).normalized()
    return replace(original, expires_at=effective_text), revised


def _validate_owner(owner_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", owner_id):
        raise ValueError("owner_id must contain 1-64 letters, digits, _ or -")


def _validate_limit(limit: int) -> None:
    if not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamps must include a timezone")
    return parsed.astimezone(timezone.utc)

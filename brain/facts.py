"""Durable user facts persisted in the local Vess database."""

from __future__ import annotations

import hashlib
import queue
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


_FACT_KEY = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_MAX_FACT_VALUE_CHARS = 240
_SENSITIVE_KEY_PARTS = (
    "password",
    "passcode",
    "api_key",
    "token",
    "secret",
    "credential",
    "social_security",
    "ssn",
    "credit_card",
    "debit_card",
    "bank_account",
    "routing_number",
    "medical",
    "diagnosis",
    "medication",
    "religion",
    "political",
    "sexual",
    "race",
    "ethnicity",
)
_SENSITIVE_SOURCE_PHRASES = tuple(part.replace("_", " ") for part in _SENSITIVE_KEY_PARTS)
_STOP_WORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "do",
    "does",
    "i",
    "is",
    "it",
    "me",
    "my",
    "of",
    "s",
    "the",
    "to",
    "what",
    "you",
}
_BROAD_MEMORY_PHRASES = (
    "remember about me",
    "remember about myself",
    "what do you remember",
    "what do you know about me",
    "what do you know about myself",
)
_DIRECT_MEMORY_TOPIC_WORDS = {
    "address",
    "age",
    "birthday",
    "birthdate",
    "cat",
    "city",
    "color",
    "colour",
    "dog",
    "drink",
    "favorite",
    "food",
    "job",
    "location",
    "name",
    "nickname",
    "pet",
    "preference",
    "project",
    "pronouns",
    "school",
    "shirt",
    "size",
    "state",
    "work",
}


@dataclass(frozen=True)
class FactCandidate:
    key: str
    value: str


@dataclass(frozen=True)
class DurableFact:
    key: str
    value: str
    source_text: str
    created_at: float
    updated_at: float


@dataclass(frozen=True)
class MemoryRequest:
    action: str
    subject: str


@dataclass(frozen=True)
class ForgetResult:
    status: str
    facts: tuple[DurableFact, ...]


class FactMemory:
    """Extract and persist explicit user facts without blocking conversation delivery."""

    def __init__(
        self,
        path: Path,
        extractor: Callable[[str, tuple[str, ...]], list[FactCandidate]],
        *,
        event_callback: Callable[[str, dict[str, object]], None] | None = None,
    ) -> None:
        self._path = path
        self._extractor = extractor
        self._event_callback = event_callback
        self._queue: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        self._closed = False
        self._ensure_schema()
        self._thread = threading.Thread(
            target=self._run,
            name="fact-memory",
            daemon=True,
        )
        self._thread.start()

    def remember(self, text: str) -> None:
        """Queue one user utterance for background durable-fact extraction."""
        clean = text.strip()
        if not clean or self._closed:
            return
        self._queue.put(clean)

    def extract_explicit(self, text: str) -> list[FactCandidate]:
        """Extract validated candidates for an explicit remember request."""
        clean = text.strip()
        if not clean or self._closed or _contains_sensitive_source(clean):
            return []
        deterministic = _deterministic_explicit_candidate(clean)
        if deterministic is not None:
            return [deterministic]
        try:
            candidates = _validated_candidates(
                self._extractor(clean, self.known_keys())
            )
        except Exception:
            candidates = []
        if candidates:
            return candidates
        if not _is_durable_note(clean):
            return []
        digest = hashlib.blake2s(
            _normalize_text(clean).encode("utf-8"),
            digest_size=6,
        ).hexdigest()
        return _validated_candidates([FactCandidate(f"note_{digest}", clean)])

    def store_candidates(
        self,
        source_text: str,
        candidates: list[FactCandidate],
    ) -> list[DurableFact]:
        """Synchronously persist validated candidates and return committed facts."""
        clean_source = source_text.strip()
        if not clean_source or self._closed:
            return []
        with closing(sqlite3.connect(self._path, timeout=1.0)) as connection:
            facts = _store_candidates(connection, clean_source, candidates)
            connection.commit()
        return facts

    def known_keys(self) -> tuple[str, ...]:
        """Return stable fact keys for extraction updates and diagnostics."""
        try:
            with closing(sqlite3.connect(self._path, timeout=1.0)) as connection:
                rows = connection.execute(
                    "SELECT key FROM facts ORDER BY key"
                ).fetchall()
        except sqlite3.Error:
            return ()
        return tuple(str(row[0]) for row in rows)

    def relevant_facts(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> list[DurableFact]:
        """Return only query-relevant facts, with recent fallback for memory questions."""
        if limit <= 0:
            return []
        try:
            with closing(sqlite3.connect(self._path, timeout=1.0)) as connection:
                facts = _read_facts(connection)
        except sqlite3.Error:
            return []
        return _relevant_facts(facts, query, limit=limit)

    def list_facts(self, *, limit: int = 5) -> list[DurableFact]:
        """Return the most recently updated durable facts for explicit inspection."""
        if limit <= 0:
            return []
        try:
            with closing(sqlite3.connect(self._path, timeout=1.0)) as connection:
                facts = _read_facts(connection)
        except sqlite3.Error:
            return []
        return sorted(facts, key=lambda fact: fact.updated_at, reverse=True)[:limit]

    def direct_recall(self, query: str, *, limit: int = 5) -> list[DurableFact]:
        """Read direct-answer facts while preserving database failure evidence."""
        if limit <= 0:
            return []
        with closing(sqlite3.connect(self._path, timeout=1.0)) as connection:
            facts = _read_facts(connection)
        return _relevant_facts(facts, query, limit=limit)

    def forget_relevant(self, query: str) -> ForgetResult:
        """Delete one unambiguous matching fact and refuse broad destructive requests."""
        clean_query = query.strip()
        if not clean_query or self._closed:
            return ForgetResult("not_found", ())
        with closing(sqlite3.connect(self._path, timeout=1.0)) as connection:
            facts = _read_facts(connection)
            matches = _relevant_facts(facts, clean_query, limit=2)
            if not matches:
                return ForgetResult("not_found", ())

            normalized_query = _normalize_text(clean_query)
            exact = [
                fact
                for fact in matches
                if _normalize_text(fact.key.replace("_", " ")) in normalized_query
            ]
            if len(exact) == 1:
                matches = exact
            elif len(matches) != 1:
                return ForgetResult("ambiguous", ())

            forgotten = matches[0]
            connection.execute("DELETE FROM facts WHERE key = ?", (forgotten.key,))
            connection.commit()
        return ForgetResult("forgotten", (forgotten,))

    def close(self) -> None:
        """Drain extraction work before shutdown."""
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join()

    def _ensure_schema(self) -> None:
        with closing(sqlite3.connect(self._path, timeout=1.0)) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    source_text TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            connection.commit()

    def _run(self) -> None:
        connection = sqlite3.connect(self._path, timeout=1.0)
        try:
            while True:
                text = self._queue.get()
                if text is None:
                    return
                try:
                    known = tuple(
                        str(row[0])
                        for row in connection.execute(
                            "SELECT key FROM facts ORDER BY key"
                        ).fetchall()
                    )
                    candidates = self._extractor(text, known)
                    stored = _store_candidates(connection, text, candidates)
                    connection.commit()
                    if stored:
                        self._notify(
                            "durable_memory_stored",
                            {
                                "source": "background",
                                "keys": [fact.key for fact in stored],
                                "count": len(stored),
                            },
                        )
                except Exception as error:
                    connection.rollback()
                    self._notify(
                        "durable_memory_error",
                        {"stage": "background", "error": str(error)},
                    )
        finally:
            connection.close()

    def _notify(self, event_type: str, payload: dict[str, object]) -> None:
        callback = self._event_callback
        if callback is None:
            return
        try:
            callback(event_type, payload)
        except Exception:
            pass


def is_background_memory_candidate(text: str) -> bool:
    """Return whether an utterance can plausibly contain a lasting user fact."""
    clean = text.strip()
    if not clean or clean.endswith("?") or _contains_sensitive_source(clean):
        return False
    return (
        _deterministic_explicit_candidate(clean) is not None
        or _is_durable_note(clean)
    )


def _validated_candidate(candidate: FactCandidate) -> FactCandidate | None:
    key = candidate.key.strip()
    value = candidate.value.strip()
    if not _FACT_KEY.fullmatch(key):
        return None
    if not value or len(value) > _MAX_FACT_VALUE_CHARS:
        return None
    if any(part in key for part in _SENSITIVE_KEY_PARTS):
        return None
    return FactCandidate(key, value)


def _validated_candidates(candidates: list[FactCandidate]) -> list[FactCandidate]:
    unique: dict[str, FactCandidate] = {}
    for candidate in candidates:
        clean = _validated_candidate(candidate)
        if clean is None:
            continue
        unique[clean.key] = clean
        if len(unique) >= 3:
            break
    return list(unique.values())


def _store_candidates(
    connection: sqlite3.Connection,
    source_text: str,
    candidates: list[FactCandidate],
) -> list[DurableFact]:
    if _contains_sensitive_source(source_text):
        return []
    clean_candidates = _validated_candidates(candidates)
    if not clean_candidates:
        return []
    existing = {
        str(row[0]): float(row[1])
        for row in connection.execute(
            "SELECT key, created_at FROM facts WHERE key IN ({})".format(
                ",".join("?" for _candidate in clean_candidates)
            ),
            tuple(candidate.key for candidate in clean_candidates),
        ).fetchall()
    }
    now = time.time()
    stored: list[DurableFact] = []
    for candidate in clean_candidates:
        created_at = existing.get(candidate.key, now)
        connection.execute(
            """
            INSERT INTO facts (
                key, value, source_text, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                source_text = excluded.source_text,
                updated_at = excluded.updated_at
            """,
            (candidate.key, candidate.value, source_text, now, now),
        )
        stored.append(
            DurableFact(
                candidate.key,
                candidate.value,
                source_text,
                created_at,
                now,
            )
        )
    return stored


def _read_facts(connection: sqlite3.Connection) -> list[DurableFact]:
    rows = connection.execute(
        "SELECT key, value, source_text, created_at, updated_at FROM facts"
    ).fetchall()
    return [
        DurableFact(
            key=str(row[0]),
            value=str(row[1]),
            source_text=str(row[2]),
            created_at=float(row[3]),
            updated_at=float(row[4]),
        )
        for row in rows
    ]


def _relevant_facts(
    facts: list[DurableFact],
    query: str,
    *,
    limit: int,
) -> list[DurableFact]:
    normalized_query = _normalize_text(query)
    if any(phrase in normalized_query for phrase in _BROAD_MEMORY_PHRASES):
        return sorted(facts, key=lambda fact: fact.updated_at, reverse=True)[:limit]

    query_tokens = _tokens(query)
    if not query_tokens:
        return []
    ranked: list[tuple[int, float, DurableFact]] = []
    for fact in facts:
        fact_tokens = _tokens(f"{fact.key.replace('_', ' ')} {fact.value}")
        score = len(query_tokens & fact_tokens)
        if score > 0:
            ranked.append((score, fact.updated_at, fact))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [fact for _score, _updated, fact in ranked[:limit]]


def match_memory_request(text: str) -> MemoryRequest | None:
    """Match explicit user-controlled memory actions without an LLM decision."""
    clean = text.strip()
    if not clean:
        return None
    working = clean
    if working.lower().startswith("please "):
        working = working[7:].lstrip()
    lowered = working.lower()

    for prefix in ("remember that ", "remember this: ", "remember "):
        if lowered.startswith(prefix):
            subject = working[len(prefix) :].strip()
            if not subject or subject.lower().startswith("when "):
                return None
            return MemoryRequest("remember", subject)

    for prefix in ("forget about ", "forget that ", "forget "):
        if lowered.startswith(prefix):
            subject = working[len(prefix) :].strip()
            if not subject or _normalize_text(subject) in {"it", "everything", "all"}:
                return None
            return MemoryRequest("forget", subject)

    normalized = _normalize_text(working)
    if normalized in {
        "what do you remember",
        "what do you remember about me",
        "what do you know about me",
        "tell me what you remember",
        "tell me what you remember about me",
    }:
        return MemoryRequest("inspect", "")
    for prefix in ("what do you remember about ", "what do you know about "):
        if normalized.startswith(prefix):
            subject = normalized[len(prefix) :].strip()
            if subject and subject != "me":
                return MemoryRequest("inspect", subject)
    return None


def match_direct_memory_query(text: str) -> str | None:
    """Return the requested personal-fact topic for a direct recall question."""
    normalized = _normalize_text(text)
    for prefix in ("what is my ", "what s my "):
        if normalized.startswith(prefix):
            subject = normalized[len(prefix) :].strip()
            if subject and _tokens(subject) & _DIRECT_MEMORY_TOPIC_WORDS:
                return subject
    return None


def _normalize_text(value: str) -> str:
    return " ".join(
        "".join(character.lower() if character.isalnum() else " " for character in value).split()
    )


def _contains_sensitive_source(value: str) -> bool:
    normalized = f" {_normalize_text(value)} "
    return any(f" {phrase} " in normalized for phrase in _SENSITIVE_SOURCE_PHRASES)


def _deterministic_explicit_candidate(text: str) -> FactCandidate | None:
    clean = text.strip()
    favorite = re.fullmatch(
        r"my\s+favorite\s+(.+?)\s+is\s+(.+?)[.!?]*",
        clean,
        flags=re.IGNORECASE,
    )
    if favorite is not None:
        key = _topic_key(favorite.group(1), prefix="favorite_")
        value = favorite.group(2).strip()
        return _validated_candidate(FactCandidate(key, value))

    personal = re.fullmatch(
        r"my\s+(.+?)\s+is\s+(.+?)[.!?]*",
        clean,
        flags=re.IGNORECASE,
    )
    if personal is not None:
        key = _topic_key(personal.group(1))
        value = personal.group(2).strip()
        return _validated_candidate(FactCandidate(key, value))
    return None


def _topic_key(topic: str, *, prefix: str = "") -> str:
    words = [
        word
        for word in _normalize_text(topic).split()
        if word not in {"a", "an", "my", "s", "the"}
    ]
    suffix = "_".join(words)
    return f"{prefix}{suffix}"[:64]


def _is_durable_note(text: str) -> bool:
    normalized = _normalize_text(text)
    if not normalized.startswith(("i ", "my ", "our ", "we ")):
        return False
    temporary_phrases = (
        "at the moment",
        "currently",
        "for now",
        "i feel",
        "i have to",
        "i need to",
        "i want to",
        "right now",
        "this morning",
        "this week",
        "today",
    )
    if any(phrase in normalized for phrase in temporary_phrases):
        return False
    return re.fullmatch(
        r"i am (sad|happy|angry|annoyed|upset|tired|excited|bored|stressed|fine|okay)",
        normalized,
    ) is None


def _tokens(value: str) -> set[str]:
    return {
        token
        for token in _normalize_text(value).split()
        if len(token) > 1 and token not in _STOP_WORDS
    }

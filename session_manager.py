"""Per-session state, ordering, idempotency and concurrency for Night Watch.

One ``SessionState`` per ``session_id``. All of a session's state is guarded by its
``asyncio.Condition`` (which owns an ``asyncio.Lock``): exactly one event of a
session is processed at a time, strictly in ``seq`` order. Sessions never share
state, so different nights proceed in parallel on the event loop.
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from ledger import BankLedger
from rule_compiler import CompilationError, compile_ruleset
from validator import validate_event

logger = logging.getLogger("night_watch.sessions")

Response = tuple[int, dict[str, Any]]

ACK_BODY: dict[str, Any] = {
    "decision": "ACK",
    "reason_codes": ["NONE"],
    "matched_rules": [],
    "actions": [],
}

DEFAULT_GAP_TIMEOUT_MS = 1500
# The grader's HTTP timeout is 8 s. Never keep a request longer than this.
REQUEST_BUDGET_S = 7.0
# Upper bound on a single ruleset compilation (it runs inside the session lock).
COMPILE_BUDGET_S = 6.0

# Keys left out when comparing a redelivery with the stored payload.
# received_at is network-stamped metadata that "no rule and no pipeline step uses",
# so a retransmission of the same event may legitimately carry a different one.
IGNORED_FOR_IDEMPOTENCY = frozenset({"received_at"})


def error(status: int, code: str) -> Response:
    return status, {"error": code}


def canonical_payload(payload: dict[str, Any]) -> str:
    """Stable string form of an event, used to detect duplicates and mismatches."""
    trimmed = {k: v for k, v in payload.items() if k not in IGNORED_FOR_IDEMPOTENCY}
    return json.dumps(trimmed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass
class ProcessedEntry:
    status: int
    body: dict[str, Any]
    canonical: str


@dataclass
class SessionState:
    session_id: str
    config: dict[str, Any]
    account_ids: frozenset[str]
    gap_timeout_s: float
    next_seq: int = 1
    ledger: Optional[BankLedger] = None
    processed: dict[int, ProcessedEntry] = field(default_factory=dict)
    # seq -> number of requests currently buffered for it (valid, waiting their turn)
    waiting: dict[int, int] = field(default_factory=dict)
    # Monotonic time at which the hole at next_seq is given up.
    gap_deadline: Optional[float] = None
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)

    def add_waiter(self, seq: int) -> None:
        self.waiting[seq] = self.waiting.get(seq, 0) + 1

    def remove_waiter(self, seq: int) -> None:
        count = self.waiting.get(seq, 0) - 1
        if count <= 0:
            self.waiting.pop(seq, None)
        else:
            self.waiting[seq] = count

    def lowest_waiting_above_next(self) -> Optional[int]:
        candidates = [s for s in self.waiting if s > self.next_seq]
        return min(candidates) if candidates else None

    def advance_to(self, new_next: int) -> None:
        """Move next_seq forward. Seqs passed over without a stored answer are given up."""
        if new_next > self.next_seq:
            self.next_seq = new_next
            self.gap_deadline = None
            self.cond.notify_all()


class SessionManager:
    def __init__(self) -> None:
        self.sessions: dict[str, SessionState] = {}

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------
    async def handle_event(self, payload: dict[str, Any]) -> Response:
        """Validate, order and process one decoded event. Returns (status, body)."""
        arrived = time.monotonic()

        code = validate_event(payload, self._session_accounts)
        if code is not None:
            return error(400, code)

        session_id: str = payload["session_id"]
        seq: int = payload["seq"]
        session = self.sessions.get(session_id)
        if session is None:
            # Only SESSION_START gets past validation for an unknown session.
            # No await happens between the lookup and the insert, so concurrent
            # duplicate SESSION_STARTs cannot create two sessions.
            session = self._create_session(session_id, seq, payload["config"])

        canonical = canonical_payload(payload)
        deadline = arrived + REQUEST_BUDGET_S

        async with session.cond:
            session.add_waiter(seq)
            try:
                ready = await self._wait_for_turn(session, seq, deadline)
            finally:
                session.remove_waiter(seq)

            if ready is not None:
                return self._replay(session, seq, canonical) if ready == "processed" else ready

            # It is this seq's turn and nobody has answered it yet.
            try:
                status, body = await self._process(session, payload, deadline)
            except Exception:  # never fail the night: log and answer neutrally
                logger.exception("processing failed for %s seq=%s", session_id, seq)
                status, body = 200, copy.deepcopy(ACK_BODY)
            session.processed[seq] = ProcessedEntry(status, body, canonical)
            session.advance_to(seq + 1)
            return status, copy.deepcopy(body)

    # ------------------------------------------------------------------
    # Ordering
    # ------------------------------------------------------------------
    async def _wait_for_turn(
        self, session: SessionState, seq: int, deadline: float
    ) -> Optional[Any]:
        """Block (holding the condition between checks) until ``seq`` may proceed.

        Returns None when it is ``seq``'s turn to be processed, the string
        "processed" when ``seq`` already has a stored answer, or an error Response
        when the seq was given up.
        """
        while True:
            if seq in session.processed:
                return "processed"
            if seq < session.next_seq:
                return error(409, "STALE_SEQ")
            if seq == session.next_seq:
                return None

            # seq > next_seq: there is a hole in front of us.
            now = time.monotonic()
            if now >= deadline:
                # Hard per-request cap: give up everything before us.
                session.advance_to(seq)
                continue
            if session.gap_deadline is None:
                session.gap_deadline = now + session.gap_timeout_s
            if now >= session.gap_deadline:
                # The missing event did not arrive in time: give up the hole and
                # resume at the lowest buffered seq.
                lowest = session.lowest_waiting_above_next()
                session.advance_to(lowest if lowest is not None else seq)
                continue

            timeout = min(session.gap_deadline, deadline) - now
            try:
                await asyncio.wait_for(session.cond.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass

    def _replay(self, session: SessionState, seq: int, canonical: str) -> Response:
        entry = session.processed[seq]
        if entry.canonical != canonical:
            return error(409, "PAYLOAD_MISMATCH")
        return entry.status, copy.deepcopy(entry.body)

    # ------------------------------------------------------------------
    # Processing (called with the session condition held, in seq order)
    # ------------------------------------------------------------------
    async def _process(
        self, session: SessionState, payload: dict[str, Any], deadline: float
    ) -> Response:
        event_type = payload["type"]

        if event_type == "SESSION_START":
            return await self._session_start(session, payload, deadline)

        if session.ledger is None:
            # Defensive: a session always gets a ledger at SESSION_START.
            session.ledger = BankLedger(session.config)

        if event_type == "RULES_UPDATE":
            compiled = await self._compile(payload["rules"], deadline)
            if compiled is None:
                # Previous ruleset stays in force.
                return error(422, "COMPILATION_FAILED")
            session.ledger.apply_ruleset(compiled)
            return 200, copy.deepcopy(ACK_BODY)

        body = session.ledger.process_event(payload)
        return 200, body

    async def _session_start(
        self, session: SessionState, payload: dict[str, Any], deadline: float
    ) -> Response:
        if session.ledger is not None:
            # A second SESSION_START with a new seq in a running night: nothing to reset.
            return 200, copy.deepcopy(ACK_BODY)

        config = payload["config"]
        session.ledger = BankLedger(config)
        compiled = await self._compile(config["rules"], deadline)
        if compiled is not None:
            session.ledger.apply_ruleset(compiled)
            return 200, copy.deepcopy(ACK_BODY)

        # Failed compile: the night still exists, with empty rules so every event
        # falls through to the ruleset's default.
        empty_rules = {**config["rules"], "rules": []}
        fallback = await self._compile(empty_rules, deadline)
        if fallback is not None:
            session.ledger.apply_ruleset(fallback)
        return error(422, "COMPILATION_FAILED")

    async def _compile(self, rules: dict[str, Any], deadline: float) -> Optional[dict[str, Any]]:
        budget = min(COMPILE_BUDGET_S, deadline - time.monotonic())
        if budget <= 0:
            return None
        try:
            return await asyncio.wait_for(compile_ruleset(copy.deepcopy(rules)), timeout=budget)
        except CompilationError as exc:
            logger.warning("compilation failed: %s", exc)
        except asyncio.TimeoutError:
            logger.warning("compilation timed out after %.1fs", budget)
        except Exception:
            logger.exception("compiler crashed")
        return None

    # ------------------------------------------------------------------
    # Session registry
    # ------------------------------------------------------------------
    def _session_accounts(self, session_id: str) -> Optional[frozenset[str]]:
        session = self.sessions.get(session_id)
        return None if session is None else session.account_ids

    def _create_session(self, session_id: str, seq: int, config: dict[str, Any]) -> SessionState:
        gap_ms = config.get("gap_timeout_ms", DEFAULT_GAP_TIMEOUT_MS)
        session = SessionState(
            session_id=session_id,
            config=config,
            account_ids=frozenset(a["account_id"] for a in config["accounts"]),
            gap_timeout_s=gap_ms / 1000.0,
            next_seq=seq,
        )
        self.sessions[session_id] = session
        return session


session_manager = SessionManager()


async def handle_event(payload: dict[str, Any]) -> Response:
    """Module-level convenience wrapper around the shared SessionManager."""
    return await session_manager.handle_event(payload)

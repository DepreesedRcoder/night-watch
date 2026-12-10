"""Stress, concurrency, OOO, idempotency, validation, and unit tests for Night Watch."""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

try:
    import rule_evaluator  # noqa: F401
except ModuleNotFoundError:
    _agent2_dir = Path(__file__).resolve().parent.parent / "agent2_rule_engine"
    if _agent2_dir.is_dir():
        sys.path.insert(0, str(_agent2_dir))

from features import compute_facts
from ledger import BankLedger
from rule_evaluator import FEATURE_FACTS, BUILTIN_FACTS

R_ATO_02_TEXT = (
    "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee "
    "they have never paid before, and on top of both of those either the amount is 50000 Taka or "
    "more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, "
    "card payments or bill payments) in the 10 minutes before this one, then decline it as an "
    "account takeover, freeze the account, and don't check any further rules."
)

R_ATO_03_TEXT = (
    "If the customer has failed to log in 2 or more times in the 45 minutes before this event, "
    "and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account "
    "takeover, and keep checking the rest."
)


def _http_post_raw(url: str, raw_bytes: bytes, timeout: float = 10.0) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=raw_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"_raw": raw}
        return err.code, body


async def post_event(base_url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any], float]:
    t0 = time.perf_counter()
    raw = json.dumps(payload).encode("utf-8")
    status, body = await asyncio.to_thread(_http_post_raw, f"{base_url.rstrip('/')}/decide", raw)
    return status, body, time.perf_counter() - t0


async def post_raw(base_url: str, raw_str: str) -> tuple[int, dict[str, Any]]:
    return await asyncio.to_thread(
        _http_post_raw, f"{base_url.rstrip('/')}/decide", raw_str.encode("utf-8")
    )


def _ts(minute: int = 0, second: int = 0, hour: int = 22) -> str:
    return f"2026-12-10T{hour:02d}:{minute:02d}:{second:02d}+06:00"


def _customer(cid: str = "C-1", avg_monthly_out: int = 20000, home_geo: str = "Dhaka") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 400,
        "last_active_days": 1,
        "avg_monthly_out": avg_monthly_out,
        "home_geo": home_geo,
    }


def _session_start(
    session_id: str,
    accounts: list[dict[str, Any]],
    rules: list[dict[str, Any]] | None = None,
    hold_capacity_per_hour: int = 5,
    gap_timeout_ms: int = 1500,
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": 1,
        "ts": _ts(0, 0),
        "received_at": _ts(0, 0),
        "type": "SESSION_START",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_capacity_per_hour,
            "gap_timeout_ms": gap_timeout_ms,
            "accounts": accounts,
            "rules": {
                "version": "R-TEST",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules or [],
            },
        },
    }


def _transfer(
    session_id: str,
    seq: int,
    ts: str,
    amount: int = 10000,
    account_id: str = "A-1",
    customer_id: str = "C-1",
    rail: str = "NPSB",
    cp_id: str = "X-1",
    first_seen: str | None = None,
    device_id: str = "D-1",
    geo: str = "Dhaka",
    memo: str | None = "rent",
    received_at: str | None = None,
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "session_id": session_id,
        "seq": seq,
        "ts": ts,
        "received_at": received_at or ts,
        "type": "TRANSFER",
        "customer": _customer(customer_id),
        "account_id": account_id,
        "amount": amount,
        "rail": rail,
        "device_id": device_id,
        "geo": geo,
        "counterparty": {
            "account_id": cp_id,
            "bank": "Test Bank",
            "name": "Test Payee",
            "first_seen": first_seen,
        },
    }
    if memo is not None:
        ev["memo"] = memo
    return ev


def _login(
    session_id: str,
    seq: int,
    ts: str,
    success: bool,
    customer_id: str = "C-1",
    device_id: str = "D-1",
    geo: str = "Dhaka",
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "seq": seq,
        "ts": ts,
        "received_at": ts,
        "type": "LOGIN",
        "customer": _customer(customer_id),
        "device_id": device_id,
        "geo": geo,
        "success": success,
    }


# ---------------------------------------------------------------------------
# HTTP Integration & Stress Tests
# ---------------------------------------------------------------------------
async def test_health(base_url: str) -> None:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/health", method="GET")
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200 and body == {"status": "ok"}, f"bad health: {resp.status} {body}"
    print("[PASS] Health check")


async def test_concurrency_30_transfers(base_url: str) -> None:
    sid = f"S-CONC-{uuid.uuid4().hex[:8]}"
    st, body, _ = await post_event(
        base_url,
        _session_start(sid, [{"account_id": "A-1", "customer_id": "C-1", "balance": 100000}]),
    )
    assert st == 200 and body["decision"] == "ACK", (st, body)

    # Fire 30 simultaneous 10000 Taka transfers (seq 2..31) on an account with 100000 balance.
    events = [_transfer(sid, seq, _ts(1, seq), amount=10000) for seq in range(2, 32)]
    results = await asyncio.gather(*(post_event(base_url, ev) for ev in events))

    for idx, (status, res, _) in enumerate(results):
        seq = idx + 2
        assert status == 200, f"seq={seq} status={status} body={res}"
        if seq <= 11:
            expected_bal = 100000 - (seq - 1) * 10000
            assert res["decision"] == "APPROVE", f"seq={seq} expected APPROVE got {res}"
            assert res["balance_after"] == expected_bal, f"seq={seq} bal={res['balance_after']}"
        else:
            assert res["decision"] == "DECLINE", f"seq={seq} expected DECLINE got {res}"
            assert res["reason_codes"] == ["INSUFFICIENT_FUNDS"], res
            assert res["balance_after"] == 0, res
    print("[PASS] 30 concurrent TRANSFERs on one account")


async def test_gap_timeout_and_idempotency(base_url: str) -> None:
    sid = f"S-GAP-{uuid.uuid4().hex[:8]}"
    st, body, _ = await post_event(
        base_url,
        _session_start(
            sid,
            [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
            gap_timeout_ms=1500,
        ),
    )
    assert st == 200 and body["decision"] == "ACK"

    st2, _, _ = await post_event(base_url, _transfer(sid, 2, _ts(1, 0), amount=5000))
    assert st2 == 200

    # Skip seq=3, send seq=4. Should wait ~1500ms and then succeed.
    ev4 = _transfer(sid, 4, _ts(2, 0), amount=7000)
    st4, body4, elapsed = await post_event(base_url, ev4)
    assert st4 == 200, (st4, body4)
    assert body4["decision"] == "APPROVE" and body4["balance_after"] == 38000, body4
    assert 1.3 <= elapsed <= 5.0, f"gap timeout elapsed={elapsed:.3f}s"

    # Late seq=3 arrives after gap was given up -> 409 STALE_SEQ.
    st3, body3, _ = await post_event(base_url, _transfer(sid, 3, _ts(1, 30), amount=1000))
    assert st3 == 409 and body3 == {"error": "STALE_SEQ"}, (st3, body3)

    # Exact duplicate of seq=4 -> identical cached response.
    st4_dup, body4_dup, _ = await post_event(base_url, copy.deepcopy(ev4))
    assert st4_dup == 200 and body4_dup == body4, (st4_dup, body4_dup)

    # Duplicate of seq=4 with altered received_at -> still identical (received_at ignored for idempotency).
    ev4_meta = copy.deepcopy(ev4)
    ev4_meta["received_at"] = _ts(2, 30)
    st4_meta, body4_meta, _ = await post_event(base_url, ev4_meta)
    assert st4_meta == 200 and body4_meta == body4, (st4_meta, body4_meta)

    # Same seq=4 with altered amount -> 409 PAYLOAD_MISMATCH.
    ev4_mut = copy.deepcopy(ev4)
    ev4_mut["amount"] = 7001
    st4_mut, body4_mut, _ = await post_event(base_url, ev4_mut)
    assert st4_mut == 409 and body4_mut == {"error": "PAYLOAD_MISMATCH"}, (st4_mut, body4_mut)

    print(f"[PASS] Gap timeout ({elapsed:.2f}s) + 409 STALE_SEQ + Idempotency + 409 PAYLOAD_MISMATCH")


async def test_validation_400(base_url: str) -> None:
    sid = f"S-VAL-{uuid.uuid4().hex[:8]}"
    st, _ = await post_raw(base_url, "{not-valid-json")
    assert st == 400
    st_arr, b_arr = await post_raw(base_url, "[1, 2, 3]")
    assert st_arr == 400 and b_arr == {"error": "MALFORMED_JSON"}, (st_arr, b_arr)

    # Start session
    st1, _, _ = await post_event(
        base_url,
        _session_start(sid, [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}]),
    )
    assert st1 == 200

    base_tr = _transfer(sid, 2, _ts(1, 0), amount=1000)

    # UNKNOWN_SESSION
    bad = copy.deepcopy(base_tr)
    bad["session_id"] = "S-DOES-NOT-EXIST"
    s, b, _ = await post_event(base_url, bad)
    assert s == 400 and b == {"error": "UNKNOWN_SESSION"}, (s, b)

    # UNKNOWN_TYPE
    bad = copy.deepcopy(base_tr)
    bad["type"] = "WIRE_TRANSFER"
    s, b, _ = await post_event(base_url, bad)
    assert s == 400 and b == {"error": "UNKNOWN_TYPE"}, (s, b)

    # MISSING_FIELD: absent amount, null amount, missing counterparty.first_seen key
    for mut in (
        lambda d: d.pop("amount"),
        lambda d: d.__setitem__("amount", None),
        lambda d: d["counterparty"].pop("first_seen"),
    ):
        bad = copy.deepcopy(base_tr)
        mut(bad)
        s, b, _ = await post_event(base_url, bad)
        assert s == 400 and b == {"error": "MISSING_FIELD"}, (s, b)

    # INVALID_FIELD: negative/zero/bool amount, bad ts, received_at < ts, bad rail, seq=0, seq=bool
    invalid_cases = [
        lambda d: d.__setitem__("amount", 0),
        lambda d: d.__setitem__("amount", -50),
        lambda d: d.__setitem__("amount", True),
        lambda d: d.__setitem__("ts", "2026-12-10T22:01:00Z"),
        lambda d: d.__setitem__("received_at", _ts(0, 59)),
        lambda d: d.__setitem__("rail", "SWIFT"),
        lambda d: d.__setitem__("seq", 0),
        lambda d: d.__setitem__("seq", True),
    ]
    for mut in invalid_cases:
        bad = copy.deepcopy(base_tr)
        mut(bad)
        s, b, _ = await post_event(base_url, bad)
        assert s == 400 and b == {"error": "INVALID_FIELD"}, (s, b)

    # UNKNOWN_ACCOUNT: sender and INTERNAL counterparty
    bad = copy.deepcopy(base_tr)
    bad["account_id"] = "A-999"
    s, b, _ = await post_event(base_url, bad)
    assert s == 400 and b == {"error": "UNKNOWN_ACCOUNT"}, (s, b)

    bad = copy.deepcopy(base_tr)
    bad["rail"] = "INTERNAL"
    bad["counterparty"]["account_id"] = "A-999"
    s, b, _ = await post_event(base_url, bad)
    assert s == 400 and b == {"error": "UNKNOWN_ACCOUNT"}, (s, b)

    # Crucially, invalid events did NOT consume seq=2!
    s_ok, b_ok, _ = await post_event(base_url, base_tr)
    assert s_ok == 200 and b_ok["decision"] == "APPROVE" and b_ok["balance_after"] == 49000, (s_ok, b_ok)
    print("[PASS] HTTP 400 validation errors (and seq=2 remains unclaimed)")


async def test_session_isolation_and_mechanics(base_url: str) -> None:
    sid1 = f"S-ISO1-{uuid.uuid4().hex[:8]}"
    sid2 = f"S-ISO2-{uuid.uuid4().hex[:8]}"

    rules_iso1 = [
        {"id": "R-ATO-02", "priority": 10, "enabled": True, "text": R_ATO_02_TEXT},
        {"id": "R-ATO-03", "priority": 20, "enabled": True, "text": R_ATO_03_TEXT},
    ]
    accts1 = [
        {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
        {"account_id": "A-2", "customer_id": "C-2", "balance": 10000},
    ]
    accts2 = [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}]

    await asyncio.gather(
        post_event(base_url, _session_start(sid1, accts1, rules=rules_iso1, hold_capacity_per_hour=1)),
        post_event(base_url, _session_start(sid2, accts2, rules=[])),
    )

    # Trigger HOLD capacity (capacity=1) + ANALYST_VERDICT + FREEZE + SALARY_CREDIT in sid1
    assert (await post_event(base_url, _login(sid1, 2, _ts(5, 0), False)))[1]["decision"] == "ACK"
    assert (await post_event(base_url, _login(sid1, 3, _ts(6, 0), False)))[1]["decision"] == "ACK"
    assert (
        await post_event(
            base_url,
            {
                "session_id": sid1,
                "seq": 4,
                "ts": _ts(10, 0),
                "received_at": _ts(10, 0),
                "type": "SIM_SWAP",
                "customer": _customer("C-1"),
            },
        )
    )[1]["decision"] == "ACK"

    # seq=5: INTERNAL transfer of 12000 (<50000, new payee) -> HOLD by R-ATO-03 (uses capacity 1/1)
    s5, b5, _ = await post_event(
        base_url,
        _transfer(sid1, 5, _ts(15, 0), amount=12000, rail="INTERNAL", cp_id="A-2", first_seen=None),
    )
    assert s5 == 200 and b5["decision"] == "HOLD" and b5["balance_after"] == 88000, b5

    # seq=6: another transfer of 10000 -> R-ATO-03 says HOLD, capacity exceeded -> APPROVE HOLD_CAPACITY_EXCEEDED
    s6, b6, _ = await post_event(
        base_url,
        _transfer(sid1, 6, _ts(16, 0), amount=10000, rail="NPSB", cp_id="X-2", first_seen="2026-12-01"),
    )
    assert s6 == 200 and b6["decision"] == "APPROVE", b6
    assert b6["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"], b6
    assert b6["matched_rules"] == ["R-ATO-03"], b6
    assert b6["balance_after"] == 78000, b6

    # seq=7: ANALYST_VERDICT LEGIT on seq=5 -> credits A-2 (+12000 => 22000)
    s7, b7, _ = await post_event(
        base_url,
        {
            "session_id": sid1,
            "seq": 7,
            "ts": _ts(17, 0),
            "received_at": _ts(17, 0),
            "type": "ANALYST_VERDICT",
            "ref_seq": 5,
            "verdict": "LEGIT",
        },
    )
    assert s7 == 200 and b7["decision"] == "ACK", b7

    # Verify A-2 now has 22000 via a 22000 transfer on A-2
    s8, b8, _ = await post_event(
        base_url,
        {
            "session_id": sid1,
            "seq": 8,
            "ts": _ts(18, 0),
            "received_at": _ts(18, 0),
            "type": "TRANSFER",
            "customer": _customer("C-2"),
            "account_id": "A-2",
            "amount": 22000,
            "rail": "NPSB",
            "device_id": "D-2",
            "geo": "Dhaka",
            "counterparty": {"account_id": "X-9", "bank": "Bank", "name": "P", "first_seen": "2026-10-01"},
        },
    )
    assert s8 == 200 and b8["decision"] == "APPROVE" and b8["balance_after"] == 0, b8

    # seq=9: 50000 TRANSFER on A-1 -> DECLINE + FREEZE by R-ATO-02
    s9, b9, _ = await post_event(
        base_url,
        _transfer(sid1, 9, _ts(20, 0), amount=50000, rail="NPSB", cp_id="X-3", first_seen=None),
    )
    assert s9 == 200 and b9["decision"] == "DECLINE", b9
    assert b9["actions"] == [{"type": "FREEZE", "account_id": "A-1"}], b9
    assert b9["balance_after"] == 78000, b9

    # seq=10: Money out on frozen A-1 -> DECLINE ACCOUNT_FROZEN
    s10, b10, _ = await post_event(
        base_url,
        _transfer(sid1, 10, _ts(21, 0), amount=100, rail="NPSB", cp_id="X-3", first_seen="2026-10-01"),
    )
    assert s10 == 200 and b10["decision"] == "DECLINE" and b10["reason_codes"] == ["ACCOUNT_FROZEN"], b10

    # seq=11: SALARY_CREDIT on frozen A-1 still credits!
    s11, b11, _ = await post_event(
        base_url,
        {
            "session_id": sid1,
            "seq": 11,
            "ts": _ts(22, 0),
            "received_at": _ts(22, 0),
            "type": "SALARY_CREDIT",
            "customer": _customer("C-1"),
            "account_id": "A-1",
            "amount": 5000,
            "source": "Employer Ltd",
        },
    )
    assert s11 == 200 and b11["decision"] == "APPROVE" and b11["balance_after"] == 83000, b11

    # Meanwhile sid2's A-1 is completely unaffected (not frozen, balance 50000 -> 49000)
    s_iso, b_iso, _ = await post_event(
        base_url,
        _transfer(sid2, 2, _ts(22, 0), amount=1000),
    )
    assert s_iso == 200 and b_iso["decision"] == "APPROVE" and b_iso["balance_after"] == 49000, b_iso

    print("[PASS] Session isolation, HOLD capacity, ANALYST_VERDICT, FREEZE, and SALARY_CREDIT")


# ---------------------------------------------------------------------------
# Unit Tests for ALL 8 Built-in Facts and ALL 49 f.* Features + Ledger
# ---------------------------------------------------------------------------
def run_feature_and_ledger_unit_tests() -> None:
    cust = _customer("C-1", avg_monthly_out=30000, home_geo="Rajshahi")
    cust2 = _customer("C-2", avg_monthly_out=10000, home_geo="Dhaka")

    history: list[dict[str, Any]] = [
        # Boundary test: current event is at 23:00:00.
        # 22:00:00 is exactly 60m before (included in 60m); 21:59:59 is excluded from 60m.
        {
            "seq": 2,
            "type": "LOGIN",
            "ts": "2026-12-10T21:59:59+06:00",
            "customer": cust,
            "device_id": "D-old",
            "geo": "Dhaka",
            "success": False,
        },
        {
            "seq": 3,
            "type": "LOGIN",
            "ts": "2026-12-10T22:00:00+06:00",
            "customer": cust,
            "device_id": "D-1",
            "geo": "Dhaka",
            "success": False,
        },
        {
            "seq": 4,
            "type": "LOGIN",
            "ts": "2026-12-10T22:40:00+06:00",
            "customer": cust,
            "device_id": "D-2",
            "geo": "Dhaka",
            "success": True,
        },
        {
            "seq": 5,
            "type": "LOGIN",
            "ts": "2026-12-10T22:45:00+06:00",
            "customer": cust2,
            "device_id": "D-1",
            "geo": "Dhaka",
            "success": False,
        },
        {
            "seq": 6,
            "type": "DEVICE_CHANGE",
            "ts": "2026-12-10T22:10:00+06:00",
            "customer": cust,
            "old_device_id": "D-1",
            "new_device_id": "D-new",
        },
        {
            "seq": 7,
            "type": "PASSWORD_RESET",
            "ts": "2026-12-10T22:15:30+06:00",
            "customer": cust,
            "device_id": "D-1",
            "method": "SMS_OTP",
        },
        {
            "seq": 8,
            "type": "SIM_SWAP",
            "ts": "2026-12-10T22:30:10+06:00",
            "customer": cust,
        },
        {
            "seq": 9,
            "type": "BENEFICIARY_ADD",
            "ts": "2026-12-10T22:35:05+06:00",
            "customer": cust,
            "beneficiary": {"account_id": "X-100", "bank": "B", "name": "N"},
        },
        {
            "seq": 10,
            "type": "TRANSFER",
            "ts": "2026-12-10T22:05:00+06:00",
            "customer": cust,
            "account_id": "A-1",
            "amount": 12000,
            "rail": "NPSB",
            "device_id": "D-1",
            "geo": "Dhaka",
            "counterparty": {"account_id": "X-100", "bank": "B", "name": "N", "first_seen": None},
            "memo": "first memo",
        },
        {
            "seq": 11,
            "type": "TRANSFER",
            "ts": "2026-12-10T22:50:00+06:00",
            "customer": cust,
            "account_id": "A-1",
            "amount": 5000,
            "rail": "NPSB",
            "device_id": "D-1",
            "geo": "Dhaka",
            "counterparty": {"account_id": "X-100", "bank": "B", "name": "N", "first_seen": "2026-12-01"},
            "memo": None,  # Latest transfer has null memo -> f.last_memo MUST be None!
        },
        {
            "seq": 12,
            "type": "TRANSFER",
            "ts": "2026-12-10T22:52:00+06:00",
            "customer": cust2,
            "account_id": "A-2",
            "amount": 3000,
            "rail": "NPSB",
            "device_id": "D-1",
            "geo": "Dhaka",
            "counterparty": {"account_id": "X-100", "bank": "B", "name": "N", "first_seen": None},
            "memo": "c2",
        },
        {
            "seq": 13,
            "type": "MFS_CASHOUT",
            "ts": "2026-12-10T22:51:00+06:00",
            "customer": cust,
            "account_id": "A-1",
            "amount": 4000,
            "agent_id": "AG-1",
            "geo": "Rajshahi",
            "memo": "cashout memo",
        },
        {
            "seq": 14,
            "type": "BILL_PAY",
            "ts": "2026-12-10T22:45:00+06:00",
            "customer": cust,
            "account_id": "A-1",
            "amount": 1500,
            "biller_category": "ELECTRICITY",
        },
        {
            "seq": 15,
            "type": "CARD_TXN",
            "ts": "2026-12-10T22:42:00+06:00",
            "customer": cust,
            "account_id": "A-1",
            "amount": 700,
            "card_id": "CARD-1",
            "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
            "entry_mode": "POS",
        },
        {
            "seq": 16,
            "type": "CARD_TXN",
            "ts": "2026-12-10T22:56:00+06:00",
            "customer": cust,
            "account_id": "A-1",
            "amount": 80,
            "card_id": "CARD-1",
            "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
            "entry_mode": "ONLINE",
        },
        {
            "seq": 17,
            "type": "ANALYST_VERDICT",
            "ts": "2026-12-10T22:58:00+06:00",
            "ref_seq": 11,
            "verdict": "FRAUD",
        },
    ]

    ledger_state = {
        "balances": {"A-1": 45000},
        "confirmed_fraud_payees": {"X-100"},
    }

    # Test 1: TRANSFER event at 23:00:00
    tr_ev = {
        "seq": 18,
        "type": "TRANSFER",
        "ts": "2026-12-10T23:00:00+06:00",
        "customer": cust,
        "account_id": "A-1",
        "amount": 15000,
        "rail": "NPSB",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {"account_id": "X-100", "bank": "B", "name": "N", "first_seen": "2026-12-05"},
    }
    all_keys = sorted(BUILTIN_FACTS | FEATURE_FACTS) + ["unknown.risk_score"]
    f_tr = compute_facts(tr_ev, history, ledger_state, all_keys)

    # All 8 built-ins
    assert f_tr["account.balance"] == 45000
    assert f_tr["txn.hour"] == 23
    assert f_tr["txn.geo_is_home"] is False  # Dhaka != Rajshahi
    assert f_tr["txn.amount_pct_of_monthly_avg"] == 50  # 15000*100 // 30000
    assert f_tr["counterparty.is_new"] is False
    assert f_tr["counterparty.first_seen_days"] == 5  # 2026-12-10 - 2026-12-05
    assert f_tr["counterparty.confirmed_fraud"] is True
    assert f_tr["counterparty.mins_since_beneficiary_add"] == 24  # 23:00:00 - 22:35:05 = 24m 55s -> 24

    # Transfer / account / customer / device features
    assert f_tr["f.bills_20m"] == 1
    assert f_tr["f.cashouts_10m"] == 1
    assert f_tr["f.cash_count_60m"] == 1
    assert f_tr["f.cash_max_45m"] == 4000
    assert f_tr["f.cp_senders_30m"] == 2  # A-1 (seq11), A-2 (seq12), plus current A-1 -> {A-1, A-2}
    assert f_tr["f.payers_60m"] == 2
    assert f_tr["f.senders_15m"] == 2
    assert f_tr["f.senders_to_cp_60m"] == 2
    assert f_tr["f.cust_amt_60m"] == 17000  # seq10(12000) + seq11(5000); logins skipped
    assert f_tr["f.dev_big_60m"] == 1  # seq10(12000) on D-1
    assert f_tr["f.dev_fail_30m"] == 1  # seq5 on D-1 at 22:45 (seq3 is 60m ago)
    assert f_tr["f.dev_people_60m"] == 2  # C-1, C-2 on D-1
    assert f_tr["f.devices_60m"] == 2  # D-1 (at 22:00:00 boundary!), D-2 (seq2 D-old at 21:59:59 excluded)
    assert f_tr["f.failed_25m"] == 0
    assert f_tr["f.failed_logins_20m"] == 0
    assert f_tr["f.failed_logins_30m"] == 0
    assert f_tr["f.failed_logins_45m"] == 0
    assert f_tr["f.failed_logins_60m"] == 1  # seq3 at 22:00:00 included; seq2 at 21:59:59 excluded!
    assert f_tr["f.last_memo"] is None  # seq11 has memo=None
    assert f_tr["f.last_out_memo"] == "cashout memo"  # seq13 is latest TRANSFER/MFS_CASHOUT
    assert f_tr["f.last_reset_method"] == "SMS_OTP"
    assert f_tr["f.new_device"] == "D-new"
    assert f_tr["f.mins_since_device_change"] == 50
    assert f_tr["f.mins_since_fail"] == 60  # latest fail for C-1 is seq3 at 22:00:00
    assert f_tr["f.mins_since_login"] == 20
    assert f_tr["f.mins_since_out"] == 4  # seq15 CARD_TXN at 22:56:00
    assert f_tr["f.mins_since_reset"] == 44  # 23:00:00 - 22:15:30 = 44m 30s -> 44
    assert f_tr["f.mins_since_sim_swap"] == 29  # 23:00:00 - 22:30:10 = 29m 50s -> 29
    assert f_tr["f.out_count_10m"] == 3  # seq11 (22:50), seq13 (22:51), seq15 (22:56)
    assert f_tr["f.out_count_15m"] == 4  # + seq14 (22:45)
    assert f_tr["f.out_count_20m"] == 5  # + seq16 (22:42)
    assert f_tr["f.out_count_25m"] == 5
    assert f_tr["f.out_count_30m"] == 5
    assert f_tr["f.out_cnt_60m"] == 6  # + seq10 (22:05)
    assert f_tr["f.out_new_sum_90m"] == 12000  # seq10 has first_seen=None
    assert f_tr["f.out_sum_30m_inc"] == 5000 + 4000 + 1500 + 80 + 700 + 15000
    assert f_tr["f.out_sum_15m"] == 5000 + 4000 + 1500 + 80
    assert f_tr["f.out_sum_30m"] == 5000 + 4000 + 1500 + 80 + 700
    assert f_tr["f.out_sum_60m"] == 12000 + 5000 + 4000 + 1500 + 80 + 700
    assert f_tr["f.out_sum_90m"] == 12000 + 5000 + 4000 + 1500 + 80 + 700
    assert f_tr["f.tr_max_60m"] == 12000
    # Card features lack card_id on TRANSFER -> MUST be None (not 0)!
    for card_feat in (
        "f.card_cnt_5m",
        "f.card_count_10m",
        "f.card_txn_15m",
        "f.card_30m",
        "f.card_max_30m",
        "f.card_max_120m",
        "f.small_card_10m",
    ):
        assert f_tr[card_feat] is None, f"{card_feat} should be None on TRANSFER, got {f_tr[card_feat]!r}"
    # f.agents_90m includes current only if current is MFS_CASHOUT; current is TRANSFER so only seq13 (AG-1) -> 1
    assert f_tr["f.agents_90m"] == 1
    assert f_tr["unknown.risk_score"] is None

    # Test 2: CARD_TXN event at 23:00:00 (tests card features + missing geo/counterparty built-ins)
    card_ev = {
        "seq": 19,
        "type": "CARD_TXN",
        "ts": "2026-12-10T23:00:00+06:00",
        "customer": cust,
        "account_id": "A-1",
        "amount": 1200,
        "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "GROCERY", "country": "BD"},
        "entry_mode": "ONLINE",
    }
    f_card = compute_facts(card_ev, history, ledger_state, all_keys)
    assert f_card["f.card_cnt_5m"] == 1  # seq15 at 22:56
    assert f_card["f.card_count_10m"] == 1
    assert f_card["f.card_txn_15m"] == 1
    assert f_card["f.card_30m"] == 2  # seq15 (22:56) + seq16 (22:42)
    assert f_card["f.card_max_30m"] == 700
    assert f_card["f.card_max_120m"] == 1200  # includes current!
    assert f_card["f.small_card_10m"] == 1  # seq15 amount=80 <= 100
    assert f_card["txn.geo_is_home"] is None
    assert f_card["counterparty.is_new"] is None
    assert f_card["f.cp_senders_30m"] is None  # no counterparty.account_id
    assert f_card["f.dev_big_60m"] is None  # no device_id on CARD_TXN

    # Test 3: MFS_CASHOUT includes current in f.agents_90m
    cash_ev = {
        "seq": 20,
        "type": "MFS_CASHOUT",
        "ts": "2026-12-10T23:00:00+06:00",
        "customer": cust,
        "account_id": "A-1",
        "amount": 2000,
        "agent_id": "AG-2",
        "geo": "Rajshahi",
    }
    f_cash = compute_facts(cash_ev, history, ledger_state, ["f.agents_90m", "txn.geo_is_home"])
    assert f_cash["f.agents_90m"] == 2  # AG-1 (seq13) + AG-2 (current)
    assert f_cash["txn.geo_is_home"] is True

    # Verify all 49 features + 8 built-ins were exercised
    assert len(FEATURE_FACTS) == 49
    assert len(BUILTIN_FACTS) == 8

    # Test 4: BankLedger ANALYST_VERDICT FRAUD on an APPROVED transfer marks confirmed_fraud_payees
    ledger = BankLedger({
        "hold_capacity_per_hour": 1,
        "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
        "rules": {"version": "R-1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
    })
    ledger.apply_ruleset({
        "version": "R-1",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [{
            "id": "R-CF",
            "priority": 1,
            "enabled": True,
            "when": {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
            "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": False},
            "stop": True,
        }],
    })
    r2 = ledger.process_event(_transfer("S-L", 2, _ts(1, 0), amount=5000, cp_id="X-BAD", first_seen=None))
    assert r2["decision"] == "APPROVE" and r2["facts"]["counterparty.confirmed_fraud"] is False
    # Analyst marks seq=2 as FRAUD -> balance is NOT refunded (was APPROVE, not HOLD),
    # but X-BAD becomes confirmed_fraud!
    rv = ledger.process_event({
        "session_id": "S-L", "seq": 3, "ts": _ts(2, 0), "received_at": _ts(2, 0),
        "type": "ANALYST_VERDICT", "ref_seq": 2, "verdict": "FRAUD",
    })
    assert rv["decision"] == "ACK"
    r4 = ledger.process_event(_transfer("S-L", 4, _ts(3, 0), amount=1000, cp_id="X-BAD", first_seen="2026-12-10"))
    assert r4["decision"] == "DECLINE" and r4["reason_codes"] == ["MULE_ACTIVITY"]
    assert r4["facts"]["counterparty.confirmed_fraud"] is True
    assert r4["balance_after"] == 45000  # unchanged from seq=2 debit

    print("[PASS] All 8 built-in facts, all 49 f.* features, and BankLedger unit tests")


async def run_all(base_url: str) -> None:
    run_feature_and_ledger_unit_tests()
    await test_health(base_url)
    await test_concurrency_30_transfers(base_url)
    await test_gap_timeout_and_idempotency(base_url)
    await test_validation_400(base_url)
    await test_session_isolation_and_mechanics(base_url)
    print("-" * 60)
    print("STRESS SUITE RESULT: ALL PASSED")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Night Watch stress & unit test suite.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of Night Watch server")
    args = parser.parse_args()
    asyncio.run(run_all(args.url))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""9-dimension adversarial test suite for the Night Watch server.

Usage:
    python test_all_dimensions.py --url http://127.0.0.1:8000

Live-server scenarios use the Night 0 rule texts (pre-cached by rule_compiler, so they
compile without an LLM key). Pure evaluator / feature semantics are also checked at
the unit level against the same modules the server imports.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from features import compute_facts
from ledger import BankLedger
from rule_evaluator import evaluate_ruleset

BASE_URL = "http://127.0.0.1:8000"
DHAKA = timezone(timedelta(hours=6))
T0 = datetime(2026, 12, 10, 22, 0, 0, tzinfo=DHAKA)

FIXTURE = json.loads((Path(__file__).parent / "Night_Watch_Night_0.json").read_text(encoding="utf-8"))
R_ATO_02_TEXT = FIXTURE["deliveries"][0]["event"]["config"]["rules"]["rules"][0]["text"]
R_ATO_03_TEXT = FIXTURE["deliveries"][4]["event"]["rules"]["rules"][1]["text"]

LATENCIES: list[float] = []
FAILURES: list[str] = []
PASSES = 0


# --------------------------------------------------------------------------- #
# Harness
# --------------------------------------------------------------------------- #
def check(name: str, cond: bool, detail: Any = "") -> None:
    global PASSES
    if cond:
        PASSES += 1
    else:
        FAILURES.append(f"{name} :: {detail}")
        print(f"    [FAIL] {name} :: {detail}")


def post_raw(data: bytes, timeout: float = 9.0) -> tuple[int, dict[str, Any], float]:
    req = urllib.request.Request(
        f"{BASE_URL}/decide", data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, raw = resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        status, raw = err.code, err.read().decode("utf-8")
    elapsed = time.perf_counter() - t0
    LATENCIES.append(elapsed)
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        body = {"_raw": raw}
    return status, body, elapsed


def post(event: Any) -> tuple[int, dict[str, Any]]:
    status, body, _ = post_raw(json.dumps(event, ensure_ascii=False).encode("utf-8"))
    return status, body


def post_timed(event: Any) -> tuple[int, dict[str, Any], float]:
    return post_raw(json.dumps(event, ensure_ascii=False).encode("utf-8"))


def ts(minutes: float = 0, seconds: int = 0) -> str:
    return (T0 + timedelta(minutes=minutes, seconds=seconds)).isoformat()


def sid() -> str:
    return f"T-{uuid.uuid4().hex[:10]}"


def customer(cid: str = "C-101", home: str = "Rajshahi") -> dict[str, Any]:
    return {
        "id": cid, "segment": "SALARIED", "age_band": "26-35", "avg_monthly_out": 30000,
        "home_geo": home, "account_age_days": 1460, "last_active_days": 1,
    }


def rule(rid: str, prio: int, text: str, enabled: bool = True) -> dict[str, Any]:
    return {"id": rid, "priority": prio, "enabled": enabled, "text": text}


def ruleset(rules: list[dict[str, Any]], version: str = "R-T") -> dict[str, Any]:
    return {"version": version, "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": rules}


def env(session: str, seq: int, etype: str, t: str, **kw: Any) -> dict[str, Any]:
    return {"session_id": session, "seq": seq, "received_at": t, "ts": t, "type": etype, **kw}


def start(session: str, accounts: list[tuple[str, str, int]], rules: list[dict[str, Any]] | None = None,
          hold_cap: int = 5, gap_ms: int = 1500, seq: int = 1) -> dict[str, Any]:
    return env(session, seq, "SESSION_START", ts(0), config={
        "night_start": ts(0), "night_end": ts(330),
        "hold_capacity_per_hour": hold_cap, "gap_timeout_ms": gap_ms,
        "accounts": [{"account_id": a, "customer_id": c, "balance": b} for a, c, b in accounts],
        "rules": ruleset(rules or []),
    })


def transfer(session: str, seq: int, t: str, amount: int, acct: str = "A-101", cid: str = "C-101",
             cp: str = "X-771", first_seen: str | None = None, rail: str = "NPSB",
             memo: Any = "rent", device: str = "D-1", geo: str = "Dhaka", **extra: Any) -> dict[str, Any]:
    ev = env(session, seq, "TRANSFER", t, customer=customer(cid), account_id=acct, rail=rail,
             device_id=device, geo=geo,
             counterparty={"account_id": cp, "bank": "Eastern Bank", "name": "Payee", "first_seen": first_seen},
             amount=amount, memo=memo)
    ev.update(extra)
    return ev


def login(session: str, seq: int, t: str, success: bool, cid: str = "C-101", device: str = "D-1") -> dict[str, Any]:
    return env(session, seq, "LOGIN", t, customer=customer(cid), device_id=device, geo="Dhaka", success=success)


def sim_swap(session: str, seq: int, t: str, cid: str = "C-101") -> dict[str, Any]:
    return env(session, seq, "SIM_SWAP", t, customer=customer(cid))


def salary(session: str, seq: int, t: str, amount: int, acct: str = "A-101", cid: str = "C-101") -> dict[str, Any]:
    return env(session, seq, "SALARY_CREDIT", t, customer=customer(cid), account_id=acct, amount=amount,
               source="Employer Ltd")


def remittance(session: str, seq: int, t: str, amount: int, acct: str = "A-101", cid: str = "C-101") -> dict[str, Any]:
    return env(session, seq, "REMITTANCE_IN", t, customer=customer(cid), account_id=acct, amount=amount,
               source_country="AE")


def verdict(session: str, seq: int, t: str, ref_seq: int, v: str) -> dict[str, Any]:
    return env(session, seq, "ANALYST_VERDICT", t, ref_seq=ref_seq, verdict=v)


def probe(session: str, seq: int, t: str, acct: str = "A-101", cid: str = "C-101") -> int:
    """Read a balance without changing it: an impossible transfer is declined before rules run."""
    status, body = post(transfer(session, seq, t, 10**12, acct=acct, cid=cid, first_seen="2020-01-01"))
    assert status == 200 and "balance_after" in body, (status, body)
    return body["balance_after"]


def ok_start(ev: dict[str, Any], name: str) -> None:
    status, body = post(ev)
    check(f"{name}: SESSION_START ACK", status == 200 and body.get("decision") == "ACK", (status, body))


# --------------------------------------------------------------------------- #
# 1. Validation
# --------------------------------------------------------------------------- #
def test_validation() -> None:
    print("[1] Validation (HTTP 400)")
    s = sid()
    ok_start(start(s, [("A-101", "C-101", 50000), ("A-102", "C-102", 1000)]), "validation")

    st, body, _ = post_raw(b"{not json")
    check("MALFORMED_JSON invalid bytes", (st, body) == (400, {"error": "MALFORMED_JSON"}), (st, body))
    st, body, _ = post_raw(b"[]")
    check("MALFORMED_JSON list", (st, body) == (400, {"error": "MALFORMED_JSON"}), (st, body))
    st, body, _ = post_raw(b'{"a": NaN}')
    check("MALFORMED_JSON NaN", (st, body) == (400, {"error": "MALFORMED_JSON"}), (st, body))

    def expect(ev: dict[str, Any], code: str, name: str) -> None:
        st, body = post(ev)
        check(name, (st, body) == (400, {"error": code}), (st, body))

    good = transfer(s, 2, ts(5), 1000)

    ev = dict(good); del ev["amount"]
    expect(ev, "MISSING_FIELD", "MISSING_FIELD amount omitted")
    expect({**good, "amount": None}, "MISSING_FIELD", "MISSING_FIELD amount null")
    expect({**good, "customer": {**customer(), "id": None}}, "MISSING_FIELD", "MISSING_FIELD nested customer.id null")
    ev = dict(good); del ev["session_id"]
    expect(ev, "MISSING_FIELD", "MISSING_FIELD envelope session_id")

    expect({**good, "amount": 0}, "INVALID_FIELD", "INVALID_FIELD amount 0")
    expect({**good, "amount": -5}, "INVALID_FIELD", "INVALID_FIELD amount negative")
    expect({**good, "amount": 1000.5}, "INVALID_FIELD", "INVALID_FIELD amount float")
    expect({**good, "amount": 1000.0}, "INVALID_FIELD", "INVALID_FIELD amount 1000.0")
    expect({**good, "amount": True}, "INVALID_FIELD", "INVALID_FIELD amount bool")
    expect({**good, "amount": "1000"}, "INVALID_FIELD", "INVALID_FIELD amount string")
    expect({**good, "rail": "SWIFT"}, "INVALID_FIELD", "INVALID_FIELD bad rail enum")
    expect({**good, "customer": {**customer(), "segment": "VIP"}}, "INVALID_FIELD", "INVALID_FIELD bad segment enum")
    expect({**good, "ts": "2026-12-10 22:05:00"}, "INVALID_FIELD", "INVALID_FIELD bad ts format")
    expect({**good, "ts": "2026-12-10T22:05:00Z", "received_at": "2026-12-10T22:05:00Z"},
           "INVALID_FIELD", "INVALID_FIELD ts not +06:00")
    expect({**good, "ts": "2026-13-40T22:05:00+06:00", "received_at": "2026-13-40T22:05:00+06:00"},
           "INVALID_FIELD", "INVALID_FIELD impossible date")
    expect({**good, "memo": 123}, "INVALID_FIELD", "INVALID_FIELD memo non-string")
    expect({**good, "seq": 0}, "INVALID_FIELD", "INVALID_FIELD seq 0")

    expect({**good, "type": "WIRE_OUT"}, "UNKNOWN_TYPE", "UNKNOWN_TYPE")
    expect({**good, "session_id": "NOPE-" + uuid.uuid4().hex}, "UNKNOWN_SESSION", "UNKNOWN_SESSION")
    expect({**good, "account_id": "A-999"}, "UNKNOWN_ACCOUNT", "UNKNOWN_ACCOUNT source")
    expect(transfer(s, 2, ts(5), 1000, rail="INTERNAL", cp="A-999"), "UNKNOWN_ACCOUNT",
           "UNKNOWN_ACCOUNT INTERNAL counterparty")
    expect(salary(s, 2, ts(5), 10, acct="A-999"), "UNKNOWN_ACCOUNT", "UNKNOWN_ACCOUNT on credit")

    # External (non-INTERNAL) counterparty not in config is fine.
    # memo omitted succeeds and consumes seq 2 (proving all the 400s above did not).
    ev = dict(good); del ev["memo"]
    st, body = post(ev)
    check("memo omitted -> 200 at seq 2 (400s did not consume seq)",
          st == 200 and body.get("decision") == "APPROVE" and body.get("balance_after") == 49000, (st, body))
    st, body = post(transfer(s, 3, ts(6), 1000, memo=None))
    check("memo null -> 200", st == 200 and body.get("balance_after") == 48000, (st, body))
    st, body = post(transfer(s, 4, ts(7), 500, rail="INTERNAL", cp="A-102", first_seen="2024-01-01"))
    check("INTERNAL transfer to known account -> 200", st == 200 and body.get("balance_after") == 47500, (st, body))
    check("INTERNAL receiver credited", probe(s, 5, ts(8), acct="A-102", cid="C-102") == 1500)


# --------------------------------------------------------------------------- #
# 2. Idempotency
# --------------------------------------------------------------------------- #
def test_idempotency() -> None:
    print("[2] Idempotency & conflicts")
    s = sid()
    ok_start(start(s, [("A-101", "C-101", 20000)]), "idem")
    first = transfer(s, 2, ts(5), 3000)
    st1, b1 = post(first)
    check("first delivery 200", st1 == 200 and b1.get("balance_after") == 17000, (st1, b1))

    st, _ = post(env(s, 3, "RULES_UPDATE", ts(6), rules=ruleset([rule("R-ATO-03", 20, R_ATO_03_TEXT)], "R-2")))
    check("RULES_UPDATE ACK", st == 200)
    st, b = post(transfer(s, 4, ts(7), 5000))
    check("balance changed afterwards", st == 200 and b.get("balance_after") == 12000, (st, b))

    st2, b2 = post(first)
    check("identical resend -> exact cached response", (st2, b2) == (st1, b1), (st2, b2))
    st3, b3 = post({**first, "received_at": ts(5, 30)})
    check("resend with only received_at changed -> cached", (st3, b3) == (st1, b1), (st3, b3))
    st4, b4 = post({**first, "amount": 3001})
    check("modified resend -> 409 PAYLOAD_MISMATCH", (st4, b4) == (409, {"error": "PAYLOAD_MISMATCH"}), (st4, b4))
    st5, b5 = post({**first, "memo": "other"})
    check("modified memo -> 409 PAYLOAD_MISMATCH", (st5, b5) == (409, {"error": "PAYLOAD_MISMATCH"}), (st5, b5))
    st6, b6 = post(start(s, [("A-101", "C-101", 20000)]))
    check("SESSION_START resend -> cached ACK", st6 == 200 and b6.get("decision") == "ACK", (st6, b6))


# --------------------------------------------------------------------------- #
# 3. Out-of-order & gap timeout
# --------------------------------------------------------------------------- #
def test_ooo_and_gap() -> None:
    print("[3] Out-of-order & gap timeout")
    s = sid()
    ok_start(start(s, [("A-101", "C-101", 10000)], gap_ms=1500), "ooo")

    with ThreadPoolExecutor(max_workers=2) as pool:
        f3 = pool.submit(post, transfer(s, 3, ts(6), 2000))
        time.sleep(0.2)
        f2 = pool.submit(post, transfer(s, 2, ts(5), 1000))
        st2, b2 = f2.result()
        st3, b3 = f3.result()
    check("seq2 executed first (balance 9000)", st2 == 200 and b2.get("balance_after") == 9000, (st2, b2))
    check("seq3 executed second (balance 7000)", st3 == 200 and b3.get("balance_after") == 7000, (st3, b3))

    st5, b5, el5 = post_timed(transfer(s, 5, ts(8), 500))
    check("seq5 executes after hole at seq4", st5 == 200 and b5.get("balance_after") == 6500, (st5, b5))
    check(f"seq5 waited ~gap_timeout ({el5:.2f}s)", 1.4 <= el5 <= 2.5, el5)

    time.sleep(4.0)
    st4, b4 = post(transfer(s, 4, ts(7), 100))
    check("late seq4 -> 409 STALE_SEQ", (st4, b4) == (409, {"error": "STALE_SEQ"}), (st4, b4))
    check("late seq4 did not touch balance", probe(s, 6, ts(9)) == 6500)

    # Custom gap_timeout_ms is honoured.
    s2 = sid()
    ok_start(start(s2, [("A-101", "C-101", 10000)], gap_ms=400), "gap400")
    st, _, el = post_timed(transfer(s2, 3, ts(6), 100))
    check(f"gap_timeout_ms=400 honoured ({el:.2f}s)", st == 200 and 0.3 <= el <= 1.2, el)


# --------------------------------------------------------------------------- #
# 4. Concurrency
# --------------------------------------------------------------------------- #
def test_concurrency() -> None:
    print("[4] Concurrency (rush-hour burst)")
    s = sid()
    ok_start(start(s, [("A-101", "C-101", 40000)]), "burst")
    events = [transfer(s, i + 2, ts(5, i), 5000, first_seen="2024-01-01") for i in range(30)]
    with ThreadPoolExecutor(max_workers=32) as pool:
        results = list(pool.map(post, events))
    statuses = [st for st, _ in results]
    ok = [b for st, b in results if b.get("decision") in ("APPROVE", "HOLD")]
    declined = [b for st, b in results if b.get("decision") == "DECLINE" and b.get("reason_codes") == ["INSUFFICIENT_FUNDS"]]
    check("all 30 returned 200", statuses == [200] * 30, statuses)
    check("exactly 8 succeeded", len(ok) == 8, len(ok))
    check("exactly 22 INSUFFICIENT_FUNDS", len(declined) == 22, len(declined))
    balances = [b.get("balance_after") for _, b in results]
    check("never negative, final 0", min(balances) == 0 and results[-1][1].get("balance_after") == 0, balances)
    check("successes debit in strict seq order",
          [b["balance_after"] for _, b in results[:8]] == [35000 - 5000 * i for i in range(8)],
          [b.get("balance_after") for _, b in results[:8]])


# --------------------------------------------------------------------------- #
# 5. Bank mechanics & ledger
# --------------------------------------------------------------------------- #
def test_bank_mechanics() -> None:
    print("[5] Bank mechanics & ledger")

    # ---- FREEZE + frozen account + credits on frozen account ----
    s = sid()
    ok_start(start(s, [("A-101", "C-101", 80000)], rules=[rule("R-ATO-02", 10, R_ATO_02_TEXT)]), "freeze")
    post(sim_swap(s, 2, ts(5)))
    st, b = post(transfer(s, 3, ts(10), 50000))
    check("R-ATO-02 DECLINE", st == 200 and b.get("decision") == "DECLINE"
          and b.get("reason_codes") == ["ACCOUNT_TAKEOVER"] and b.get("matched_rules") == ["R-ATO-02"], (st, b))
    check("FREEZE action emitted", b.get("actions") == [{"type": "FREEZE", "account_id": "A-101"}], b.get("actions"))
    check("DECLINE leaves balance", b.get("balance_after") == 80000, b.get("balance_after"))
    st, b = post(transfer(s, 4, ts(11), 10, first_seen="2024-01-01"))
    check("frozen -> ACCOUNT_FROZEN on transfer", b.get("decision") == "DECLINE"
          and b.get("reason_codes") == ["ACCOUNT_FROZEN"] and b.get("actions") == [], b)
    st, b = post(env(s, 5, "MFS_CASHOUT", ts(12), customer=customer(), account_id="A-101", amount=10,
                     agent_id="AG-1", geo="Dhaka", memo=None))
    check("frozen -> ACCOUNT_FROZEN on cashout", b.get("reason_codes") == ["ACCOUNT_FROZEN"], b)
    st, b = post(salary(s, 6, ts(13), 5000))
    check("SALARY_CREDIT on frozen account credits", b.get("decision") == "APPROVE"
          and b.get("reason_codes") == ["NONE"] and b.get("balance_after") == 85000, b)
    st, b = post(remittance(s, 7, ts(14), 1000))
    check("REMITTANCE_IN on frozen account credits", b.get("decision") == "APPROVE"
          and b.get("reason_codes") == ["NONE"] and b.get("balance_after") == 86000, b)
    st, b = post(env(s, 8, "CARD_TXN", ts(15), customer=customer(), account_id="A-101", amount=10, card_id="K-1",
                     merchant={"id": "M-1", "category": "5411", "country": "BD"}, entry_mode="POS"))
    check("frozen -> ACCOUNT_FROZEN on card", b.get("reason_codes") == ["ACCOUNT_FROZEN"], b)

    # ---- HOLD reserve, capacity per Dhaka clock hour ----
    s = sid()
    ok_start(start(s, [("A-101", "C-101", 100000), ("A-102", "C-102", 0)],
                   rules=[rule("R-ATO-03", 20, R_ATO_03_TEXT)], hold_cap=2), "hold")
    post(login(s, 2, ts(50, 0), False))
    post(login(s, 3, ts(50, 30), False))
    post(sim_swap(s, 4, ts(52)))
    _, h1 = post(transfer(s, 5, ts(55), 1000))
    _, h2 = post(transfer(s, 6, ts(56), 2000))
    _, h3 = post(transfer(s, 7, ts(57), 3000))
    check("HOLD #1 reserves funds", h1.get("decision") == "HOLD" and h1.get("balance_after") == 99000, h1)
    check("HOLD #2 reserves funds", h2.get("decision") == "HOLD" and h2.get("balance_after") == 97000, h2)
    check("HOLD #3 over capacity -> APPROVE HOLD_CAPACITY_EXCEEDED",
          h3.get("decision") == "APPROVE" and h3.get("reason_codes") == ["HOLD_CAPACITY_EXCEEDED"], h3)
    check("over-capacity keeps matched_rules", h3.get("matched_rules") == ["R-ATO-03"], h3.get("matched_rules"))
    check("over-capacity debits balance", h3.get("balance_after") == 94000, h3.get("balance_after"))
    _, h4 = post(transfer(s, 8, ts(61), 500, rail="INTERNAL", cp="A-102", first_seen="2024-01-01"))
    check("new Dhaka hour (23:01) -> HOLD again", h4.get("decision") == "HOLD" and h4.get("balance_after") == 93500, h4)

    # FRAUD on open HOLD releases reserved funds; LEGIT captures; INTERNAL LEGIT credits receiver.
    post(verdict(s, 9, ts(62), 5, "FRAUD"))
    check("FRAUD verdict releases hold #1", probe(s, 10, ts(63)) == 94500)
    post(verdict(s, 11, ts(64), 6, "LEGIT"))
    check("LEGIT verdict captures hold #2 (no refund)", probe(s, 12, ts(65)) == 94500)
    check("receiver not credited before INTERNAL verdict", probe(s, 13, ts(66), acct="A-102", cid="C-102") == 0)
    post(verdict(s, 14, ts(67), 8, "LEGIT"))
    check("INTERNAL LEGIT credits receiver", probe(s, 15, ts(68), acct="A-102", cid="C-102") == 500)
    check("INTERNAL LEGIT keeps sender debited", probe(s, 16, ts(69)) == 94500)
    post(verdict(s, 17, ts(70), 5, "FRAUD"))
    check("double verdict on closed hold is a no-op", probe(s, 18, ts(71)) == 94500)

    # ---- confirmed_fraud propagates to later transfers (unit, rule-independent) ----
    cfg = {"accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
           "hold_capacity_per_hour": 5, "rules": ruleset([])}
    lg = BankLedger(cfg)
    lg.apply_ruleset(ruleset([]))
    lg.process_event(transfer("U", 1, ts(1), 100, acct="A-1", cid="C-1", cp="X-BAD"))
    lg.process_event(verdict("U", 2, ts(2), 1, "FRAUD"))
    ev = transfer("U", 3, ts(3), 100, acct="A-1", cid="C-1", cp="X-BAD")
    state = {"balances": lg.balances, "frozen_accounts": lg.frozen_accounts,
             "confirmed_fraud_payees": lg.confirmed_fraud_payees}
    f = compute_facts(ev, lg.history, state, ["counterparty.confirmed_fraud"])
    check("FRAUD on any TRANSFER -> counterparty.confirmed_fraud true", f == {"counterparty.confirmed_fraud": True}, f)
    f2 = compute_facts(transfer("U", 4, ts(4), 1, acct="A-1", cid="C-1", cp="X-OK"), lg.history, state,
                       ["counterparty.confirmed_fraud"])
    check("other payee not confirmed fraud", f2 == {"counterparty.confirmed_fraud": False}, f2)
    check("FRAUD on APPROVED (not held) transfer does not refund", lg.balances["A-1"] == 9900, lg.balances)


# --------------------------------------------------------------------------- #
# 6. Rule engine & strict typing
# --------------------------------------------------------------------------- #
def leaf(fact: str, op: str, value: Any = None) -> dict[str, Any]:
    return {"fact": fact, "op": op, "value": value}


def crule(rid: str, prio: int, when: dict[str, Any], decision: str = "HOLD", reason: str = "NONE",
          stop: bool = False, freeze: bool = False, enabled: bool = True) -> dict[str, Any]:
    return {"id": rid, "priority": prio, "enabled": enabled, "when": when,
            "then": {"decision": decision, "reason": reason, "freeze": freeze}, "stop": stop}


def cset(*rules: dict[str, Any]) -> dict[str, Any]:
    return {"version": "U", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": list(rules)}


TRUE = leaf("event.type", "eq", "TRANSFER")


def test_rule_engine() -> None:
    print("[6] Rule engine & strict typing")
    ev = {"type": "TRANSFER", "amount": 5000, "memo": "Invest BONUS", "customer": {"id": "C-1"}}

    r = evaluate_ruleset(cset(crule("R-B", 10, TRUE, reason="MULE_ACTIVITY"),
                              crule("R-A", 10, TRUE, reason="CARD_TESTING"),
                              crule("R-0", 5, TRUE, reason="ACCOUNT_TAKEOVER")), ev, {})
    check("priority ASC then id ASC", r["matched_rules"] == ["R-0", "R-A", "R-B"], r)
    check("reason_codes follow match order", r["reason_codes"] == ["ACCOUNT_TAKEOVER", "CARD_TESTING", "MULE_ACTIVITY"], r)

    r = evaluate_ruleset(cset(crule("R-2", 20, TRUE, "DECLINE", "MULE_ACTIVITY"),
                              crule("R-1", 10, TRUE, "HOLD", "ACCOUNT_TAKEOVER", stop=True)), ev, {})
    check("stop:true halts evaluation", r["matched_rules"] == ["R-1"] and r["decision"] == "HOLD", r)
    r = evaluate_ruleset(cset(crule("R-2", 20, TRUE, "DECLINE", "MULE_ACTIVITY", freeze=True),
                              crule("R-1", 10, TRUE, "HOLD", "ACCOUNT_TAKEOVER")), ev, {})
    check("stop:false continues; DECLINE > HOLD", r["matched_rules"] == ["R-1", "R-2"] and r["decision"] == "DECLINE"
          and r["freeze"] is True, r)
    r = evaluate_ruleset(cset(crule("R-1", 10, TRUE, "APPROVE", "NONE"),
                              crule("R-2", 20, TRUE, "HOLD", "CARD_TESTING")), ev, {})
    check("HOLD > APPROVE; NONE dropped next to fraud reason", r["decision"] == "HOLD"
          and r["reason_codes"] == ["CARD_TESTING"], r)
    r = evaluate_ruleset(cset(crule("R-1", 10, TRUE, "HOLD", freeze=True, enabled=False)), ev, {})
    check("disabled rule skipped -> default", r == {"decision": "APPROVE", "reason_codes": ["NONE"],
                                                    "matched_rules": [], "freeze": False}, r)
    r = evaluate_ruleset(cset(crule("R-1", 10, TRUE, "HOLD", freeze=True)), ev, {})
    check("freeze only on DECLINE", r["freeze"] is False, r)

    def holds(when: dict[str, Any], facts: dict[str, Any] | None = None, event: dict[str, Any] | None = None) -> bool:
        return evaluate_ruleset(cset(crule("R", 1, when)), event or ev, facts or {})["decision"] == "HOLD"

    check("is_new eq 1 is false (bool != int)", not holds(leaf("counterparty.is_new", "eq", 1), {"counterparty.is_new": True}))
    check("is_new eq true is true", holds(leaf("counterparty.is_new", "eq", True), {"counterparty.is_new": True}))
    check("count eq true is false", not holds(leaf("f.out_count_10m", "eq", True), {"f.out_count_10m": 1}))
    check("gte on bool fact is false", not holds(leaf("f.out_count_10m", "gte", 0), {"f.out_count_10m": False}))
    check("gte on string fact is false", not holds(leaf("f.out_count_10m", "gte", 0), {"f.out_count_10m": "5"}))
    check("eq string '7000' vs number 7000 false", not holds(leaf("event.amount", "eq", "5000")))
    check("eq case-sensitive", not holds(leaf("event.memo", "eq", "invest bonus")))
    check("neq on missing -> false", not holds(leaf("f.last_memo", "neq", "x")))
    check("neq on null -> false", not holds(leaf("f.last_memo", "neq", "x"), {"f.last_memo": None}))
    check("neq on wrong type -> false", not holds(leaf("f.out_count_10m", "neq", "x"), {"f.out_count_10m": 3}))
    check("not_in on missing -> false", not holds(leaf("f.last_memo", "not_in", ["a"])))
    # Spec 1.4: "In in and not_in, an element of a different type never equals the fact",
    # so a number equals none of a list of strings -> not_in is true, in is false.
    check("not_in with differently-typed elements -> true (spec 1.4)",
          holds(leaf("f.out_count_10m", "not_in", ["3"]), {"f.out_count_10m": 3}))
    check("in with differently-typed elements -> false",
          not holds(leaf("f.out_count_10m", "in", ["3", True]), {"f.out_count_10m": 3}))
    check("not_in on null -> false", not holds(leaf("f.last_memo", "not_in", ["a"]), {"f.last_memo": None}))
    check("not(neq on missing) -> true", holds({"not": leaf("f.last_memo", "neq", "x")}))
    check("not(not_in on null) -> true", holds({"not": leaf("f.last_memo", "not_in", ["a"])}, {"f.last_memo": None}))
    check("in [] -> false", not holds(leaf("event.memo", "in", [])))
    check("not_in [] -> true", holds(leaf("event.memo", "not_in", [])))
    check("in strict per element", not holds(leaf("event.amount", "in", ["5000", True])) and holds(leaf("event.amount", "in", [5000])))
    check("is_missing on absent", holds(leaf("f.last_memo", "is_missing")))
    check("is_missing on null", holds(leaf("f.last_memo", "is_missing"), {"f.last_memo": None}))
    check("is_missing on present false", not holds(leaf("event.memo", "is_missing")))
    check("unknown keyword counts as missing", holds(leaf("unknown.risk_score", "is_missing"))
          and not holds(leaf("unknown.risk_score", "neq", 1)))
    check("event.* path missing nested -> missing", holds(leaf("event.merchant.category", "is_missing")))
    check("all([]) nesting / any", holds({"all": [TRUE, {"any": [leaf("event.amount", "gt", 9999), TRUE]}]}))
    check("empty all is true (spec 1.3)", holds({"all": []}))
    check("empty any is false (spec 1.3)", not holds({"any": []}))

    import asyncio
    from rule_compiler import CompilationError, _validate_compiled, compile_ruleset
    then = {"decision": "HOLD", "reason": "NONE", "freeze": True}
    try:
        c = _validate_compiled({"when": {"all": [{"any": []}, {"all": []}]}, "then": then, "stop": False})
        check("compiler accepts empty all/any", c["when"] == {"all": [{"any": []}, {"all": []}]}, c)
        check("compiler forces freeze=false on non-DECLINE", c["then"]["freeze"] is False, c)
    except CompilationError as e:
        check("compiler accepts empty all/any", False, e)
    c = _validate_compiled({"when": {"fact": "risk score", "op": "gt", "value": 5}, "then": then, "stop": True})
    check("compiler maps unknown concept to unknown.*", c["when"]["fact"].startswith("unknown."), c["when"])

    rs = ruleset([rule("R-ATO-02", 10, R_ATO_02_TEXT), rule("R-ATO-03", 20, R_ATO_03_TEXT),
                  rule("R-OFF", 30, "anything at all, never compiled", enabled=False)])
    t = time.perf_counter()
    out = asyncio.run(compile_ruleset(rs))
    el = time.perf_counter() - t
    check(f"cached compile is instant ({el*1000:.1f}ms)", el < 0.05, el)
    check("disabled rule not compiled / dropped", [r["id"] for r in out["rules"]] == ["R-ATO-02", "R-ATO-03"], out)

    check("contains_any case-insensitive", holds(leaf("event.memo", "contains_any", ["bonus"])))
    check("contains_any no match", not holds(leaf("event.memo", "contains_any", ["lottery"])))
    check("contains_any [] -> false", not holds(leaf("event.memo", "contains_any", [])))
    check("contains_any '' matches any present string", holds(leaf("event.memo", "contains_any", [""])))
    check("contains_any '' on missing -> false", not holds(leaf("f.last_memo", "contains_any", [""])))
    check("contains_any on non-string fact false", not holds(leaf("event.amount", "contains_any", ["5"])))
    nfd = "cafe\u0301 PAYMENT"  # e + combining acute (NFD)
    check("contains_any NFC normalises", holds(leaf("event.memo", "contains_any", ["caf\u00e9"]), event={**ev, "memo": nfd}))
    bangla = "আপনার লটারি পুরস্কার বোনাস"
    check("contains_any Bangla substring", holds(leaf("event.memo", "contains_any", ["লটারি"]), event={**ev, "memo": bangla}))
    check("contains_any Banglish case-insensitive",
          holds(leaf("event.memo", "contains_any", ["bkash agent"]), event={**ev, "memo": "Pls send to BKASH Agent now"}))
    # Bangla vowel sign composed vs decomposed (ো = ে + া in NFD-ish order)
    composed, decomposed = "\u09cb", "\u09c7\u09be"
    check("contains_any Bangla NFC composed/decomposed",
          holds(leaf("event.memo", "contains_any", ["ব" + composed + "নাস"]), event={**ev, "memo": "ব" + decomposed + "নাস"}))


def test_rule_engine_live() -> None:
    print("[6b] Rule engine live: priority + stop with both Night 0 rules matching")
    s = sid()
    ok_start(start(s, [("A-101", "C-101", 100000)],
                   rules=[rule("R-ATO-03", 20, R_ATO_03_TEXT), rule("R-ATO-02", 10, R_ATO_02_TEXT)]), "stop-live")
    post(login(s, 2, ts(5), False))
    post(login(s, 3, ts(6), False))
    post(sim_swap(s, 4, ts(7)))
    st, b = post(transfer(s, 5, ts(10), 60000))
    check("both match but R-ATO-02 (prio 10, stop) wins alone",
          b.get("matched_rules") == ["R-ATO-02"] and b.get("decision") == "DECLINE"
          and b.get("actions") == [{"type": "FREEZE", "account_id": "A-101"}], b)
    st, b = post(transfer(s, 6, ts(11), 10, first_seen="2024-01-01"))
    check("after freeze -> ACCOUNT_FROZEN", b.get("reason_codes") == ["ACCOUNT_FROZEN"], b)


# --------------------------------------------------------------------------- #
# 7. Facts & features
# --------------------------------------------------------------------------- #
def test_facts() -> None:
    print("[7] Facts & features accuracy")
    now = ts(60)

    def fx(key: str, event: dict[str, Any], history: list[dict[str, Any]]) -> Any:
        return compute_facts(event, history, {"balances": {"A-101": 1}, "confirmed_fraud_payees": set()}, [key])[key]

    cur = transfer("U", 99, now, 100)
    at_edge = login("U", 1, ts(15), False)          # exactly t-45m
    before_edge = login("U", 2, ts(14, 59), False)  # t-45m-1s
    at_now = login("U", 3, now, False)              # exactly t
    check("window lower bound inclusive", fx("f.failed_logins_45m", cur, [at_edge]) == 1)
    check("window excludes t-W-1s", fx("f.failed_logins_45m", cur, [before_edge]) == 0)
    check("window upper bound inclusive (same ts)", fx("f.failed_logins_45m", cur, [at_now]) == 1)
    check("successful logins not counted", fx("f.failed_logins_45m", cur, [login("U", 4, ts(50), True)]) == 0)
    check("other customer not counted", fx("f.failed_logins_45m", cur, [login("U", 5, ts(50), False, cid="C-9")]) == 0)

    out_prev = transfer("U", 10, ts(55), 700)
    check("f.out_count_10m excludes current", fx("f.out_count_10m", cur, []) == 0)
    check("f.out_count_10m counts prior", fx("f.out_count_10m", cur, [out_prev]) == 1)
    check("f.out_sum_30m excludes current", fx("f.out_sum_30m", cur, [out_prev]) == 700)
    check("f.out_sum_30m_inc includes current", fx("f.out_sum_30m_inc", cur, [out_prev]) == 800)
    check("f.senders_15m includes current", fx("f.senders_15m", cur, []) == 1)
    check("f.senders_to_cp_60m includes current", fx("f.senders_to_cp_60m", cur, []) == 1)
    check("f.cp_senders_30m includes current", fx("f.cp_senders_30m", cur, []) == 1)
    other_sender = transfer("U", 11, ts(50), 5, acct="A-202", cid="C-202")
    check("f.cp_senders_30m distinct accounts", fx("f.cp_senders_30m", cur, [other_sender, out_prev]) == 2)
    check("f.payers_60m excludes current", fx("f.payers_60m", cur, [other_sender]) == 1)

    co = env("U", 99, "MFS_CASHOUT", now, customer=customer(), account_id="A-101", amount=300, agent_id="AG-2", geo="Dhaka")
    co_prev = env("U", 20, "MFS_CASHOUT", ts(10), customer=customer(), account_id="A-101", amount=900, agent_id="AG-1", geo="Dhaka")
    check("f.agents_90m includes current", fx("f.agents_90m", co, []) == 1)
    check("f.agents_90m distinct", fx("f.agents_90m", co, [co_prev]) == 2)
    check("f.cashouts_10m excludes current", fx("f.cashouts_10m", co, []) == 0)
    check("f.cash_max_45m excludes current / out of window", fx("f.cash_max_45m", co, [co_prev]) is None)

    card = env("U", 99, "CARD_TXN", now, customer=customer(), account_id="A-101", amount=5000, card_id="K-1",
               merchant={"id": "M", "category": "5411", "country": "BD"}, entry_mode="ONLINE")
    card_prev = {**card, "seq": 30, "ts": ts(30), "received_at": ts(30), "amount": 50}
    check("f.card_max_120m includes current", fx("f.card_max_120m", card, [card_prev]) == 5000)
    check("f.card_max_30m excludes current", fx("f.card_max_30m", card, [card_prev]) == 50)
    check("f.small_card_10m filter + window", fx("f.small_card_10m", card, [card_prev]) == 0)

    sw = sim_swap("U", 40, ts(45))
    check("f.mins_since_sim_swap floor minutes", fx("f.mins_since_sim_swap", cur, [sw]) == 15)
    check("f.mins_since_sim_swap none -> None", fx("f.mins_since_sim_swap", cur, []) is None)
    check("counterparty.is_new on null first_seen", fx("counterparty.is_new", cur, []) is True)
    check("built-in on non-TRANSFER -> None", fx("counterparty.is_new", co, []) is None)


def test_facts_live() -> None:
    print("[7b] Facts in responses: only enabled-rule non-event facts")
    s = sid()
    ok_start(start(s, [("A-101", "C-101", 100000)],
                   rules=[rule("R-ATO-02", 10, R_ATO_02_TEXT), rule("R-ATO-03", 20, R_ATO_03_TEXT, enabled=False)]),
             "facts-live")
    st, b = post(transfer(s, 2, ts(10), 1000, first_seen="2024-01-01"))
    facts = b.get("facts", {})
    check("facts keys exactly enabled rule's non-event facts",
          list(facts) == ["f.mins_since_sim_swap", "counterparty.is_new", "f.out_count_10m"], facts)
    check("no event.* in facts", not any(k.startswith("event.") for k in facts), facts)
    check("disabled rule's fact absent", "f.failed_logins_45m" not in facts, facts)
    check("fact values", facts == {"f.mins_since_sim_swap": None, "counterparty.is_new": False, "f.out_count_10m": 0}, facts)

    st, _ = post(env(s, 3, "RULES_UPDATE", ts(11), rules=ruleset([rule("R-ATO-02", 10, R_ATO_02_TEXT, enabled=False),
                                                                    rule("R-ATO-03", 20, R_ATO_03_TEXT)], "R-3")))
    check("RULES_UPDATE (swap enabled) ACK", st == 200)
    st, b = post(transfer(s, 4, ts(12), 1000, first_seen="2024-01-01"))
    check("facts follow new active ruleset", list(b.get("facts", {})) == ["f.failed_logins_45m", "f.mins_since_sim_swap"], b.get("facts"))

    st, _ = post(env(s, 5, "RULES_UPDATE", ts(13), rules=ruleset([], "R-4")))
    st, b = post(transfer(s, 6, ts(14), 1000, first_seen="2024-01-01"))
    check("empty ruleset -> facts {}", b.get("facts") == {} and b.get("decision") == "APPROVE", b)


# --------------------------------------------------------------------------- #
# 8. Session isolation
# --------------------------------------------------------------------------- #
def test_isolation() -> None:
    print("[8] Session isolation (5 sessions, same A-101 / C-101)")
    sessions = [sid() for _ in range(5)]
    rules = [rule("R-ATO-03", 20, R_ATO_03_TEXT)]

    def run(i: int) -> tuple[int, dict[str, Any], int]:
        s = sessions[i]
        post(start(s, [("A-101", "C-101", 10000 * (i + 1))], rules=rules))
        seq = 2
        if i == 0:  # only session 0 sees the ATO pattern
            post(login(s, 2, ts(5), False)); post(login(s, 3, ts(6), False)); post(sim_swap(s, 4, ts(7)))
            seq = 5
        st, b = post(transfer(s, seq, ts(10), 1000 * (i + 1), first_seen="2024-01-01"))
        return i, b, seq

    with ThreadPoolExecutor(max_workers=5) as pool:
        out = list(pool.map(run, range(5)))
    for i, b, seq in out:
        expected_dec = "HOLD" if i == 0 else "APPROVE"
        check(f"session {i} decision {expected_dec}", b.get("decision") == expected_dec, b)
        check(f"session {i} balance isolated", b.get("balance_after") == 9000 * (i + 1), b.get("balance_after"))
        fl = b.get("facts", {}).get("f.failed_logins_45m")
        check(f"session {i} features isolated", fl == (2 if i == 0 else 0), b.get("facts"))
    # seq numbering is per-session: seq 2 in session 1 unaffected by session 0's seq 2..5
    st, b = post(transfer(sessions[1], 3, ts(11), 1, first_seen="2024-01-01"))
    check("per-session seq counters", st == 200 and b.get("balance_after") == 17999, (st, b))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    global BASE_URL
    ap = argparse.ArgumentParser(description="Night Watch 9-dimension adversarial suite")
    ap.add_argument("--url", default=BASE_URL)
    BASE_URL = ap.parse_args().url.rstrip("/")

    with urllib.request.urlopen(f"{BASE_URL}/health", timeout=5) as r:
        check("GET /health", r.status == 200 and json.loads(r.read()) == {"status": "ok"})

    tests = [test_validation, test_idempotency, test_ooo_and_gap, test_concurrency, test_bank_mechanics,
             test_rule_engine, test_rule_engine_live, test_facts, test_facts_live, test_isolation]
    for t in tests:
        before = len(FAILURES)
        try:
            t()
        except Exception as e:  # report and continue
            import traceback
            traceback.print_exc()
            FAILURES.append(f"{t.__name__} crashed: {e!r}")
        print(f"    -> {'PASS' if len(FAILURES) == before else 'FAIL'}")

    print("[9] Latency")
    mx = max(LATENCIES) if LATENCIES else 0.0
    check(f"every /decide < 8s (max {mx:.3f}s over {len(LATENCIES)} requests)", mx < 8.0, mx)
    non_gap = sorted(LATENCIES)[-5:]
    print(f"    slowest 5: {[round(x, 3) for x in non_gap]}")

    print("-" * 60)
    print(f"ALL-DIMENSIONS RESULT: {PASSES} passed, {len(FAILURES)} failed")
    for f in FAILURES:
        print("  FAIL:", f)
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())

"""
rule_compiler.py — Compiles natural-English Night Watch rules into rule AST JSON.

Public API:
    class CompilationError(Exception)
    async def compile_ruleset(ruleset_dict: dict) -> dict
    async def compile_rule_text(text: str) -> dict

Provider selection (env):
    LLM_PROVIDER=gemini|openai   (optional; auto-detected from available keys, Gemini first)
    GEMINI_API_KEY               -> google-genai, model GEMINI_MODEL (default gemini-3.5-flash),
                                    backup models GEMINI_FALLBACK_MODEL, comma-separated
                                    (default gemini-3.6-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite;
                                    set it to "" to disable)
    OPENAI_API_KEY               -> openai,       model OPENAI_MODEL (default gpt-4o-mini)
    RULE_COMPILE_BUDGET          total seconds allowed per rule (default 5.7; the session
                                    manager stops waiting at 6.0)
    RULE_COMPILE_HEDGE_AFTER     seconds before a backup request is raced against a slow one (default 2.0)
    RULE_COMPILE_MAX_ATTEMPTS    max LLM requests per rule, including backups (default 6)
    RULE_COMPILE_MAX_IN_FLIGHT   max requests racing at once for one rule (default 2)

Latency: each uncached rule races hedged requests until one returns a valid AST or the
budget runs out. A backup starts when the requests in flight have been silent for
HEDGE_AFTER seconds, or shortly after one fails (503, invalid output, ...), with a short
backoff after repeated failures. Attempts rotate through the primary and backup models,
which have separate capacity and separate free-tier quotas. A model answering 404 is
skipped for the rest of the process; one answering 429 is skipped for the rest of that rule.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import os
import re
from typing import Any

from rule_evaluator import KNOWN_KEYWORDS, VALID_DECISIONS, VALID_OPS

log = logging.getLogger("rule_compiler")


class CompilationError(Exception):
    pass


VALID_REASONS = frozenset({
    "ACCOUNT_TAKEOVER", "MULE_ACTIVITY", "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING", "DORMANT_REACTIVATION", "NONE",
})

TOTAL_BUDGET = float(os.getenv("RULE_COMPILE_BUDGET", "5.7"))
HEDGE_AFTER = float(os.getenv("RULE_COMPILE_HEDGE_AFTER", "2.0"))
MAX_ATTEMPTS = max(1, int(os.getenv("RULE_COMPILE_MAX_ATTEMPTS", "6")))
MAX_IN_FLIGHT = max(1, int(os.getenv("RULE_COMPILE_MAX_IN_FLIGHT", "2")))
# Do not start a new request with less than this many seconds left: it could not finish.
MIN_LAUNCH_WINDOW = 0.8
# Backoff before relaunching after a failure: BACKOFF_STEP * consecutive failures, capped.
BACKOFF_STEP = 0.2
BACKOFF_MAX = 0.8

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_GEMINI_FALLBACK = "gemini-3.6-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

# --------------------------------------------------------------------------- #
# System prompt
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = r"""You are a compiler that translates ONE English bank-fraud rule into a JSON rule AST.
Output ONLY a single JSON object, no prose, with exactly this shape:
{"when": <condition>, "then": {"decision": "APPROVE"|"HOLD"|"DECLINE", "reason": "<REASON>", "freeze": true|false}, "stop": true|false}

<condition> is one of:
  {"all": [<condition>, ...]}         every sub-condition true ("and", "all of", "both", "three things come together")
  {"any": [<condition>, ...]}         at least one true ("or", "either ... or")
  {"not": <condition>}                "it is not the case that ..."
  {"fact": "<keyword>", "op": "<op>", "value": <json value>}

<op> is one of: eq, neq, gt, gte, lt, lte, in, not_in, contains_any, is_missing

DESK SPEAKING CONVENTIONS (follow exactly):
- "X or more", "at least X"                -> gte X
- "X or less", "no more than X", "X ... ago or less" -> lte X
- "more than X", "over X"                  -> gt X
- "less than X", "under X", "fewer than X" -> lt X
- "is", "equals", "is exactly"             -> eq
- "is not equal to", "is something other than" -> neq
- "it is not the case that ..."            -> {"not": ...}
- "is missing or null"                     -> is_missing (value: null)
- "is one of"                              -> in (value: list)
- "is none of"                             -> not_in (value: list)
- "contains any of these, ignoring case:"  -> contains_any (value: list of strings, copied verbatim)
- STRICT TYPES: "the number 1" -> 1 ; "the string \"7000\"" -> "7000" ; true/false -> JSON booleans.
  Plain amounts/counts ("50000 Taka", "2 times") are numbers. Never quote numbers unless the text says "the string".
- Copy string literals exactly as written (case-sensitive), without surrounding quotes.
- If the rule mentions a concept NOT in the keyword table (e.g. "risk score", or a time window that has no
  matching feature such as 50 minutes), use the placeholder keyword "unknown.<snake_case_name>"
  (e.g. "unknown.risk_score", "unknown.failed_logins_50m"). NEVER substitute a feature with a different window.
- Event type mentions map to event.type eq: "a transfer" -> "TRANSFER", "MFS cash-out" -> "MFS_CASHOUT",
  "card payment/transaction" -> "CARD_TXN", "bill payment" -> "BILL_PAY", "login" -> "LOGIN",
  "SIM swap event" -> "SIM_SWAP", "device change" -> "DEVICE_CHANGE", "password reset" -> "PASSWORD_RESET".
- "a payee/counterparty they have never paid before", "new payee" -> {"fact":"counterparty.is_new","op":"eq","value":true}
- "the account already made/sent N outgoing payments in the M minutes before this one" -> f.out_count_<M>m (or f.out_cnt_60m for 60)
- "SIM was swapped M minutes ago or less" -> {"fact":"f.mins_since_sim_swap","op":"lte","value":M}
- "failed to log in N or more times in the M minutes before" -> f.failed_logins_<M>m gte N (f.failed_25m for 25)

THEN:
- decision: "decline" -> DECLINE, "hold"/"hold for the analysts"/"review" -> HOLD, "approve"/"allow"/"let it through" -> APPROVE.
- reason: one of ACCOUNT_TAKEOVER, MULE_ACTIVITY, SOCIAL_ENGINEERING_SCAM, CARD_TESTING, DORMANT_REACTIVATION, NONE.
  "account takeover" -> ACCOUNT_TAKEOVER, "mule" -> MULE_ACTIVITY, "scam"/"social engineering" -> SOCIAL_ENGINEERING_SCAM,
  "card testing" -> CARD_TESTING, "dormant (account) reactivation" -> DORMANT_REACTIVATION, otherwise NONE.
- freeze: true ONLY if decision is DECLINE and the text says to freeze the account; else false.
- stop: true if the text says "don't check any further rules" (or equivalent); false if "keep checking the rest" or unstated.

KEYWORD TABLE (use ONLY these, or "unknown.<name>"):
Copy keywords exactly. Every field of the current event starts with "event." (e.g. "the payee's first-seen date"
-> "event.counterparty.first_seen", never "counterparty.first_seen"). Built-in facts (account.*, txn.*,
counterparty.*) never start with "event.". Features always start with "f.".
Event fields: event.type, event.amount, event.account_id, event.customer.id, event.customer.segment,
event.customer.age_band, event.customer.account_age_days, event.customer.last_active_days,
event.customer.avg_monthly_out, event.customer.home_geo, event.geo, event.device_id, event.rail, event.memo,
event.counterparty.account_id, event.counterparty.bank, event.counterparty.name, event.counterparty.first_seen,
event.agent_id, event.card_id, event.merchant.id, event.merchant.category, event.merchant.country,
event.entry_mode, event.biller_category, event.source, event.source_country, event.success,
event.old_device_id, event.new_device_id, event.method, event.beneficiary.account_id, event.beneficiary.bank,
event.beneficiary.name, event.ref_seq, event.verdict

Built-in facts:
account.balance (current balance), txn.hour (local hour 0-23), txn.geo_is_home (bool: event.geo == home_geo),
txn.amount_pct_of_monthly_avg (amount as % of avg_monthly_out), counterparty.is_new (bool: never paid before),
counterparty.first_seen_days (days since first seen), counterparty.confirmed_fraud (bool),
counterparty.mins_since_beneficiary_add (minutes since this beneficiary was added)

Features (f.*):
f.agents_90m: distinct agent_id over MFS_CASHOUT, same account_id, 90m, includes current
f.bills_20m: count BILL_PAY, same account_id, 20m, excludes current
f.card_cnt_5m / f.card_count_10m / f.card_txn_15m / f.card_30m: count CARD_TXN, same card_id, 5/10/15/30m, excludes current
f.card_max_30m: max amount CARD_TXN, same card_id, 30m, excludes current
f.card_max_120m: max amount CARD_TXN, same card_id, 120m, includes current
f.small_card_10m: count CARD_TXN with amount<=100, same card_id, 10m, excludes current
f.cashouts_10m: count MFS_CASHOUT, same account_id, 10m, excludes current
f.cash_count_60m: count MFS_CASHOUT, same customer.id, 60m, excludes current
f.cash_max_45m: max amount MFS_CASHOUT, same account_id, 45m, excludes current
f.cp_senders_30m: distinct account_id sending TRANSFER to same counterparty.account_id, 30m, includes current
f.payers_60m: distinct account_id sending TRANSFER to same counterparty.account_id, 60m, excludes current
f.senders_15m / f.senders_to_cp_60m: distinct account_id sending TRANSFER to same counterparty.account_id, 15m/60m, includes current
f.cust_amt_60m: sum amount TRANSFER/LOGIN, same customer.id, 60m, excludes current
f.dev_big_60m: count TRANSFER/MFS_CASHOUT with amount>=10000, same device_id, 60m, excludes current
f.dev_fail_30m: count failed LOGIN, same device_id, 30m, excludes current
f.dev_people_60m: distinct customer.id on LOGIN/TRANSFER, same device_id, 60m, excludes current
f.devices_60m: distinct device_id on LOGIN, same customer.id, 60m, excludes current
f.failed_25m / f.failed_logins_20m / f.failed_logins_30m / f.failed_logins_45m / f.failed_logins_60m:
  count failed LOGIN (success==false), same customer.id, 25/20/30/45/60m, excludes current
f.last_memo: latest TRANSFER memo, same account_id
f.last_out_memo: latest TRANSFER/MFS_CASHOUT memo, same account_id
f.last_reset_method: latest PASSWORD_RESET method, same customer.id
f.new_device: latest DEVICE_CHANGE new_device_id, same customer.id
f.mins_since_device_change, f.mins_since_fail, f.mins_since_login, f.mins_since_out, f.mins_since_reset,
f.mins_since_sim_swap: minutes since the latest such event for this customer/account
f.out_count_10m / f.out_count_15m / f.out_count_20m / f.out_count_25m / f.out_count_30m / f.out_cnt_60m:
  count outgoing payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY), same account_id, excludes current
f.out_new_sum_90m: sum amount TRANSFER to never-seen counterparties, same account_id, 90m, excludes current
f.out_sum_30m_inc: sum amount outgoing payments, same account_id, 30m, includes current
f.out_sum_15m / f.out_sum_30m / f.out_sum_60m / f.out_sum_90m: sum amount outgoing payments, same account_id, excludes current
f.tr_max_60m: max amount TRANSFER, same account_id, 60m, excludes current

EXAMPLES

Rule: "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules."
Output: {"when":{"all":[{"fact":"f.mins_since_sim_swap","op":"lte","value":60},{"fact":"event.type","op":"eq","value":"TRANSFER"},{"fact":"counterparty.is_new","op":"eq","value":true},{"any":[{"fact":"event.amount","op":"gte","value":50000},{"fact":"f.out_count_10m","op":"gte","value":1}]}]},"then":{"decision":"DECLINE","reason":"ACCOUNT_TAKEOVER","freeze":true},"stop":true}

Rule: "Decline it as an account takeover and freeze the account when three things come together: the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. Once that matches, don't check any further rules."
Output: {"when":{"all":[{"fact":"f.mins_since_sim_swap","op":"lte","value":60},{"fact":"event.type","op":"eq","value":"TRANSFER"},{"fact":"counterparty.is_new","op":"eq","value":true},{"any":[{"fact":"event.amount","op":"gte","value":50000},{"fact":"f.out_count_10m","op":"gte","value":1}]}]},"then":{"decision":"DECLINE","reason":"ACCOUNT_TAKEOVER","freeze":true},"stop":true}

Rule: "If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest."
Output: {"when":{"all":[{"fact":"f.failed_logins_45m","op":"gte","value":2},{"fact":"f.mins_since_sim_swap","op":"lte","value":60}]},"then":{"decision":"HOLD","reason":"ACCOUNT_TAKEOVER","freeze":false},"stop":false}
"""

# --------------------------------------------------------------------------- #
# Validation / normalization
# --------------------------------------------------------------------------- #
_JSON_SCALARS = (str, int, float, bool, type(None))


def _repair_keyword(fact: str) -> str:
    """Map a keyword to the table, fixing a wrong or missing prefix.

    The LLM sometimes drops or adds a prefix ("counterparty.first_seen" for
    "event.counterparty.first_seen", "event.counterparty.is_new" for the built-in
    "counterparty.is_new"), or wraps a real keyword in "unknown.". Each is mapped to the
    keyword it clearly means. Anything still not in the table becomes "unknown.<name>"
    so it evaluates as missing.
    """
    if fact in KNOWN_KEYWORDS:
        return fact
    base = fact[len("unknown."):] if fact.startswith("unknown.") else fact
    candidates = (
        base,
        "event." + base,
        "f." + base,
        base[len("event."):] if base.startswith("event.") else None,
        base[len("f."):] if base.startswith("f.") else None,
    )
    for cand in candidates:
        if cand and cand in KNOWN_KEYWORDS:
            if cand != fact:
                log.info("repaired keyword %r -> %r", fact, cand)
            return cand
    return "unknown." + re.sub(r"[^A-Za-z0-9_.]", "_", base)


def _validate_condition(node: Any, path: str = "when") -> dict:
    if not isinstance(node, dict):
        raise CompilationError(f"{path}: condition must be an object")
    keys = set(node.keys())
    for combo in ("all", "any"):
        if combo in node:
            if keys != {combo}:
                raise CompilationError(f"{path}: '{combo}' node has extra keys {keys}")
            items = node[combo]
            # Empty lists are legal: an empty "all" is true, an empty "any" is false.
            if not isinstance(items, list):
                raise CompilationError(f"{path}.{combo}: must be a list")
            return {combo: [_validate_condition(c, f"{path}.{combo}[{i}]") for i, c in enumerate(items)]}
    if "not" in node:
        if keys != {"not"}:
            raise CompilationError(f"{path}: 'not' node has extra keys {keys}")
        return {"not": _validate_condition(node["not"], f"{path}.not")}
    if "fact" in node:
        fact, op = node.get("fact"), node.get("op")
        if not isinstance(fact, str) or not fact:
            raise CompilationError(f"{path}: fact must be a non-empty string")
        fact = _repair_keyword(fact)
        if op not in VALID_OPS:
            raise CompilationError(f"{path}: invalid op {op!r}")
        value = node.get("value")
        if op == "is_missing":
            value = None
        elif op in ("in", "not_in"):
            if not isinstance(value, list) or not all(isinstance(v, _JSON_SCALARS) for v in value):
                raise CompilationError(f"{path}: '{op}' needs a list of scalars")
        elif op == "contains_any":
            if not isinstance(value, list) or not all(type(v) is str for v in value):
                raise CompilationError(f"{path}: contains_any needs a list of strings")
        elif op in ("gt", "gte", "lt", "lte"):
            if type(value) not in (int, float):
                raise CompilationError(f"{path}: '{op}' needs a numeric value")
        else:  # eq / neq
            if not isinstance(value, _JSON_SCALARS) or value is None:
                raise CompilationError(f"{path}: '{op}' needs a scalar value")
        return {"fact": fact, "op": op, "value": value}
    raise CompilationError(f"{path}: unrecognised condition node {keys}")


def _validate_compiled(obj: Any) -> dict:
    if not isinstance(obj, dict):
        raise CompilationError("LLM output is not a JSON object")
    when = _validate_condition(obj.get("when"))
    then = obj.get("then")
    if not isinstance(then, dict):
        raise CompilationError("missing 'then'")
    decision = str(then.get("decision", "")).upper()
    if decision not in VALID_DECISIONS:
        raise CompilationError(f"invalid decision {decision!r}")
    reason = str(then.get("reason", "")).upper()
    if reason not in VALID_REASONS:
        raise CompilationError(f"invalid reason {reason!r}")
    freeze = then.get("freeze") is True and decision == "DECLINE"
    stop = obj.get("stop") is True
    return {"when": when, "then": {"decision": decision, "reason": reason, "freeze": freeze}, "stop": stop}


def _parse_json(text: str) -> Any:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise


# --------------------------------------------------------------------------- #
# LLM providers
# --------------------------------------------------------------------------- #
_gemini_client = None
_openai_client = None


def _provider() -> str:
    p = os.getenv("LLM_PROVIDER", "").strip().lower()
    if p in ("gemini", "openai"):
        return p
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    raise CompilationError("No LLM configured: set GEMINI_API_KEY or OPENAI_API_KEY")


def _user_prompt(text: str) -> str:
    return f"Rule: {json.dumps(text, ensure_ascii=False)}\nOutput:"


def _model_sequence() -> list[str]:
    """Models to rotate through, primary first, without duplicates."""
    if _provider() == "gemini":
        primary = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
        fallbacks = os.getenv("GEMINI_FALLBACK_MODEL", DEFAULT_GEMINI_FALLBACK)
        models = [primary] + [m.strip() for m in fallbacks.split(",") if m.strip()]
        return list(dict.fromkeys(models))
    return [os.getenv("OPENAI_MODEL", "").strip() or DEFAULT_OPENAI_MODEL]


# Models that answered 404 (retired / not offered to this key): never used again.
_DEAD_MODELS: set[str] = set()


def _status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    m = re.match(r"\s*(\d{3})\b", str(exc))
    return int(m.group(1)) if m else None


# Models that rejected our thinking setting with 400 INVALID_ARGUMENT: send them none.
_NO_THINKING_MODELS: set[str] = set()


def _thinking_config(types: Any, model: str) -> Any:
    """Least thinking each model family accepts (lowest latency), or None."""
    if model in _NO_THINKING_MODELS:
        return None
    try:
        if model.startswith("gemini-2.5"):
            return types.ThinkingConfig(thinking_budget=0)
        if model.startswith("gemini-3"):
            # gemini-3.x rejects thinking_budget=0; MINIMAL is the lowest level it accepts.
            return types.ThinkingConfig(thinking_level="MINIMAL")
    except Exception:  # SDK without these fields
        return None
    return None


def _is_invalid_argument(exc: BaseException) -> bool:
    return getattr(exc, "code", None) == 400 or "INVALID_ARGUMENT" in str(exc)


async def _call_gemini(text: str, model: str) -> str:
    global _gemini_client
    from google import genai
    from google.genai import types

    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    cfg_kwargs: dict[str, Any] = dict(
        system_instruction=SYSTEM_PROMPT,
        temperature=0,
        response_mime_type="application/json",
    )
    thinking = _thinking_config(types, model)
    if thinking is not None:
        cfg_kwargs["thinking_config"] = thinking
    try:
        resp = await _gemini_client.aio.models.generate_content(
            model=model,
            contents=_user_prompt(text),
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
    except Exception as exc:
        if thinking is not None and _is_invalid_argument(exc):
            # This model does not accept our thinking setting: retry once without it,
            # and never send it to this model again.
            _NO_THINKING_MODELS.add(model)
            log.warning("model %s rejected thinking_config; retrying without it", model)
            cfg_kwargs.pop("thinking_config", None)
            resp = await _gemini_client.aio.models.generate_content(
                model=model,
                contents=_user_prompt(text),
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
        else:
            raise
    return resp.text or ""


async def _call_openai(text: str, model: str) -> str:
    global _openai_client
    from openai import AsyncOpenAI

    if _openai_client is None:
        _openai_client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=0)
    resp = await _openai_client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_prompt(text)},
        ],
    )
    return resp.choices[0].message.content or ""


async def _llm_compile_once(text: str, model: str) -> dict:
    call = _call_gemini if _provider() == "gemini" else _call_openai
    raw = await call(text, model)
    try:
        obj = _parse_json(raw)
    except (json.JSONDecodeError, ValueError) as e:
        raise CompilationError(f"invalid JSON from LLM: {e}") from e
    return _validate_compiled(obj)


# --------------------------------------------------------------------------- #
# Cache + in-flight dedup
# --------------------------------------------------------------------------- #
_CACHE: dict[str, dict] = {}
_INFLIGHT: dict[str, asyncio.Future] = {}


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def clear_cache() -> None:
    _CACHE.clear()


def preload_cache(text: str, compiled: dict) -> None:
    """Seed the cache with a known-good AST ({when, then, stop})."""
    _CACHE[_key(text)] = _validate_compiled(compiled)


async def _compile_uncached(text: str) -> dict:
    """Race hedged LLM requests until one returns a valid AST or the budget runs out."""
    models = _model_sequence()  # raises CompilationError when no LLM is configured
    loop = asyncio.get_running_loop()
    deadline = loop.time() + TOTAL_BUDGET
    pending: dict[asyncio.Future, tuple[int, str]] = {}
    skip: set[str] = set()  # models rate-limited (429) during this rule
    started = 0
    rotation = 0
    failures = 0
    last_err: BaseException | None = None

    def usable() -> list[str]:
        return [m for m in models if m not in _DEAD_MODELS and m not in skip]

    def can_launch_more(now: float) -> bool:
        return started < MAX_ATTEMPTS and deadline - now >= MIN_LAUNCH_WINDOW and bool(usable())

    def launch() -> None:
        nonlocal started, rotation
        while True:
            model = models[rotation % len(models)]
            rotation += 1
            if model not in _DEAD_MODELS and model not in skip:
                break
        pending[asyncio.ensure_future(_llm_compile_once(text, model))] = (started, model)
        started += 1

    try:
        launch()
        hedge_at = loop.time() + HEDGE_AFTER  # earliest time for the next launch
        while True:
            now = loop.time()
            if now >= deadline:
                break
            more = can_launch_more(now)
            if more and len(pending) < MAX_IN_FLIGHT and now >= hedge_at:
                launch()
                hedge_at = now + HEDGE_AFTER
                continue
            if not pending:
                if not more:
                    break
                await asyncio.sleep(min(hedge_at, deadline) - now)  # backoff
                continue
            wake = min(deadline, hedge_at) if more else deadline
            done, _ = await asyncio.wait(
                pending, timeout=max(0.0, wake - now), return_when=asyncio.FIRST_COMPLETED
            )
            for fut in done:
                attempt, model = pending.pop(fut)
                exc = fut.exception()
                if exc is None:
                    if attempt:
                        log.info("rule compiled by attempt %d (%s)", attempt + 1, model)
                    return fut.result()
                last_err = exc
                failures += 1
                code = _status_code(exc)
                if code == 404:
                    _DEAD_MODELS.add(model)
                elif code == 429:
                    skip.add(model)
                log.warning("rule compile attempt %d (%s) failed: %r", attempt + 1, model, exc)
                # A failure frees a slot: refill it soon, backing off as failures pile up.
                backoff = min(BACKOFF_MAX, BACKOFF_STEP * (failures - 1))
                hedge_at = min(hedge_at, loop.time() + backoff)
        if last_err is None:
            last_err = TimeoutError(f"no answer within {TOTAL_BUDGET:.1f}s")
        raise CompilationError(f"failed to compile rule after {started} attempt(s): {last_err!r}")
    finally:
        for fut in pending:
            fut.cancel()


async def compile_rule_text(text: str) -> dict:
    """Returns {when, then, stop} for a rule text, using cache and in-flight dedup."""
    k = _key(text)
    hit = _CACHE.get(k)
    if hit is not None:
        return copy.deepcopy(hit)
    fut = _INFLIGHT.get(k)
    if fut is None:
        fut = asyncio.ensure_future(_compile_uncached(text))
        _INFLIGHT[k] = fut
        try:
            result = await fut
            _CACHE[k] = result
        finally:
            _INFLIGHT.pop(k, None)
    else:
        result = await asyncio.shield(fut)
    return copy.deepcopy(result)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
async def compile_ruleset(ruleset_dict: dict) -> dict:
    if not isinstance(ruleset_dict, dict):
        raise CompilationError("ruleset must be an object")
    rules = ruleset_dict.get("rules") or []
    default = ruleset_dict.get("default") or {"decision": "APPROVE", "reason": "NONE"}

    enabled = [r for r in rules if r.get("enabled", True) is True]
    results = await asyncio.gather(
        *(compile_rule_text(str(r.get("text", ""))) for r in enabled),
        return_exceptions=True,
    )

    failures = [
        f"{r.get('id')}: {res}" for r, res in zip(enabled, results) if isinstance(res, BaseException)
    ]
    if failures:
        raise CompilationError("; ".join(failures))

    compiled_rules = []
    for r, ast in zip(enabled, results):
        compiled_rules.append({
            "id": str(r.get("id")),
            "priority": int(r.get("priority", 0)),
            "enabled": True,
            "when": ast["when"],
            "then": ast["then"],
            "stop": ast["stop"],
        })

    return {
        "version": ruleset_dict.get("version"),
        "default": {"decision": default.get("decision", "APPROVE"), "reason": default.get("reason", "NONE")},
        "rules": compiled_rules,
    }


# --------------------------------------------------------------------------- #
# Warm the cache with the known Night 0 rules (0ms on first night).
# --------------------------------------------------------------------------- #
_ATO02 = {"when": {"all": [
    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
    {"fact": "event.type", "op": "eq", "value": "TRANSFER"},
    {"fact": "counterparty.is_new", "op": "eq", "value": True},
    {"any": [{"fact": "event.amount", "op": "gte", "value": 50000},
             {"fact": "f.out_count_10m", "op": "gte", "value": 1}]},
]}, "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True}, "stop": True}
_ATO03 = {"when": {"all": [
    {"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
]}, "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False}, "stop": False}

preload_cache(
    "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules.",
    _ATO02,
)
preload_cache(
    "Decline it as an account takeover and freeze the account when three things come together: the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. Once that matches, don't check any further rules.",
    _ATO02,
)
preload_cache(
    "If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest.",
    _ATO03,
)

"""
rule_evaluator.py — Deterministic evaluator for compiled Night Watch rule ASTs.

Public API:
    get_referenced_facts(compiled_ruleset) -> set[str]
    get_referenced_facts_ordered(compiled_ruleset) -> list[str]
    evaluate_ruleset(compiled_ruleset, event, computed_facts) -> dict
"""
from __future__ import annotations

import unicodedata
from typing import Any

_MISSING = object()

VALID_DECISIONS = ("APPROVE", "HOLD", "DECLINE")
_DECISION_RANK = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}

BUILTIN_FACTS = frozenset({
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
})

EVENT_FIELDS = frozenset({
    "event.type", "event.amount", "event.account_id", "event.customer.id",
    "event.customer.segment", "event.customer.age_band",
    "event.customer.account_age_days", "event.customer.last_active_days",
    "event.customer.avg_monthly_out", "event.customer.home_geo", "event.geo",
    "event.device_id", "event.rail", "event.memo",
    "event.counterparty.account_id", "event.counterparty.bank",
    "event.counterparty.name", "event.counterparty.first_seen",
    "event.agent_id", "event.card_id", "event.merchant.id",
    "event.merchant.category", "event.merchant.country", "event.entry_mode",
    "event.biller_category", "event.source", "event.source_country",
    "event.success", "event.old_device_id", "event.new_device_id",
    "event.method", "event.beneficiary.account_id", "event.beneficiary.bank",
    "event.beneficiary.name", "event.ref_seq", "event.verdict",
})

FEATURE_FACTS = frozenset({
    "f.agents_90m", "f.bills_20m",
    "f.card_cnt_5m", "f.card_count_10m", "f.card_txn_15m", "f.card_30m",
    "f.card_max_30m", "f.card_max_120m", "f.small_card_10m",
    "f.cashouts_10m", "f.cash_count_60m", "f.cash_max_45m",
    "f.cp_senders_30m", "f.payers_60m", "f.senders_15m", "f.senders_to_cp_60m",
    "f.cust_amt_60m", "f.dev_big_60m", "f.dev_fail_30m", "f.dev_people_60m",
    "f.devices_60m",
    "f.failed_25m", "f.failed_logins_20m", "f.failed_logins_30m",
    "f.failed_logins_45m", "f.failed_logins_60m",
    "f.last_memo", "f.last_out_memo", "f.last_reset_method", "f.new_device",
    "f.mins_since_device_change", "f.mins_since_fail", "f.mins_since_login",
    "f.mins_since_out", "f.mins_since_reset", "f.mins_since_sim_swap",
    "f.out_count_10m", "f.out_count_15m", "f.out_count_20m", "f.out_count_25m",
    "f.out_count_30m", "f.out_cnt_60m",
    "f.out_new_sum_90m", "f.out_sum_30m_inc",
    "f.out_sum_15m", "f.out_sum_30m", "f.out_sum_60m", "f.out_sum_90m",
    "f.tr_max_60m",
})

KNOWN_KEYWORDS = EVENT_FIELDS | BUILTIN_FACTS | FEATURE_FACTS

VALID_OPS = frozenset({
    "eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing",
})


# --------------------------------------------------------------------------- #
# Type helpers
# --------------------------------------------------------------------------- #
def _is_number(x: Any) -> bool:
    """True for int/float but NEVER bool."""
    t = type(x)
    return t is int or t is float


def _type_class(x: Any) -> str | None:
    t = type(x)
    if t is bool:
        return "bool"
    if t is int or t is float:
        return "num"
    if t is str:
        return "str"
    return None


def _strict_eq(a: Any, b: Any) -> bool:
    """Equality requiring identical JSON type class (bool != number)."""
    ca, cb = _type_class(a), _type_class(b)
    if ca is None or cb is None or ca != cb:
        return False
    return a == b


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


# --------------------------------------------------------------------------- #
# Fact resolution
# --------------------------------------------------------------------------- #
def _resolve(keyword: Any, event: dict, computed_facts: dict) -> Any:
    if not isinstance(keyword, str) or keyword not in KNOWN_KEYWORDS:
        return _MISSING
    if keyword.startswith("event."):
        cur: Any = event
        for part in keyword[6:].split("."):
            if not isinstance(cur, dict) or part not in cur:
                return _MISSING
            cur = cur[part]
        return cur
    if computed_facts is None or keyword not in computed_facts:
        return _MISSING
    return computed_facts[keyword]


# --------------------------------------------------------------------------- #
# Leaf + tree evaluation
# --------------------------------------------------------------------------- #
def _eval_leaf(node: dict, event: dict, computed_facts: dict) -> bool:
    op = node.get("op")
    fact = _resolve(node.get("fact"), event, computed_facts)

    if op == "is_missing":
        return fact is _MISSING or fact is None

    if fact is _MISSING or fact is None:
        return False

    value = node.get("value")

    if op == "eq":
        return _strict_eq(fact, value)
    if op == "neq":
        ca, cv = _type_class(fact), _type_class(value)
        if ca is None or cv is None or ca != cv:
            return False
        return fact != value

    if op in ("gt", "gte", "lt", "lte"):
        if not _is_number(fact) or not _is_number(value):
            return False
        if op == "gt":
            return fact > value
        if op == "gte":
            return fact >= value
        if op == "lt":
            return fact < value
        return fact <= value

    if op in ("in", "not_in"):
        if not isinstance(value, list):
            return False
        if _type_class(fact) is None:
            return False
        found = any(_strict_eq(fact, v) for v in value)
        return found if op == "in" else not found

    if op == "contains_any":
        if type(fact) is not str or not isinstance(value, list):
            return False
        hay = _norm(fact)
        for v in value:
            if type(v) is str and _norm(v) in hay:
                return True
        return False

    # Unknown operator
    return False


def evaluate_condition(node: Any, event: dict, computed_facts: dict) -> bool:
    if not isinstance(node, dict):
        return False
    if "all" in node:
        items = node["all"]
        if not isinstance(items, list):
            return False
        return all(evaluate_condition(c, event, computed_facts) for c in items)
    if "any" in node:
        items = node["any"]
        if not isinstance(items, list):
            return False
        return any(evaluate_condition(c, event, computed_facts) for c in items)
    if "not" in node:
        return not evaluate_condition(node["not"], event, computed_facts)
    if "fact" in node:
        return _eval_leaf(node, event, computed_facts)
    return False


# --------------------------------------------------------------------------- #
# Referenced facts
# --------------------------------------------------------------------------- #
def _collect(node: Any, out: list[str], seen: set[str]) -> None:
    if not isinstance(node, dict):
        return
    for key in ("all", "any"):
        if key in node and isinstance(node[key], list):
            for c in node[key]:
                _collect(c, out, seen)
            return
    if "not" in node:
        _collect(node["not"], out, seen)
        return
    kw = node.get("fact")
    if isinstance(kw, str) and not kw.startswith("event.") and kw not in seen:
        seen.add(kw)
        out.append(kw)


def _sorted_enabled(compiled_ruleset: dict) -> list[dict]:
    rules = [r for r in (compiled_ruleset or {}).get("rules", []) if r.get("enabled", True)]
    return sorted(rules, key=lambda r: (int(r.get("priority", 0)), str(r.get("id", ""))))


def get_referenced_facts_ordered(compiled_ruleset: dict) -> list[str]:
    """Non-event facts referenced by enabled rules, in (priority,id) then AST order."""
    out: list[str] = []
    seen: set[str] = set()
    for rule in _sorted_enabled(compiled_ruleset):
        _collect(rule.get("when"), out, seen)
    return out


def get_referenced_facts(compiled_ruleset: dict) -> set[str]:
    """All built-in / f.* keywords referenced by ENABLED rules (excludes event.*)."""
    return set(get_referenced_facts_ordered(compiled_ruleset))


# --------------------------------------------------------------------------- #
# Ruleset evaluation
# --------------------------------------------------------------------------- #
def evaluate_ruleset(compiled_ruleset: dict, event: dict, computed_facts: dict) -> dict:
    default = (compiled_ruleset or {}).get("default") or {"decision": "APPROVE", "reason": "NONE"}
    event = event or {}
    computed_facts = computed_facts or {}

    matched_rules: list[str] = []
    matched_thens: list[dict] = []

    for rule in _sorted_enabled(compiled_ruleset):
        if evaluate_condition(rule.get("when"), event, computed_facts):
            then = rule.get("then") or {}
            matched_rules.append(rule.get("id"))
            matched_thens.append(then)
            if rule.get("stop", False) is True:
                break

    if not matched_rules:
        return {
            "decision": default.get("decision", "APPROVE"),
            "reason_codes": [default.get("reason", "NONE")],
            "matched_rules": [],
            "freeze": False,
        }

    decision = "APPROVE"
    for then in matched_thens:
        d = then.get("decision", "APPROVE")
        if d not in _DECISION_RANK:
            d = "APPROVE"
        if _DECISION_RANK[d] > _DECISION_RANK[decision]:
            decision = d

    reason_codes: list[str] = []
    for then in matched_thens:
        d = then.get("decision", "APPROVE")
        if d not in _DECISION_RANK:
            d = "APPROVE"
        if d != decision:
            continue  # only reasons from rules whose decision won
        r = then.get("reason", "NONE")
        if r not in reason_codes:
            reason_codes.append(r)
    if len(reason_codes) > 1 and "NONE" in reason_codes:
        reason_codes = [r for r in reason_codes if r != "NONE"]

    freeze = decision == "DECLINE" and any(
        then.get("decision") == "DECLINE" and then.get("freeze") is True for then in matched_thens
    )

    return {
        "decision": decision,
        "reason_codes": reason_codes,
        "matched_rules": matched_rules,
        "freeze": freeze,
    }

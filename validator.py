"""Strict request validation for POST /decide.

Every check here is pure: it never mutates state. A non-None return value is the
exact error code to send back with HTTP 400.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Callable, Optional

# ----------------------------------------------------------------------------
# Error codes
# ----------------------------------------------------------------------------
MALFORMED_JSON = "MALFORMED_JSON"
MISSING_FIELD = "MISSING_FIELD"
INVALID_FIELD = "INVALID_FIELD"
UNKNOWN_TYPE = "UNKNOWN_TYPE"
UNKNOWN_SESSION = "UNKNOWN_SESSION"
UNKNOWN_ACCOUNT = "UNKNOWN_ACCOUNT"

# ----------------------------------------------------------------------------
# Enums
# ----------------------------------------------------------------------------
EVENT_TYPES = frozenset({
    "SESSION_START", "SESSION_END", "RULES_UPDATE", "LOGIN", "DEVICE_CHANGE",
    "SIM_SWAP", "PASSWORD_RESET", "BENEFICIARY_ADD", "TRANSFER", "MFS_CASHOUT",
    "CARD_TXN", "BILL_PAY", "SALARY_CREDIT", "REMITTANCE_IN", "ANALYST_VERDICT",
})
MONEY_EVENTS = frozenset({
    "TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY", "SALARY_CREDIT", "REMITTANCE_IN",
})
RAILS = frozenset({"NPSB", "BEFTN", "RTGS", "INTERNAL"})
ENTRY_MODES = frozenset({"ONLINE", "POS"})
VERDICTS = frozenset({"FRAUD", "LEGIT"})
SEGMENTS = frozenset({"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"})
AGE_BANDS = frozenset({"18-25", "26-35", "36-45", "46-59", "60+"})
RULE_DECISIONS = frozenset({"APPROVE", "HOLD", "DECLINE"})

# Field kinds used in the per-type schema.
STR = "str"
POS_INT = "pos_int"
NONNEG_INT = "nonneg_int"
BOOL = "bool"
CUSTOMER = "customer"
COUNTERPARTY = "counterparty"
MERCHANT = "merchant"
BENEFICIARY = "beneficiary"
CONFIG = "config"
RULESET = "ruleset"

FieldSpec = tuple[str, str, Optional[frozenset[str]]]

# Required fields besides the envelope (Problem Statement 7.3). memo is handled separately.
TYPE_FIELDS: dict[str, list[FieldSpec]] = {
    "SESSION_START": [("config", CONFIG, None)],
    "SESSION_END": [],
    "RULES_UPDATE": [("rules", RULESET, None)],
    "ANALYST_VERDICT": [("ref_seq", POS_INT, None), ("verdict", STR, VERDICTS)],
    "BENEFICIARY_ADD": [("customer", CUSTOMER, None), ("beneficiary", BENEFICIARY, None)],
    "BILL_PAY": [
        ("customer", CUSTOMER, None), ("account_id", STR, None),
        ("amount", POS_INT, None), ("biller_category", STR, None),
    ],
    "CARD_TXN": [
        ("customer", CUSTOMER, None), ("account_id", STR, None), ("amount", POS_INT, None),
        ("card_id", STR, None), ("merchant", MERCHANT, None), ("entry_mode", STR, ENTRY_MODES),
    ],
    "DEVICE_CHANGE": [
        ("customer", CUSTOMER, None), ("old_device_id", STR, None), ("new_device_id", STR, None),
    ],
    "LOGIN": [
        ("customer", CUSTOMER, None), ("device_id", STR, None),
        ("geo", STR, None), ("success", BOOL, None),
    ],
    "MFS_CASHOUT": [
        ("customer", CUSTOMER, None), ("account_id", STR, None), ("amount", POS_INT, None),
        ("agent_id", STR, None), ("geo", STR, None),
    ],
    "PASSWORD_RESET": [
        ("customer", CUSTOMER, None), ("device_id", STR, None), ("method", STR, None),
    ],
    "REMITTANCE_IN": [
        ("customer", CUSTOMER, None), ("account_id", STR, None),
        ("amount", POS_INT, None), ("source_country", STR, None),
    ],
    "SALARY_CREDIT": [
        ("customer", CUSTOMER, None), ("account_id", STR, None),
        ("amount", POS_INT, None), ("source", STR, None),
    ],
    "SIM_SWAP": [("customer", CUSTOMER, None)],
    "TRANSFER": [
        ("customer", CUSTOMER, None), ("account_id", STR, None), ("amount", POS_INT, None),
        ("rail", STR, RAILS), ("device_id", STR, None), ("geo", STR, None),
        ("counterparty", COUNTERPARTY, None),
    ],
}
TYPES_WITH_MEMO = frozenset({"TRANSFER", "MFS_CASHOUT"})

CUSTOMER_FIELDS: list[FieldSpec] = [
    ("id", STR, None),
    ("segment", STR, SEGMENTS),
    ("age_band", STR, AGE_BANDS),
    ("account_age_days", NONNEG_INT, None),
    ("last_active_days", NONNEG_INT, None),
    ("avg_monthly_out", NONNEG_INT, None),
    ("home_geo", STR, None),
]
MERCHANT_FIELDS: list[FieldSpec] = [("id", STR, None), ("category", STR, None), ("country", STR, None)]
BENEFICIARY_FIELDS: list[FieldSpec] = [("account_id", STR, None), ("bank", STR, None), ("name", STR, None)]
COUNTERPARTY_FIELDS: list[FieldSpec] = [("account_id", STR, None), ("bank", STR, None), ("name", STR, None)]

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ValidationFailure(Exception):
    """Raised internally to short-circuit validation with an error code."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


# ----------------------------------------------------------------------------
# Primitive checks
# ----------------------------------------------------------------------------
def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_timestamp(value: Any) -> Optional[datetime]:
    """Return the datetime for a YYYY-MM-DDTHH:MM:SS+06:00 string, else None."""
    if not isinstance(value, str) or not _TS_RE.match(value):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def is_date(value: Any) -> bool:
    if not isinstance(value, str) or not _DATE_RE.match(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _require(obj: dict[str, Any], key: str) -> Any:
    value = obj.get(key)
    if value is None:
        raise ValidationFailure(MISSING_FIELD)
    return value


def _check_kind(value: Any, kind: str, allowed: Optional[frozenset[str]]) -> None:
    if kind == STR:
        if not isinstance(value, str):
            raise ValidationFailure(INVALID_FIELD)
        if allowed is not None and value not in allowed:
            raise ValidationFailure(INVALID_FIELD)
    elif kind == POS_INT:
        if not is_int(value) or value <= 0:
            raise ValidationFailure(INVALID_FIELD)
    elif kind == NONNEG_INT:
        if not is_int(value) or value < 0:
            raise ValidationFailure(INVALID_FIELD)
    elif kind == BOOL:
        if not isinstance(value, bool):
            raise ValidationFailure(INVALID_FIELD)
    elif kind == CUSTOMER:
        _check_block(value, CUSTOMER_FIELDS)
    elif kind == MERCHANT:
        _check_block(value, MERCHANT_FIELDS)
    elif kind == BENEFICIARY:
        _check_block(value, BENEFICIARY_FIELDS)
    elif kind == COUNTERPARTY:
        _check_counterparty(value)
    elif kind == CONFIG:
        _check_config(value)
    elif kind == RULESET:
        _check_ruleset(value)
    else:  # pragma: no cover - schema programming error
        raise ValueError(f"unknown field kind {kind!r}")


def _check_fields(obj: dict[str, Any], specs: list[FieldSpec]) -> None:
    # Presence first across all fields, so an absent field is reported as
    # MISSING_FIELD even when it is listed after a field we could type-check.
    for key, _, _ in specs:
        _require(obj, key)
    for key, kind, allowed in specs:
        _check_kind(obj[key], kind, allowed)


def _check_block(value: Any, specs: list[FieldSpec]) -> None:
    if not isinstance(value, dict):
        raise ValidationFailure(INVALID_FIELD)
    _check_fields(value, specs)


def _check_counterparty(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationFailure(INVALID_FIELD)
    for key, _, _ in COUNTERPARTY_FIELDS:
        _require(value, key)
    # The first_seen key is required; its value may be null.
    if "first_seen" not in value:
        raise ValidationFailure(MISSING_FIELD)
    for key, kind, allowed in COUNTERPARTY_FIELDS:
        _check_kind(value[key], kind, allowed)
    first_seen = value["first_seen"]
    if first_seen is not None and not is_date(first_seen):
        raise ValidationFailure(INVALID_FIELD)


def _check_ruleset(value: Any) -> None:
    """Structural JSON checks only. The English texts are the compiler's job (422)."""
    if not isinstance(value, dict):
        raise ValidationFailure(INVALID_FIELD)
    version = _require(value, "version")
    default = _require(value, "default")
    rules = _require(value, "rules")
    if not isinstance(version, (str, int)) or isinstance(version, bool):
        raise ValidationFailure(INVALID_FIELD)
    if not isinstance(default, dict):
        raise ValidationFailure(INVALID_FIELD)
    decision = _require(default, "decision")
    reason = _require(default, "reason")
    if not isinstance(decision, str) or decision not in RULE_DECISIONS:
        raise ValidationFailure(INVALID_FIELD)
    if not isinstance(reason, str):
        raise ValidationFailure(INVALID_FIELD)
    if not isinstance(rules, list):
        raise ValidationFailure(INVALID_FIELD)
    for rule in rules:
        if not isinstance(rule, dict):
            raise ValidationFailure(INVALID_FIELD)
        rule_id = _require(rule, "id")
        priority = _require(rule, "priority")
        enabled = _require(rule, "enabled")
        text = _require(rule, "text")
        if not isinstance(rule_id, str):
            raise ValidationFailure(INVALID_FIELD)
        if not is_int(priority):
            raise ValidationFailure(INVALID_FIELD)
        if not isinstance(enabled, bool):
            raise ValidationFailure(INVALID_FIELD)
        if not isinstance(text, str):
            raise ValidationFailure(INVALID_FIELD)


def _check_config(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationFailure(INVALID_FIELD)
    for key in ("night_start", "night_end", "hold_capacity_per_hour",
                "gap_timeout_ms", "accounts", "rules"):
        _require(value, key)
    if parse_timestamp(value["night_start"]) is None:
        raise ValidationFailure(INVALID_FIELD)
    if parse_timestamp(value["night_end"]) is None:
        raise ValidationFailure(INVALID_FIELD)
    if not is_int(value["hold_capacity_per_hour"]) or value["hold_capacity_per_hour"] < 0:
        raise ValidationFailure(INVALID_FIELD)
    if not is_int(value["gap_timeout_ms"]) or value["gap_timeout_ms"] <= 0:
        raise ValidationFailure(INVALID_FIELD)
    accounts = value["accounts"]
    if not isinstance(accounts, list):
        raise ValidationFailure(INVALID_FIELD)
    for account in accounts:
        if not isinstance(account, dict):
            raise ValidationFailure(INVALID_FIELD)
        _check_fields(account, [
            ("account_id", STR, None),
            ("customer_id", STR, None),
            ("balance", NONNEG_INT, None),
        ])
    _check_ruleset(value["rules"])


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------
SessionAccounts = Callable[[str], Optional[frozenset[str]]]
"""Looks up a session: returns its set of config account ids, or None if unknown."""


def validate_event(payload: dict[str, Any], session_accounts: SessionAccounts) -> Optional[str]:
    """Validate one decoded event.

    Returns None when the event is valid, otherwise the HTTP 400 error code.
    ``session_accounts(session_id)`` must return the account ids of a session that
    has had its SESSION_START, or None if there is no such session.
    """
    try:
        _validate(payload, session_accounts)
    except ValidationFailure as failure:
        return failure.code
    return None


def _validate(payload: Any, session_accounts: SessionAccounts) -> None:
    if not isinstance(payload, dict):
        raise ValidationFailure(MALFORMED_JSON)

    # --- Envelope: presence ------------------------------------------------
    for key in ("session_id", "seq", "type", "ts", "received_at"):
        _require(payload, key)

    # --- Envelope: types ---------------------------------------------------
    event_type = payload["type"]
    if not isinstance(event_type, str):
        raise ValidationFailure(INVALID_FIELD)
    if event_type not in EVENT_TYPES:
        raise ValidationFailure(UNKNOWN_TYPE)
    if not isinstance(payload["session_id"], str):
        raise ValidationFailure(INVALID_FIELD)
    seq = payload["seq"]
    if not is_int(seq) or seq < 1:
        raise ValidationFailure(INVALID_FIELD)
    ts = parse_timestamp(payload["ts"])
    received_at = parse_timestamp(payload["received_at"])
    if ts is None or received_at is None:
        raise ValidationFailure(INVALID_FIELD)
    if received_at < ts:
        # "received_at is never earlier than ts": anything else is impossible.
        raise ValidationFailure(INVALID_FIELD)

    # --- Type-specific fields ---------------------------------------------
    specs = TYPE_FIELDS[event_type]
    for key, _, _ in specs:
        _require(payload, key)
    for key, kind, allowed in specs:
        _check_kind(payload[key], kind, allowed)
    if event_type in TYPES_WITH_MEMO:
        memo = payload.get("memo")
        if memo is not None and not isinstance(memo, str):
            raise ValidationFailure(INVALID_FIELD)

    # --- Session ------------------------------------------------------------
    if event_type == "SESSION_START":
        return
    accounts = session_accounts(payload["session_id"])
    if accounts is None:
        raise ValidationFailure(UNKNOWN_SESSION)

    # --- Accounts -----------------------------------------------------------
    if event_type in MONEY_EVENTS:
        if payload["account_id"] not in accounts:
            raise ValidationFailure(UNKNOWN_ACCOUNT)
        if event_type == "TRANSFER" and payload["rail"] == "INTERNAL":
            if payload["counterparty"]["account_id"] not in accounts:
                raise ValidationFailure(UNKNOWN_ACCOUNT)

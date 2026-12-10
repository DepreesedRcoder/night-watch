"""Deterministic built-in fact and feature computation for Night Watch."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from typing import Any, Callable, Iterable, Optional

DHAKA_TZ = timezone(timedelta(hours=6))

MONEY_OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})
MONEY_IN_TYPES = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})
MONEY_TYPES = MONEY_OUT_TYPES | MONEY_IN_TYPES
GEO_MONEY_OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT"})


@lru_cache(maxsize=8192)
def parse_ts_dt(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp string and normalize to Dhaka time (UTC+06:00)."""
    return datetime.fromisoformat(ts).astimezone(DHAKA_TZ)


@lru_cache(maxsize=8192)
def parse_ts_sec(ts: str) -> int:
    """Parse an ISO-8601 timestamp string into exact integer epoch seconds."""
    return int(parse_ts_dt(ts).timestamp())


def _is_int(value: Any) -> bool:
    """True strictly for int (never bool)."""
    return type(value) is int


def _is_num(value: Any) -> bool:
    """True strictly for int or float (never bool)."""
    t = type(value)
    return t is int or t is float


def _type_key(value: Any) -> tuple[str, Any]:
    """Tag a JSON scalar with its type class so values of different types differ."""
    t = type(value)
    if t is bool:
        return ("bool", value)
    if t is int or t is float:
        return ("num", value)
    if t is str:
        return ("str", value)
    return (t.__name__, value)


def _extract_path(event: dict[str, Any], path: str) -> Any:
    """Extract a dotted field path from an event dict, returning None if absent or null."""
    if "." not in path:
        return event.get(path)
    cur: Any = event
    for part in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
        if cur is None:
            return None
    return cur


EventFilter = Callable[[dict[str, Any]], bool]


def _filter_amount_lte_100(ev: dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return _is_num(amt) and amt <= 100


def _filter_amount_gte_10000(ev: dict[str, Any]) -> bool:
    amt = ev.get("amount")
    return _is_num(amt) and amt >= 10000


def _filter_login_fail(ev: dict[str, Any]) -> bool:
    return ev.get("success") is False


def _filter_login_ok(ev: dict[str, Any]) -> bool:
    return ev.get("success") is True


def _filter_cp_first_seen_null(ev: dict[str, Any]) -> bool:
    cp = ev.get("counterparty")
    return isinstance(cp, dict) and cp.get("first_seen") is None


@dataclass(frozen=True)
class FeatureSpec:
    kind: str  # "count" | "sum" | "max" | "distinct" | "latest" | "mins_since"
    types: frozenset[str]
    key: str
    window_min: Optional[int] = None
    include_current: bool = False
    field: Optional[str] = None
    pred: Optional[EventFilter] = None
    default: Any = None


_FEATURE_SPECS: dict[str, FeatureSpec] = {
    "f.agents_90m": FeatureSpec(
        kind="distinct",
        types=frozenset({"MFS_CASHOUT"}),
        key="account_id",
        window_min=90,
        include_current=True,
        field="agent_id",
        default=0,
    ),
    "f.bills_20m": FeatureSpec(
        kind="count",
        types=frozenset({"BILL_PAY"}),
        key="account_id",
        window_min=20,
        default=0,
    ),
    "f.card_cnt_5m": FeatureSpec(
        kind="count",
        types=frozenset({"CARD_TXN"}),
        key="card_id",
        window_min=5,
        default=0,
    ),
    "f.card_count_10m": FeatureSpec(
        kind="count",
        types=frozenset({"CARD_TXN"}),
        key="card_id",
        window_min=10,
        default=0,
    ),
    "f.card_txn_15m": FeatureSpec(
        kind="count",
        types=frozenset({"CARD_TXN"}),
        key="card_id",
        window_min=15,
        default=0,
    ),
    "f.card_30m": FeatureSpec(
        kind="count",
        types=frozenset({"CARD_TXN"}),
        key="card_id",
        window_min=30,
        default=0,
    ),
    "f.card_max_30m": FeatureSpec(
        kind="max",
        types=frozenset({"CARD_TXN"}),
        key="card_id",
        window_min=30,
        field="amount",
        default=None,
    ),
    "f.card_max_120m": FeatureSpec(
        kind="max",
        types=frozenset({"CARD_TXN"}),
        key="card_id",
        window_min=120,
        include_current=True,
        field="amount",
        default=None,
    ),
    "f.small_card_10m": FeatureSpec(
        kind="count",
        types=frozenset({"CARD_TXN"}),
        key="card_id",
        window_min=10,
        pred=_filter_amount_lte_100,
        default=0,
    ),
    "f.cashouts_10m": FeatureSpec(
        kind="count",
        types=frozenset({"MFS_CASHOUT"}),
        key="account_id",
        window_min=10,
        default=0,
    ),
    "f.cash_count_60m": FeatureSpec(
        kind="count",
        types=frozenset({"MFS_CASHOUT"}),
        key="customer.id",
        window_min=60,
        default=0,
    ),
    "f.cash_max_45m": FeatureSpec(
        kind="max",
        types=frozenset({"MFS_CASHOUT"}),
        key="account_id",
        window_min=45,
        field="amount",
        default=None,
    ),
    "f.cp_senders_30m": FeatureSpec(
        kind="distinct",
        types=frozenset({"TRANSFER"}),
        key="counterparty.account_id",
        window_min=30,
        include_current=True,
        field="account_id",
        default=0,
    ),
    "f.payers_60m": FeatureSpec(
        kind="distinct",
        types=frozenset({"TRANSFER"}),
        key="counterparty.account_id",
        window_min=60,
        field="account_id",
        default=0,
    ),
    "f.senders_15m": FeatureSpec(
        kind="distinct",
        types=frozenset({"TRANSFER"}),
        key="counterparty.account_id",
        window_min=15,
        include_current=True,
        field="account_id",
        default=0,
    ),
    "f.senders_to_cp_60m": FeatureSpec(
        kind="distinct",
        types=frozenset({"TRANSFER"}),
        key="counterparty.account_id",
        window_min=60,
        include_current=True,
        field="account_id",
        default=0,
    ),
    "f.cust_amt_60m": FeatureSpec(
        kind="sum",
        types=frozenset({"TRANSFER", "LOGIN"}),
        key="customer.id",
        window_min=60,
        field="amount",
        default=0,
    ),
    "f.dev_big_60m": FeatureSpec(
        kind="count",
        types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
        key="device_id",
        window_min=60,
        pred=_filter_amount_gte_10000,
        default=0,
    ),
    "f.dev_fail_30m": FeatureSpec(
        kind="count",
        types=frozenset({"LOGIN"}),
        key="device_id",
        window_min=30,
        pred=_filter_login_fail,
        default=0,
    ),
    "f.dev_people_60m": FeatureSpec(
        kind="distinct",
        types=frozenset({"LOGIN", "TRANSFER"}),
        key="device_id",
        window_min=60,
        field="customer.id",
        default=0,
    ),
    "f.devices_60m": FeatureSpec(
        kind="distinct",
        types=frozenset({"LOGIN"}),
        key="customer.id",
        window_min=60,
        field="device_id",
        default=0,
    ),
    "f.failed_25m": FeatureSpec(
        kind="count",
        types=frozenset({"LOGIN"}),
        key="customer.id",
        window_min=25,
        pred=_filter_login_fail,
        default=0,
    ),
    "f.failed_logins_20m": FeatureSpec(
        kind="count",
        types=frozenset({"LOGIN"}),
        key="customer.id",
        window_min=20,
        pred=_filter_login_fail,
        default=0,
    ),
    "f.failed_logins_30m": FeatureSpec(
        kind="count",
        types=frozenset({"LOGIN"}),
        key="customer.id",
        window_min=30,
        pred=_filter_login_fail,
        default=0,
    ),
    "f.failed_logins_45m": FeatureSpec(
        kind="count",
        types=frozenset({"LOGIN"}),
        key="customer.id",
        window_min=45,
        pred=_filter_login_fail,
        default=0,
    ),
    "f.failed_logins_60m": FeatureSpec(
        kind="count",
        types=frozenset({"LOGIN"}),
        key="customer.id",
        window_min=60,
        pred=_filter_login_fail,
        default=0,
    ),
    "f.last_memo": FeatureSpec(
        kind="latest",
        types=frozenset({"TRANSFER"}),
        key="account_id",
        field="memo",
        default=None,
    ),
    "f.last_out_memo": FeatureSpec(
        kind="latest",
        types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
        key="account_id",
        field="memo",
        default=None,
    ),
    "f.last_reset_method": FeatureSpec(
        kind="latest",
        types=frozenset({"PASSWORD_RESET"}),
        key="customer.id",
        field="method",
        default=None,
    ),
    "f.new_device": FeatureSpec(
        kind="latest",
        types=frozenset({"DEVICE_CHANGE"}),
        key="customer.id",
        field="new_device_id",
        default=None,
    ),
    "f.mins_since_device_change": FeatureSpec(
        kind="mins_since",
        types=frozenset({"DEVICE_CHANGE"}),
        key="customer.id",
        default=None,
    ),
    "f.mins_since_fail": FeatureSpec(
        kind="mins_since",
        types=frozenset({"LOGIN"}),
        key="customer.id",
        pred=_filter_login_fail,
        default=None,
    ),
    "f.mins_since_login": FeatureSpec(
        kind="mins_since",
        types=frozenset({"LOGIN"}),
        key="customer.id",
        pred=_filter_login_ok,
        default=None,
    ),
    "f.mins_since_out": FeatureSpec(
        kind="mins_since",
        types=MONEY_OUT_TYPES,
        key="account_id",
        default=None,
    ),
    "f.mins_since_reset": FeatureSpec(
        kind="mins_since",
        types=frozenset({"PASSWORD_RESET"}),
        key="customer.id",
        default=None,
    ),
    "f.mins_since_sim_swap": FeatureSpec(
        kind="mins_since",
        types=frozenset({"SIM_SWAP"}),
        key="customer.id",
        default=None,
    ),
    "f.out_count_10m": FeatureSpec(
        kind="count",
        types=MONEY_OUT_TYPES,
        key="account_id",
        window_min=10,
        default=0,
    ),
    "f.out_count_15m": FeatureSpec(
        kind="count",
        types=MONEY_OUT_TYPES,
        key="account_id",
        window_min=15,
        default=0,
    ),
    "f.out_count_20m": FeatureSpec(
        kind="count",
        types=MONEY_OUT_TYPES,
        key="account_id",
        window_min=20,
        default=0,
    ),
    "f.out_count_25m": FeatureSpec(
        kind="count",
        types=MONEY_OUT_TYPES,
        key="account_id",
        window_min=25,
        default=0,
    ),
    "f.out_count_30m": FeatureSpec(
        kind="count",
        types=MONEY_OUT_TYPES,
        key="account_id",
        window_min=30,
        default=0,
    ),
    "f.out_cnt_60m": FeatureSpec(
        kind="count",
        types=MONEY_OUT_TYPES,
        key="account_id",
        window_min=60,
        default=0,
    ),
    "f.out_new_sum_90m": FeatureSpec(
        kind="sum",
        types=frozenset({"TRANSFER"}),
        key="account_id",
        window_min=90,
        field="amount",
        pred=_filter_cp_first_seen_null,
        default=0,
    ),
    "f.out_sum_30m_inc": FeatureSpec(
        kind="sum",
        types=MONEY_OUT_TYPES,
        key="account_id",
        window_min=30,
        include_current=True,
        field="amount",
        default=0,
    ),
    "f.out_sum_15m": FeatureSpec(
        kind="sum",
        types=MONEY_OUT_TYPES,
        key="account_id",
        window_min=15,
        field="amount",
        default=0,
    ),
    "f.out_sum_30m": FeatureSpec(
        kind="sum",
        types=MONEY_OUT_TYPES,
        key="account_id",
        window_min=30,
        field="amount",
        default=0,
    ),
    "f.out_sum_60m": FeatureSpec(
        kind="sum",
        types=MONEY_OUT_TYPES,
        key="account_id",
        window_min=60,
        field="amount",
        default=0,
    ),
    "f.out_sum_90m": FeatureSpec(
        kind="sum",
        types=MONEY_OUT_TYPES,
        key="account_id",
        window_min=90,
        field="amount",
        default=0,
    ),
    "f.tr_max_60m": FeatureSpec(
        kind="max",
        types=frozenset({"TRANSFER"}),
        key="account_id",
        window_min=60,
        field="amount",
        default=None,
    ),
}


def _is_confirmed_fraud_payee(
    cp_id: Any,
    history: list[dict[str, Any]],
    ledger_state: dict[str, Any],
) -> bool:
    if cp_id is None:
        return False
    if "confirmed_fraud_payees" in ledger_state:
        return cp_id in ledger_state["confirmed_fraud_payees"]
    # Fallback when called standalone without ledger_state tracking confirmed_fraud_payees.
    events_by_seq = {ev.get("seq"): ev for ev in history if ev.get("seq") is not None}
    for ev in history:
        if ev.get("type") == "ANALYST_VERDICT" and ev.get("verdict") == "FRAUD":
            ref = events_by_seq.get(ev.get("ref_seq"))
            if ref and ref.get("type") == "TRANSFER":
                ref_cp = ref.get("counterparty")
                if isinstance(ref_cp, dict) and ref_cp.get("account_id") == cp_id:
                    return True
    return False


def _compute_builtin(
    name: str,
    event: dict[str, Any],
    history: list[dict[str, Any]],
    ledger_state: dict[str, Any],
    event_dt: datetime,
    event_sec: int,
) -> Any:
    ev_type = event.get("type")

    if name == "account.balance":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        acc_id = event.get("account_id")
        return (ledger_state.get("balances") or {}).get(acc_id)

    if name == "txn.hour":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        return event_dt.hour

    if name == "txn.geo_is_home":
        if ev_type not in GEO_MONEY_OUT_TYPES:
            return None
        geo = event.get("geo")
        cust = event.get("customer")
        home_geo = cust.get("home_geo") if isinstance(cust, dict) else None
        if not isinstance(geo, str) or not isinstance(home_geo, str):
            return None
        return geo == home_geo

    if name == "txn.amount_pct_of_monthly_avg":
        if ev_type not in MONEY_OUT_TYPES:
            return None
        amount = event.get("amount")
        cust = event.get("customer")
        avg_out = cust.get("avg_monthly_out") if isinstance(cust, dict) else None
        if not _is_int(amount) or not _is_int(avg_out):
            return None
        return (amount * 100) // max(1, avg_out)

    if name == "counterparty.is_new":
        if ev_type != "TRANSFER":
            return None
        cp = event.get("counterparty")
        if not isinstance(cp, dict):
            return None
        return cp.get("first_seen") is None

    if name == "counterparty.first_seen_days":
        if ev_type != "TRANSFER":
            return None
        cp = event.get("counterparty")
        if not isinstance(cp, dict):
            return None
        first_seen = cp.get("first_seen")
        if not isinstance(first_seen, str):
            return None
        return (event_dt.date() - date.fromisoformat(first_seen)).days

    if name == "counterparty.confirmed_fraud":
        if ev_type != "TRANSFER":
            return None
        cp = event.get("counterparty")
        if not isinstance(cp, dict):
            return None
        return _is_confirmed_fraud_payee(cp.get("account_id"), history, ledger_state)

    if name == "counterparty.mins_since_beneficiary_add":
        if ev_type != "TRANSFER":
            return None
        cust_id = _extract_path(event, "customer.id")
        cp_id = _extract_path(event, "counterparty.account_id")
        if cust_id is None or cp_id is None:
            return None
        cust_tk = _type_key(cust_id)
        cp_tk = _type_key(cp_id)
        for past in reversed(history):
            if past.get("type") != "BENEFICIARY_ADD":
                continue
            p_cust = _extract_path(past, "customer.id")
            p_ben = _extract_path(past, "beneficiary.account_id")
            if p_cust is None or p_ben is None:
                continue
            if _type_key(p_cust) == cust_tk and _type_key(p_ben) == cp_tk:
                past_sec = parse_ts_sec(past["ts"])
                return (event_sec - past_sec) // 60
        return None

    return None


def _compute_feature(
    spec: FeatureSpec,
    event: dict[str, Any],
    history: list[dict[str, Any]],
    event_sec: int,
) -> Any:
    cur_key = _extract_path(event, spec.key)
    if cur_key is None:
        return None
    cur_tk = _type_key(cur_key)

    if spec.kind == "latest":
        assert spec.field is not None
        for past in reversed(history):
            if past.get("type") not in spec.types:
                continue
            p_key = _extract_path(past, spec.key)
            if p_key is None or _type_key(p_key) != cur_tk:
                continue
            if spec.pred is not None and not spec.pred(past):
                continue
            # Latest earlier qualifying event decides; do not fall back if field is missing/null.
            return _extract_path(past, spec.field)
        return None

    if spec.kind == "mins_since":
        for past in reversed(history):
            if past.get("type") not in spec.types:
                continue
            p_key = _extract_path(past, spec.key)
            if p_key is None or _type_key(p_key) != cur_tk:
                continue
            if spec.pred is not None and not spec.pred(past):
                continue
            past_sec = parse_ts_sec(past["ts"])
            return (event_sec - past_sec) // 60
        return None

    assert spec.window_min is not None
    lo_sec = event_sec - spec.window_min * 60
    hi_sec = event_sec

    pool: Iterable[dict[str, Any]]
    if spec.include_current:
        pool = (*history, event)
    else:
        pool = history

    count = 0
    total = 0
    max_val: Any = None
    seen: set[tuple[str, Any]] = set()

    for ev in pool:
        if ev.get("type") not in spec.types:
            continue
        ev_key = _extract_path(ev, spec.key)
        if ev_key is None or _type_key(ev_key) != cur_tk:
            continue
        ev_sec = parse_ts_sec(ev["ts"])
        if ev_sec < lo_sec or ev_sec > hi_sec:
            continue
        if spec.pred is not None and not spec.pred(ev):
            continue

        if spec.kind == "count":
            count += 1
        elif spec.kind == "sum":
            assert spec.field is not None
            val = _extract_path(ev, spec.field)
            if _is_num(val):
                total += val
        elif spec.kind == "max":
            assert spec.field is not None
            val = _extract_path(ev, spec.field)
            if _is_num(val) and (max_val is None or val > max_val):
                max_val = val
        elif spec.kind == "distinct":
            assert spec.field is not None
            val = _extract_path(ev, spec.field)
            if val is not None:
                seen.add(_type_key(val))

    if spec.kind == "count":
        return count
    if spec.kind == "sum":
        return total
    if spec.kind == "max":
        return max_val
    if spec.kind == "distinct":
        return len(seen)
    return spec.default


def compute_facts(
    event: dict[str, Any],
    history: list[dict[str, Any]],
    ledger_state: dict[str, Any],
    needed_facts: Iterable[str],
) -> dict[str, Any]:
    """Compute only the requested built-in facts and f.* features for one event."""
    if not needed_facts:
        return {}

    event_dt = parse_ts_dt(event["ts"])
    event_sec = int(event_dt.timestamp())
    result: dict[str, Any] = {}

    for key in needed_facts:
        if key.startswith("event."):
            continue
        spec = _FEATURE_SPECS.get(key)
        if spec is not None:
            result[key] = _compute_feature(spec, event, history, event_sec)
        elif "." in key and not key.startswith("unknown."):
            result[key] = _compute_builtin(key, event, history, ledger_state, event_dt, event_sec)
        else:
            result[key] = None

    return result

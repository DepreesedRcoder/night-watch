"""Bank ledger and 7-step decision pipeline for Night Watch."""
from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Any

from features import (
    MONEY_IN_TYPES,
    MONEY_TYPES,
    compute_facts,
    parse_ts_dt,
)
import rule_evaluator
from rule_evaluator import evaluate_ruleset


def _get_needed_facts(compiled_ruleset: dict[str, Any]) -> Any:
    ordered_fn = getattr(rule_evaluator, "get_referenced_facts_ordered", None)
    if callable(ordered_fn):
        return ordered_fn(compiled_ruleset)
    return rule_evaluator.get_referenced_facts(compiled_ruleset)


def _format_fact_value(value: Any) -> str:
    if value is None:
        return "null"
    if type(value) is bool:
        return "true" if value else "false"
    if isinstance(value, str):
        return repr(value)
    return str(value)


def _build_explanation(
    decision: str,
    reason_codes: list[str],
    matched_rules: list[str],
    facts: dict[str, Any],
    actions: list[dict[str, Any]],
) -> str:
    reasons_str = ", ".join(reason_codes)
    if matched_rules:
        rules_str = ", ".join(matched_rules)
        head = f"{decision} by {rules_str} ({reasons_str})"
    else:
        head = f"{decision} ({reasons_str})"

    parts = [head]
    if actions:
        action_str = ", ".join(f"{a['type']}:{a['account_id']}" for a in actions)
        parts.append(f"actions: {action_str}")
    if facts:
        fact_str = ", ".join(f"{k}={_format_fact_value(v)}" for k, v in facts.items())
        parts.append(f"facts: {fact_str}")
    return "; ".join(parts) + "."


class BankLedger:
    """In-memory per-session bank state and 7-step money decision pipeline."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.balances: dict[str, int] = {
            acc["account_id"]: int(acc["balance"])
            for acc in config.get("accounts", [])
        }
        self.hold_capacity_per_hour: int = int(config.get("hold_capacity_per_hour", 0))
        self.frozen_accounts: set[str] = set()
        self.confirmed_fraud_payees: set[str] = set()
        self.holds_per_hour: dict[tuple[date, int], int] = defaultdict(int)
        self.open_holds: dict[int, dict[str, Any]] = {}
        self.events_by_seq: dict[int, dict[str, Any]] = {}
        self.history: list[dict[str, Any]] = []

        raw_rules = config.get("rules") or {}
        raw_default = raw_rules.get("default") or {"decision": "APPROVE", "reason": "NONE"}
        self.ruleset: dict[str, Any] = {
            "version": raw_rules.get("version"),
            "default": {
                "decision": raw_default.get("decision", "APPROVE"),
                "reason": raw_default.get("reason", "NONE"),
            },
            "rules": [],
        }

    def apply_ruleset(self, compiled_ruleset: dict[str, Any]) -> None:
        """Replace the active compiled ruleset for subsequent events."""
        self.ruleset = compiled_ruleset

    def _record(self, event: dict[str, Any]) -> None:
        self.history.append(event)
        seq = event.get("seq")
        if seq is not None:
            self.events_by_seq[seq] = event

    def _process_analyst_verdict(self, event: dict[str, Any]) -> None:
        ref_seq = event["ref_seq"]
        verdict = event["verdict"]
        ref_event = self.events_by_seq.get(ref_seq)

        # A FRAUD verdict on a TRANSFER confirms the payee as a fraudster
        # regardless of what decision was originally made on that transfer.
        if verdict == "FRAUD" and ref_event is not None and ref_event.get("type") == "TRANSFER":
            cp = ref_event.get("counterparty")
            if isinstance(cp, dict) and cp.get("account_id") is not None:
                self.confirmed_fraud_payees.add(cp["account_id"])

        held = self.open_holds.pop(ref_seq, None)
        if held is not None:
            if verdict == "FRAUD":
                self.balances[held["account_id"]] += held["amount"]
            elif (
                verdict == "LEGIT"
                and held.get("type") == "TRANSFER"
                and held.get("rail") == "INTERNAL"
            ):
                cp_id = held["counterparty"]["account_id"]
                self.balances[cp_id] += held["amount"]

    def process_event(self, event: dict[str, Any]) -> dict[str, Any]:
        """Process one validated, in-order event and return its HTTP 200 JSON body."""
        ev_type = event["type"]

        # Non-money events
        if ev_type not in MONEY_TYPES:
            if ev_type == "ANALYST_VERDICT":
                self._process_analyst_verdict(event)
            self._record(event)
            return {
                "decision": "ACK",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
            }

        account_id: str = event["account_id"]
        amount: int = event["amount"]
        seq: int = event["seq"]

        # Step 1: Money coming in (credited even into a frozen account)
        if ev_type in MONEY_IN_TYPES:
            self.balances[account_id] += amount
            self._record(event)
            return {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": self.balances[account_id],
                "explanation": f"APPROVE (NONE); credited {amount} via {ev_type}.",
            }

        # Step 2: Frozen account
        if account_id in self.frozen_accounts:
            self._record(event)
            return {
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": self.balances[account_id],
                "explanation": f"DECLINE (ACCOUNT_FROZEN); account {account_id} is frozen.",
            }

        # Step 3: Insufficient funds
        if self.balances[account_id] < amount:
            self._record(event)
            return {
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": self.balances[account_id],
                "explanation": (
                    f"DECLINE (INSUFFICIENT_FUNDS); balance {self.balances[account_id]} < amount {amount}."
                ),
            }

        # Step 4: Rule engine
        needed_facts = _get_needed_facts(self.ruleset)
        ledger_state = {
            "balances": self.balances,
            "frozen_accounts": self.frozen_accounts,
            "confirmed_fraud_payees": self.confirmed_fraud_payees,
        }
        facts = compute_facts(event, self.history, ledger_state, needed_facts)
        res = evaluate_ruleset(self.ruleset, event, facts)

        decision: str = res["decision"]
        reason_codes: list[str] = list(res["reason_codes"])
        matched_rules: list[str] = list(res["matched_rules"])
        should_freeze: bool = bool(res.get("freeze"))

        # Step 5: Hold capacity (by Dhaka clock hour)
        if decision == "HOLD":
            dt = parse_ts_dt(event["ts"])
            hour_key = (dt.date(), dt.hour)
            if self.holds_per_hour[hour_key] >= self.hold_capacity_per_hour:
                decision = "APPROVE"
                reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
            else:
                self.holds_per_hour[hour_key] += 1

        # Step 6: Freeze
        actions: list[dict[str, Any]] = []
        if decision == "DECLINE" and should_freeze:
            self.frozen_accounts.add(account_id)
            actions = [{"type": "FREEZE", "account_id": account_id}]

        # Step 7: Apply & store
        if decision == "APPROVE":
            self.balances[account_id] -= amount
            if ev_type == "TRANSFER" and event.get("rail") == "INTERNAL":
                cp_id = event["counterparty"]["account_id"]
                self.balances[cp_id] += amount
        elif decision == "HOLD":
            self.balances[account_id] -= amount
            self.open_holds[seq] = event
        # DECLINE: balance unchanged

        self._record(event)
        balance_after = self.balances[account_id]
        explanation = _build_explanation(decision, reason_codes, matched_rules, facts, actions)

        return {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_rules,
            "actions": actions,
            "balance_after": balance_after,
            "facts": facts,
            "explanation": explanation,
        }

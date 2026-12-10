"""Automated replay test for Night_Watch_Night_0.json against a live Night Watch server."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _post_json_sync(url: str, payload: dict[str, Any], timeout: float = 8.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"_raw": raw}
        return err.code, body


async def post_decide(base_url: str, event: dict[str, Any]) -> tuple[int, dict[str, Any], float]:
    t0 = time.perf_counter()
    status, body = await asyncio.to_thread(_post_json_sync, f"{base_url.rstrip('/')}/decide", event)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return status, body, elapsed_ms


def _strict_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_strict_equal(x, y) for x, y in zip(a, b))
    return a == b


def _diff_delivery(delivery: dict[str, Any], actual_status: int, actual_body: dict[str, Any]) -> list[str]:
    diffs: list[str] = []
    exp_status = delivery["status"]
    exp_body = delivery["body"]

    if actual_status != exp_status:
        diffs.append(f"status: expected {exp_status!r}, got {actual_status!r} (body={actual_body!r})")
        return diffs

    for field in ("decision", "reason_codes", "matched_rules", "actions"):
        exp_val = exp_body.get(field)
        act_val = actual_body.get(field)
        if not _strict_equal(act_val, exp_val):
            diffs.append(f"{field}: expected {exp_val!r}, got {act_val!r}")

    if "balance_after" in exp_body:
        exp_bal = exp_body["balance_after"]
        act_bal = actual_body.get("balance_after")
        if not _strict_equal(act_bal, exp_bal):
            diffs.append(f"balance_after: expected {exp_bal!r}, got {act_bal!r}")
    else:
        act_bal = actual_body.get("balance_after")
        if act_bal is not None:
            diffs.append(f"balance_after: expected omitted/null, got {act_bal!r}")

    if "facts" in exp_body:
        exp_facts = exp_body["facts"]
        act_facts = actual_body.get("facts")
        if not isinstance(act_facts, dict):
            diffs.append(f"facts: expected dict {exp_facts!r}, got {act_facts!r}")
        else:
            exp_keys = set(exp_facts.keys())
            act_keys = set(act_facts.keys())
            if exp_keys != act_keys:
                missing = sorted(exp_keys - act_keys)
                extra = sorted(act_keys - exp_keys)
                diffs.append(f"facts keys mismatch: missing={missing}, extra={extra}")
            for k in sorted(exp_keys & act_keys):
                if not _strict_equal(act_facts[k], exp_facts[k]):
                    diffs.append(f"facts[{k!r}]: expected {exp_facts[k]!r}, got {act_facts[k]!r}")

    if "explanation" in exp_body:
        act_expl = actual_body.get("explanation")
        if not isinstance(act_expl, str) or not act_expl.strip():
            diffs.append(f"explanation: expected non-empty str, got {act_expl!r}")

    return diffs


async def _run_ooo_wave(
    base_url: str,
    block_deliveries: list[dict[str, Any]],
    order: list[int],
    stagger_s: float = 0.05,
) -> dict[int, tuple[int, dict[str, Any], float]]:
    by_seq = {d["event"]["seq"]: d for d in block_deliveries}
    ordered_seqs = order if order else [d["event"]["seq"] for d in block_deliveries]
    tasks: dict[int, asyncio.Task[tuple[int, dict[str, Any], float]]] = {}

    for idx, seq in enumerate(ordered_seqs):
        if idx > 0:
            await asyncio.sleep(stagger_s)
        delivery = by_seq[seq]
        tasks[seq] = asyncio.create_task(post_decide(base_url, delivery["event"]))

    results: dict[int, tuple[int, dict[str, Any], float]] = {}
    gathered = await asyncio.gather(*(tasks[s] for s in ordered_seqs))
    for seq, res in zip(ordered_seqs, gathered):
        results[seq] = res
    return results


async def run_night_0(base_url: str, fixture_path: Path) -> bool:
    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    deliveries: list[dict[str, Any]] = data["deliveries"]
    waves: list[dict[str, Any]] = data.get("waves", [])

    # Check /health first
    health_req = urllib.request.Request(f"{base_url.rstrip('/')}/health", method="GET")
    try:
        with urllib.request.urlopen(health_req, timeout=5.0) as resp:
            health_body = json.loads(resp.read().decode("utf-8"))
            if resp.status != 200 or health_body != {"status": "ok"}:
                print(f"[FAIL] GET /health -> {resp.status} {health_body}")
                return False
            print(f"[PASS] GET /health -> {resp.status} {health_body}")
    except Exception as exc:
        print(f"[FAIL] GET /health failed: {exc}")
        return False

    all_passed = True
    i = 0
    n = len(deliveries)

    while i < n:
        d = deliveries[i]
        wave = d.get("wave", "seq")
        if wave == "ooo":
            block_idx = d.get("block", 0)
            block_deliveries: list[dict[str, Any]] = []
            while i < n and deliveries[i].get("wave") == "ooo" and deliveries[i].get("block", 0) == block_idx:
                block_deliveries.append(deliveries[i])
                i += 1
            wave_meta = waves[block_idx] if block_idx < len(waves) else {}
            order = wave_meta.get("order", [x["event"]["seq"] for x in block_deliveries])
            results = await _run_ooo_wave(base_url, block_deliveries, order, stagger_s=0.05)
            for bd in block_deliveries:
                seq = bd["event"]["seq"]
                ev_type = bd["event"]["type"]
                status, body, ms = results[seq]
                diffs = _diff_delivery(bd, status, body)
                if diffs:
                    all_passed = False
                    print(f"[FAIL] seq={seq} ({ev_type}, wave=ooo order={order}) [{ms:.1f}ms]:")
                    for diff in diffs:
                        print(f"       - {diff}")
                else:
                    print(f"[PASS] seq={seq} ({ev_type}, wave=ooo order={order}) -> {body['decision']} [{ms:.1f}ms]")
        else:
            seq = d["event"]["seq"]
            ev_type = d["event"]["type"]
            status, body, ms = await post_decide(base_url, d["event"])
            diffs = _diff_delivery(d, status, body)
            if diffs:
                all_passed = False
                print(f"[FAIL] seq={seq} ({ev_type}, wave={wave}) [{ms:.1f}ms]:")
                for diff in diffs:
                    print(f"       - {diff}")
            else:
                print(f"[PASS] seq={seq} ({ev_type}, wave={wave}) -> {body['decision']} [{ms:.1f}ms]")
            i += 1

    print("-" * 60)
    print("NIGHT 0 RESULT:", "ALL PASSED" if all_passed else "FAILED")
    return all_passed


def _default_fixture_path() -> Path:
    local = Path(__file__).with_name("Night_Watch_Night_0.json")
    if local.exists():
        return local
    return Path(__file__).resolve().parent.parent / "Night_Watch_Night_0.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay Night_Watch_Night_0.json against Night Watch API.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of Night Watch server")
    parser.add_argument(
        "--fixture",
        default=str(_default_fixture_path()),
        help="Path to Night_Watch_Night_0.json",
    )
    args = parser.parse_args()
    ok = asyncio.run(run_night_0(args.url, Path(args.fixture)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

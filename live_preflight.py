"""Read-only checklist for the planned 2026-09-18 live-trading review.

This module never changes PAPER_TRADING, starts a process, calls an exchange,
or enables live trading.  It gives the operator a repeatable, secret-safe
snapshot immediately before making a separate manual live decision.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date, datetime
from zoneinfo import ZoneInfo

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REVIEW_DATE = date(2026, 9, 18)
LOCAL_TZ = ZoneInfo("Asia/Ho_Chi_Minh")


def build_preflight_snapshot(now: datetime | None = None) -> dict:
    """Return a secret-safe readiness snapshot without changing runtime state."""
    previous_dir = os.getcwd()
    os.chdir(BASE_DIR)
    try:
        import config
        from adaptive_learning import get_paper_readiness_snapshot

        now = now.astimezone(LOCAL_TZ) if now is not None else datetime.now(LOCAL_TZ)
        readiness = get_paper_readiness_snapshot(now=now.timestamp())
    finally:
        os.chdir(previous_dir)
    safe_policy = {
        "external_ai_disabled": not config.EXTERNAL_AI_ENABLED,
        "dqn_advisory": config.DQN_DECISION_MODE == "advisory",
        "strategy_evolution_disabled": not config.SKYNET_EVOLUTION_ENABLED,
    }
    credentials = {
        "binance_api_key_present": bool(config.API_KEY),
        "binance_secret_present": bool(config.SECRET_KEY),
    }

    blockers = []
    if now.date() < REVIEW_DATE:
        blockers.append(f"Manual live review date has not arrived ({REVIEW_DATE.isoformat()}).")
    if now.date() < REVIEW_DATE and not config.PAPER_TRADING:
        blockers.append("PAPER_TRADING is not true before the planned review date.")
    if not config.LIVE_TRADING_ACKNOWLEDGED:
        blockers.append("LIVE_TRADING_ACK is not acknowledged.")
    if not all(safe_policy.values()):
        blockers.append("One or more conservative policy gates are not in the required state.")
    if not all(credentials.values()):
        blockers.append("Binance credentials are incomplete (presence only; values are never printed).")
    if not readiness.get("all_criteria_met"):
        blockers.append(
            "Paper readiness checklist is incomplete "
            f"({readiness.get('passed_criteria', 0)}/{readiness.get('total_criteria', 0)})."
        )

    return {
        "now_local": now.isoformat(),
        "review_date": REVIEW_DATE.isoformat(),
        "mode": "paper" if config.PAPER_TRADING else "live",
        "safe_policy": safe_policy,
        "credentials": credentials,
        "paper_readiness": readiness,
        "live_switch_allowed": not blockers,
        "blockers": blockers,
    }


def main() -> int:
    snapshot = build_preflight_snapshot()
    # Windows PowerShell may expose a legacy code page; the snapshot contains
    # Vietnamese blocker text, so force a Unicode-safe diagnostic stream.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    print(json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if snapshot["live_switch_allowed"] else 1


if __name__ == "__main__":
    sys.exit(main())

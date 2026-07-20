"""Auditable, one-time repairs for known Paper ledger discontinuities.

This module deliberately keeps invalid historical events in the ledger with an
explicit marker instead of deleting them.  The original files are backed up by
the repair workflow, and the correction record makes the reason visible.
"""

import json
import logging
import math
import os
import tempfile
import time
from datetime import datetime


CORRECTIONS_FILE = "paper_ledger_corrections.json"
RNDR_RENDER_CORRECTION_ID = "20260719-rndr-render-price-discontinuity"
RNDR_LEGACY_SYMBOL = "RNDR/USDT"
RNDR_LEGACY_ENTRY = 7.03
RNDR_RENDER_EXIT = 1.482


def _finite(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def is_valid_performance_event(trade):
    """Return whether a historical event is allowed in Paper statistics."""
    return isinstance(trade, dict) and trade.get("valid_for_performance", True) is not False


def is_legacy_rndr_render_event(trade):
    """Identify the known RNDR position closed against the RENDER price feed."""
    if not isinstance(trade, dict):
        return False
    if str(trade.get("symbol", "")).strip().upper() != RNDR_LEGACY_SYMBOL:
        return False
    entry = _finite(trade.get("entry_price"), math.nan)
    exit_price = _finite(trade.get("exit_price"), math.nan)
    return (
        math.isfinite(entry)
        and math.isfinite(exit_price)
        and math.isclose(entry, RNDR_LEGACY_ENTRY, rel_tol=0.0, abs_tol=1e-9)
        and math.isclose(exit_price, RNDR_RENDER_EXIT, rel_tol=0.0, abs_tol=1e-9)
    )


def _read_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return default
    except (OSError, json.JSONDecodeError) as exc:
        logging.warning("Could not read %s: %s", path, exc)
        return default


def _write_json(path, payload):
    directory = os.path.dirname(os.path.abspath(path))
    temp_path = None
    try:
        fd, temp_path = tempfile.mkstemp(dir=directory, prefix=".paper-repair-", suffix=".json.tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _repair_history(path, correction_amount):
    payload = _read_json(path, {})
    if not isinstance(payload, dict):
        return {"events": [], "cutoff": None, "changed": False}
    trades = payload.get("trades", [])
    if not isinstance(trades, list):
        return {"events": [], "cutoff": None, "changed": False}

    affected = []
    changed = False
    repaired_trades = []
    for trade in trades:
        if is_legacy_rndr_render_event(trade):
            repaired = dict(trade)
            repaired["valid_for_performance"] = False
            repaired["invalid_reason"] = "RNDR legacy position was settled using the RENDER price feed."
            repaired_trades.append(repaired)
            affected.append(repaired)
            changed = True
        else:
            repaired_trades.append(trade)

    if not changed:
        return {"events": [], "cutoff": None, "changed": False}

    payload["trades"] = repaired_trades
    curve = payload.get("equity_curve", [])
    cutoff = min(_finite(item.get("timestamp"), math.inf) for item in affected)
    if isinstance(curve, list):
        repaired_curve = []
        for item in curve:
            if not isinstance(item, dict):
                repaired_curve.append(item)
                continue
            repaired = dict(item)
            if _finite(repaired.get("timestamp"), 0.0) >= cutoff:
                equity = _finite(repaired.get("equity"), math.nan)
                if math.isfinite(equity):
                    repaired["equity"] = equity + correction_amount
            repaired_curve.append(repaired)
        payload["equity_curve"] = repaired_curve
    _write_json(path, payload)
    return {"events": affected, "cutoff": cutoff, "changed": True}


def _restore_correction_marks(path):
    """Re-apply audit markers if an older running process rewrote the file."""
    payload = _read_json(path, {})
    if not isinstance(payload, dict) or not isinstance(payload.get("trades"), list):
        return 0
    changed = 0
    repaired_trades = []
    for trade in payload["trades"]:
        if is_legacy_rndr_render_event(trade) and trade.get("valid_for_performance", True) is not False:
            repaired = dict(trade)
            repaired["valid_for_performance"] = False
            repaired["invalid_reason"] = "RNDR legacy position was settled using the RENDER price feed."
            repaired_trades.append(repaired)
            changed += 1
        else:
            repaired_trades.append(trade)
    if changed:
        payload["trades"] = repaired_trades
        _write_json(path, payload)
    return changed


def _restore_correction_curve(path, correction_amount, cutoff):
    """Repair negative post-correction snapshots left by an older process."""
    payload = _read_json(path, {})
    if not isinstance(payload, dict) or not isinstance(payload.get("equity_curve"), list):
        return 0
    changed = 0
    repaired_curve = []
    for item in payload["equity_curve"]:
        if not isinstance(item, dict):
            repaired_curve.append(item)
            continue
        repaired = dict(item)
        timestamp = _finite(repaired.get("timestamp"), 0.0)
        equity = _finite(repaired.get("equity"), math.nan)
        if timestamp >= cutoff and math.isfinite(equity) and equity < 0:
            repaired["equity"] = equity + correction_amount
            changed += 1
        repaired_curve.append(repaired)
    if changed:
        payload["equity_curve"] = repaired_curve
        _write_json(path, payload)
    return changed


def _repair_daily_pnl(path, affected):
    payload = _read_json(path, {})
    if not isinstance(payload, dict):
        return False
    changed = False
    by_date = {}
    for trade in affected:
        timestamp = _finite(trade.get("timestamp"), 0.0)
        if timestamp <= 0:
            continue
        date_key = datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d")
        by_date[date_key] = by_date.get(date_key, 0.0) - _finite(trade.get("profit_usdt"), 0.0)
    for date_key, correction in by_date.items():
        if date_key in payload:
            payload[date_key] = _finite(payload.get(date_key)) + correction
            changed = True
    if changed:
        _write_json(path, payload)
    return changed


def _repair_risk_counters(path, affected):
    payload = _read_json(path, {})
    if not isinstance(payload, dict):
        return False
    invalid_losses = sum(
        1 for trade in affected
        if str(trade.get("event", "close")) == "close"
        and _finite(trade.get("profit_usdt"), 0.0) < 0
    )
    if invalid_losses <= 0:
        return False
    current = max(0, int(_finite(payload.get("consecutive_losses"), 0)))
    corrected = max(0, current - invalid_losses)
    if corrected == current:
        return False
    payload["consecutive_losses"] = corrected
    _write_json(path, payload)
    return True


def repair_known_paper_ledger(base_dir="."):
    """Apply the known RNDR/RENDER correction exactly once and record it."""
    correction_path = os.path.join(base_dir, CORRECTIONS_FILE)
    correction_state = _read_json(correction_path, {})
    applied = correction_state.get("applied", []) if isinstance(correction_state, dict) else []
    if any(
        isinstance(item, dict) and item.get("id") == RNDR_RENDER_CORRECTION_ID
        for item in applied
    ):
        correction_record = next(
            item for item in applied
            if isinstance(item, dict) and item.get("id") == RNDR_RENDER_CORRECTION_ID
        )
        correction_amount = _finite(correction_record.get("correction_added_to_equity"), 0.0)
        cutoff = _finite(correction_record.get("first_affected_timestamp"), math.inf)
        restored = _restore_correction_marks(os.path.join(base_dir, "performance_history.json"))
        restored += _restore_correction_marks(os.path.join(base_dir, "paper_training_history.json"))
        restored_curves = _restore_correction_curve(
            os.path.join(base_dir, "performance_history.json"), correction_amount, cutoff
        )
        restored_curves += _restore_correction_curve(
            os.path.join(base_dir, "paper_training_history.json"), correction_amount, cutoff
        )
        return {
            "status": "state_restored" if restored or restored_curves else "already_applied",
            "affected_events": restored,
            "affected_snapshots": restored_curves,
        }

    performance_path = os.path.join(base_dir, "performance_history.json")
    training_path = os.path.join(base_dir, "paper_training_history.json")
    pnl_path = os.path.join(base_dir, "pnl.json")
    risk_path = os.path.join(base_dir, "trade_history.json")
    performance = _read_json(performance_path, {})
    trades = performance.get("trades", []) if isinstance(performance, dict) else []
    affected = [trade for trade in trades if is_legacy_rndr_render_event(trade)]
    if not affected:
        return {"status": "not_needed", "affected_events": 0}

    invalid_pnl = sum(_finite(trade.get("profit_usdt"), 0.0) for trade in affected)
    correction_amount = -invalid_pnl
    first = _repair_history(performance_path, correction_amount)
    _repair_history(training_path, correction_amount)
    _repair_daily_pnl(pnl_path, affected)
    _repair_risk_counters(risk_path, affected)

    record = {
        "id": RNDR_RENDER_CORRECTION_ID,
        "applied_at": time.time(),
        "reason": "Legacy RNDR positions were closed using the renamed RENDER market price.",
        "affected_events": len(affected),
        "invalid_pnl_removed": invalid_pnl,
        "correction_added_to_equity": correction_amount,
        "first_affected_timestamp": first.get("cutoff"),
    }
    payload = {
        "schema_version": 1,
        "applied": [*applied, record],
    }
    _write_json(correction_path, payload)
    logging.warning(
        "Applied audited Paper ledger correction %s: %d invalid events, %.2f USDT removed.",
        RNDR_RENDER_CORRECTION_ID,
        len(affected),
        invalid_pnl,
    )
    return {"status": "applied", "affected_events": len(affected), "invalid_pnl": invalid_pnl}

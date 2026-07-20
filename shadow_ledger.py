"""Bounded, auditable shadow-trading ledger.

Shadow candidates are observations only: they never create an order, alter the
Paper ledger, or participate in live-readiness checks.  A candidate is settled
after a short fixed horizon so blocked directional signals can be measured
without loosening any entry gate.
"""

import hashlib
import json
import logging
import math
import os
import tempfile
import threading
import time


DEFAULT_FILE = "shadow_ledger.json"
DEFAULT_HORIZON_SECONDS = 3 * 5 * 60
DEFAULT_ROUND_TRIP_COST_PCT = 0.004
MAX_PENDING = 2_000
MAX_HISTORY = 5_000
MIN_SETTLED_FOR_PROVISIONAL = 30
MIN_SETTLED_FOR_MEASURED = 100
MIN_GATE_REVIEW_SAMPLES = 30


def _finite(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        logging.warning("Could not read shadow ledger %s: %s", path, exc)
        return None


def _write_json(path, payload):
    directory = os.path.dirname(os.path.abspath(path))
    temp_path = None
    try:
        fd, temp_path = tempfile.mkstemp(
            dir=directory, prefix=".shadow-ledger-", suffix=".json.tmp"
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        return True
    except (OSError, TypeError, ValueError) as exc:
        logging.warning("Could not write shadow ledger %s: %s", path, exc)
        return False
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _empty_state():
    return {"schema_version": 1, "pending": [], "history": [], "updated_at": 0.0}


def _sanitize_evidence(evidence):
    """Keep decision evidence small, finite and safe to persist."""
    if not isinstance(evidence, dict):
        return {}
    sanitized = {}
    for key, value in list(evidence.items())[:24]:
        name = str(key or "").strip()[:50]
        if not name:
            continue
        if isinstance(value, bool):
            sanitized[name] = value
            continue
        if isinstance(value, (int, float)):
            number = _finite(value, math.nan)
            if math.isfinite(number):
                sanitized[name] = number
            continue
        if value is not None:
            sanitized[name] = str(value)[:120]
    return sanitized


def _wilson_interval(wins, samples, z=1.96):
    """Return a conservative 95% interval for a Bernoulli win rate."""
    try:
        samples = int(samples)
        wins = int(wins)
    except (TypeError, ValueError, OverflowError):
        return 0.0, 0.0
    if samples <= 0:
        return 0.0, 0.0
    wins = max(0, min(samples, wins))
    proportion = wins / samples
    z_squared = z * z
    denominator = 1.0 + z_squared / samples
    center = (proportion + z_squared / (2.0 * samples)) / denominator
    margin = z * math.sqrt(
        proportion * (1.0 - proportion) / samples
        + z_squared / (4.0 * samples * samples)
    ) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _mean_interval(mean, squared_sum, samples, z=1.96):
    """Return an approximate 95% interval for mean net return."""
    if samples <= 0:
        return 0.0, 0.0, 0.0
    mean = _finite(mean, 0.0)
    squared_sum = max(0.0, _finite(squared_sum, 0.0))
    variance = max(0.0, squared_sum / samples - mean * mean)
    standard_deviation = math.sqrt(variance)
    margin = z * standard_deviation / math.sqrt(samples)
    return mean - margin, mean + margin, standard_deviation


class ShadowTradingLedger:
    """Persist a small, deduplicated stream of hypothetical trade outcomes."""

    def __init__(
        self,
        path=DEFAULT_FILE,
        horizon_seconds=DEFAULT_HORIZON_SECONDS,
        round_trip_cost_pct=DEFAULT_ROUND_TRIP_COST_PCT,
        max_pending=MAX_PENDING,
        max_history=MAX_HISTORY,
        clock=time.time,
    ):
        self.path = path
        self.horizon_seconds = max(1.0, _finite(horizon_seconds, DEFAULT_HORIZON_SECONDS))
        self.round_trip_cost_pct = max(0.0, _finite(round_trip_cost_pct, DEFAULT_ROUND_TRIP_COST_PCT))
        self.max_pending = max(100, int(_finite(max_pending, MAX_PENDING)))
        self.max_history = max(100, int(_finite(max_history, MAX_HISTORY)))
        self.clock = clock
        self._lock = threading.RLock()

    def _load(self):
        state = _read_json(self.path)
        if not isinstance(state, dict):
            return _empty_state()
        pending = state.get("pending", [])
        history = state.get("history", [])
        return {
            "schema_version": 1,
            "pending": [item for item in pending if isinstance(item, dict)][-self.max_pending:],
            "history": [item for item in history if isinstance(item, dict)][-self.max_history:],
            "updated_at": _finite(state.get("updated_at"), 0.0),
        }

    def _persist(self, state, now):
        state["pending"] = state["pending"][-self.max_pending:]
        state["history"] = state["history"][-self.max_history:]
        state["updated_at"] = _finite(now, self.clock())
        _write_json(self.path, state)

    @staticmethod
    def _candidate_id(symbol, signal, source_candle, decision_reason):
        # A signal can move between gates as liquidity/regime changes. Keep
        # same-gate retries deduplicated without erasing that new evidence.
        key = f"{symbol}|{signal}|{source_candle}|{decision_reason}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]

    def record_candidate(self, *args, **kwargs):
        """Serialize worker writes so concurrent symbols cannot lose samples."""
        with self._lock:
            return self._record_candidate(*args, **kwargs)

    def _record_candidate(
        self,
        symbol,
        signal,
        entry_price,
        source_candle,
        regime="UNKNOWN",
        expected_value_pct=None,
        decision_reason="filtered_before_entry",
        evidence=None,
        now=None,
    ):
        """Record one directional signal, returning its stable id when valid."""
        normalized_signal = str(signal or "").strip().upper()
        symbol = str(symbol or "").strip()
        if normalized_signal not in {"BUY", "SELL"} or not symbol or source_candle is None:
            return None
        entry = _finite(entry_price, math.nan)
        if not math.isfinite(entry) or entry <= 0:
            return None
        timestamp = _finite(self.clock() if now is None else now, self.clock())
        normalized_reason = str(decision_reason or "filtered_before_entry")[:80]
        candidate_id = self._candidate_id(
            symbol, normalized_signal, source_candle, normalized_reason
        )
        state = self._load()
        if any(item.get("id") == candidate_id for item in state["pending"] + state["history"]):
            return candidate_id
        state["pending"].append(
            {
                "id": candidate_id,
                "symbol": symbol,
                "signal": normalized_signal,
                "entry_price": entry,
                "source_candle": str(source_candle),
                "regime": str(regime or "UNKNOWN").upper(),
                "expected_value_pct": (
                    _finite(expected_value_pct, 0.0)
                    if expected_value_pct is not None
                    else None
                ),
                "decision_reason": normalized_reason,
                "evidence": _sanitize_evidence(evidence),
                "created_at": timestamp,
                "settle_after": timestamp + self.horizon_seconds,
                "status": "pending",
            }
        )
        self._persist(state, timestamp)
        return candidate_id

    def mark_prices(self, prices, now=None):
        """Settle due candidates when a valid current price is available."""
        with self._lock:
            if not isinstance(prices, dict) or not prices:
                return 0
            timestamp = _finite(self.clock() if now is None else now, self.clock())
            state = self._load()
            remaining = []
            settled = 0
            for candidate in state["pending"]:
                due_at = _finite(candidate.get("settle_after"), math.inf)
                symbol = candidate.get("symbol")
                price = _finite(prices.get(symbol), math.nan)
                if due_at > timestamp or not math.isfinite(price) or price <= 0:
                    remaining.append(candidate)
                    continue
                entry = _finite(candidate.get("entry_price"), math.nan)
                signal = str(candidate.get("signal", "")).upper()
                if not math.isfinite(entry) or entry <= 0 or signal not in {"BUY", "SELL"}:
                    continue
                gross_return = (price - entry) / entry if signal == "BUY" else (entry - price) / entry
                net_return = gross_return - self.round_trip_cost_pct
                result = dict(candidate)
                result.update(
                    {
                        "exit_price": price,
                        "gross_return_pct": gross_return,
                        "net_return_pct": net_return,
                        "win": net_return > 0,
                        "settled_at": timestamp,
                        "status": "won" if net_return > 0 else "lost",
                    }
                )
                state["history"].append(result)
                settled += 1
            if settled:
                state["pending"] = remaining
                self._persist(state, timestamp)
            return settled

    def snapshot(self):
        state = self._load()
        history = state["history"]
        returns = [_finite(item.get("net_return_pct"), 0.0) for item in history]
        wins = sum(1 for item in history if item.get("win") is True)
        by_reason = {}
        by_reason_performance = {}
        pending_by_reason = {}
        by_symbol = {}
        by_regime = {}
        for item in history:
            for target, key in (
                (by_reason, item.get("decision_reason", "unknown")),
                (by_symbol, item.get("symbol", "unknown")),
                (by_regime, item.get("regime", "UNKNOWN")),
            ):
                key = str(key or "unknown")
                target[key] = target.get(key, 0) + 1
            reason = str(item.get("decision_reason") or "unknown")
            reason_stats = by_reason_performance.setdefault(
                reason, {"samples": 0, "wins": 0, "net_return_sum": 0.0}
            )
            reason_stats["samples"] += 1
            reason_stats["wins"] += int(item.get("win") is True)
            net_return = _finite(item.get("net_return_pct"), 0.0)
            reason_stats["net_return_sum"] += net_return
            reason_stats["net_return_squared_sum"] = (
                reason_stats.get("net_return_squared_sum", 0.0) + net_return * net_return
            )
        for item in state["pending"]:
            reason = str(item.get("decision_reason") or "unknown")
            pending_by_reason[reason] = pending_by_reason.get(reason, 0) + 1
        for reason, stats in by_reason_performance.items():
            samples = max(1, stats["samples"])
            average_return = stats.pop("net_return_sum") / samples
            win_low, win_high = _wilson_interval(stats["wins"], samples)
            return_low, return_high, return_std = _mean_interval(
                average_return,
                stats.pop("net_return_squared_sum", 0.0),
                samples,
            )
            stats["win_rate"] = stats["wins"] / samples
            stats["win_rate_ci95_low"] = win_low
            stats["win_rate_ci95_high"] = win_high
            stats["avg_net_return_pct"] = average_return
            stats["avg_net_return_ci95_low"] = return_low
            stats["avg_net_return_ci95_high"] = return_high
            stats["return_std_pct"] = return_std
        gate_review = {}
        for reason, stats in by_reason_performance.items():
            samples = int(stats.get("samples", 0))
            average_high = _finite(stats.get("avg_net_return_ci95_high"), 0.0)
            average_low = _finite(stats.get("avg_net_return_ci95_low"), 0.0)
            if samples < MIN_GATE_REVIEW_SAMPLES:
                status = "insufficient_sample"
                action = "retain_block"
                note = f"Cần ít nhất {MIN_GATE_REVIEW_SAMPLES} mẫu để xem xét."
            elif average_high < 0:
                status = "evidence_supports_block"
                action = "retain_block"
                note = "Khoảng lợi nhuận 95% vẫn âm; bằng chứng đang ủng hộ việc giữ gate."
            elif average_low > 0:
                status = "candidate_manual_review"
                action = "manual_review_only"
                note = "Khoảng lợi nhuận 95% dương; chỉ tạo đề xuất xem xét thủ công."
            else:
                status = "inconclusive"
                action = "retain_block"
                note = "Khoảng lợi nhuận 95% chưa phân biệt được tốt/xấu."
            gate_review[reason] = {
                "samples": samples,
                "status": status,
                "action": action,
                "note": note,
            }
        settled_count = len(history)
        observed = history + state["pending"]
        settled_evidence_samples = sum(
            1 for item in history if isinstance(item.get("evidence"), dict) and item.get("evidence")
        )
        pending_evidence_samples = sum(
            1 for item in state["pending"] if isinstance(item.get("evidence"), dict) and item.get("evidence")
        )
        evidence_samples = settled_evidence_samples + pending_evidence_samples
        sample_status = (
            "training" if settled_count < MIN_SETTLED_FOR_PROVISIONAL
            else "provisional" if settled_count < MIN_SETTLED_FOR_MEASURED
            else "measured"
        )
        overall_average_return = sum(returns) / len(returns) if returns else 0.0
        overall_return_low, overall_return_high, overall_return_std = _mean_interval(
            overall_average_return,
            sum(value * value for value in returns),
            len(returns),
        )
        overall_win_low, overall_win_high = _wilson_interval(wins, len(history))
        return {
            "schema_version": 1,
            "horizon_seconds": self.horizon_seconds,
            "round_trip_cost_pct": self.round_trip_cost_pct,
            "min_settled_for_provisional": MIN_SETTLED_FOR_PROVISIONAL,
            "min_settled_for_measured": MIN_SETTLED_FOR_MEASURED,
            "sample_status": sample_status,
            "pending": len(state["pending"]),
            "settled": settled_count,
            "wins": wins,
            "losses": max(0, len(history) - wins),
            "win_rate": wins / len(history) if history else 0.0,
            "win_rate_ci95_low": overall_win_low,
            "win_rate_ci95_high": overall_win_high,
            "avg_net_return_pct": overall_average_return,
            "avg_net_return_ci95_low": overall_return_low,
            "avg_net_return_ci95_high": overall_return_high,
            "return_std_pct": overall_return_std,
            "evidence_samples": evidence_samples,
            "settled_evidence_samples": settled_evidence_samples,
            "pending_evidence_samples": pending_evidence_samples,
            "evidence_coverage": evidence_samples / len(observed) if observed else 0.0,
            "by_reason": by_reason,
            "by_reason_performance": by_reason_performance,
            "gate_review": gate_review,
            "pending_by_reason": pending_by_reason,
            "by_symbol": by_symbol,
            "by_regime": by_regime,
            "last_settled_at": _finite(history[-1].get("settled_at"), 0.0) if history else 0.0,
            "updated_at": _finite(state.get("updated_at"), 0.0),
        }


def get_shadow_snapshot(path=DEFAULT_FILE):
    return ShadowTradingLedger(path=path).snapshot()

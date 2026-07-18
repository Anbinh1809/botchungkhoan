"""Measured adaptive learning for the paper-trading bot."""

import json
import logging
import math
import os
import tempfile
import threading
import time
from collections import deque


PERFORMANCE_FILE = "performance_history.json"
ADAPTIVE_PARAMS_FILE = "adaptive_params.json"
ADAPTIVE_HISTORY_FILE = "adaptive_history.json"
TRAINING_HISTORY_FILE = "paper_training_history.json"
PERFORMANCE_WINDOW = 50
EQUITY_WINDOW = 200
ADAPTIVE_HISTORY_LIMIT = 200
TRAINING_HISTORY_LIMIT = 5_000
TRAINING_EQUITY_HISTORY_LIMIT = 10_000

# Passing this checklist means the bot has accumulated enough paper evidence for
# a human review. It is deliberately not an automatic live-trading switch.
READINESS_MIN_PAPER_TRADES = 300
READINESS_MIN_TRADING_DAYS = 30
READINESS_MIN_SYMBOLS = 8
READINESS_MIN_TRADES_PER_SYMBOL = 10
READINESS_MIN_RECENT_TRADES = 100
READINESS_MIN_PROFIT_FACTOR = 1.20
READINESS_MIN_RECENT_PROFIT_FACTOR = 1.10
READINESS_MIN_SHARPE = 0.35
READINESS_MAX_DRAWDOWN = 0.08
READINESS_MIN_ML_SAMPLES_PER_SYMBOL = 50
READINESS_MIN_ML_SYMBOLS = 10
READINESS_MIN_ML_ACCURACY = 0.54
READINESS_MAX_ML_STALENESS_SECONDS = 15 * 60

_file_lock = threading.RLock()


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder for the numeric types that may come from pandas/numpy."""

    def default(self, obj):
        try:
            import numpy as np

            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.bool_):
                return bool(obj)
        except ImportError:
            pass
        return super().default(obj)


def _read_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return default
    except (OSError, json.JSONDecodeError) as exc:
        logging.warning("Could not read %s: %s", path, exc)
        return default


def _write_json_atomic(path, payload):
    """Prevent the dashboard from observing a partially-written JSON file."""
    directory = os.path.dirname(os.path.abspath(path))
    temp_path = None
    try:
        fd, temp_path = tempfile.mkstemp(dir=directory, prefix=".bot-", suffix=".json.tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, cls=NumpyEncoder, allow_nan=False)
        os.replace(temp_path, path)
    except (OSError, TypeError, ValueError) as exc:
        logging.error("Could not persist %s: %s", path, exc)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _number(value, default=0.0):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def summarize_performance(trades, equity_curve):
    """Return one consistent, JSON-safe summary for the dashboard and tuner."""
    safe_trades = [trade for trade in trades if isinstance(trade, dict)]
    pnl_values = [_number(trade.get("profit_usdt")) for trade in safe_trades]
    profit_values = [_number(trade.get("profit_pct")) for trade in safe_trades]
    wins = sum(1 for trade in safe_trades if _number(trade.get("profit_usdt")) > 0)
    gross_profit = sum(value for value in pnl_values if value > 0)
    gross_loss = abs(sum(value for value in pnl_values if value < 0))
    total_trades = len(safe_trades)

    peak_equity = None
    max_drawdown = 0.0
    safe_equity = [snapshot for snapshot in equity_curve if isinstance(snapshot, dict)]
    for snapshot in safe_equity:
        equity = _number(snapshot.get("equity"))
        if peak_equity is None or equity > peak_equity:
            peak_equity = equity
        if peak_equity and peak_equity > 0:
            max_drawdown = max(max_drawdown, (peak_equity - equity) / peak_equity)

    average_return = sum(profit_values) / total_trades if total_trades else 0.0
    if total_trades >= 5:
        variance = sum((value - average_return) ** 2 for value in profit_values) / total_trades
        standard_deviation = math.sqrt(variance)
        sharpe_ratio = average_return / standard_deviation if standard_deviation else 0.0
    else:
        sharpe_ratio = 0.0

    first_equity = _number(safe_equity[0].get("equity")) if safe_equity else 0.0
    current_equity = _number(safe_equity[-1].get("equity")) if safe_equity else 0.0
    equity_return = (
        (current_equity - first_equity) / first_equity if first_equity > 0 else 0.0
    )
    last_trade_at = _number(safe_trades[-1].get("timestamp")) if safe_trades else None
    paper_trades = sum(1 for trade in safe_trades if trade.get("mode", "paper") == "paper")
    live_trades = sum(1 for trade in safe_trades if trade.get("mode") == "live")

    return {
        "total_trades": total_trades,
        "paper_trades": paper_trades,
        "live_trades": live_trades,
        "win_rate": wins / total_trades if total_trades else 0.0,
        "avg_profit_pct": average_return,
        "rolling_realized_pnl": sum(pnl_values),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": gross_profit / gross_loss if gross_loss else None,
        "expectancy_usdt": sum(pnl_values) / total_trades if total_trades else 0.0,
        "max_drawdown": max_drawdown,
        "sharpe_ratio": sharpe_ratio,
        "equity_start": first_equity,
        "equity_current": current_equity,
        "equity_return_pct": equity_return,
        "last_trade_at": last_trade_at,
        "sample_status": (
            "warming_up" if total_trades < 20 else "provisional" if total_trades < PERFORMANCE_WINDOW else "measured"
        ),
    }


def load_paper_training_history():
    """Return durable paper-training evidence without exposing a partial file."""
    data = _read_json(TRAINING_HISTORY_FILE, {})
    if not isinstance(data, dict):
        return {"trades": [], "equity_curve": []}
    return {
        "trades": [trade for trade in data.get("trades", []) if isinstance(trade, dict)],
        "equity_curve": [snapshot for snapshot in data.get("equity_curve", []) if isinstance(snapshot, dict)],
        "updated_at": _number(data.get("updated_at")),
    }


def _criterion(identifier, label, current, target, passed, detail, **extra):
    return {
        "id": identifier,
        "label": label,
        "current": current,
        "target": target,
        "passed": bool(passed),
        "detail": detail,
        **extra,
    }


def evaluate_paper_readiness(trades, equity_curve, ml_health, now=None):
    """Evaluate whether paper results justify a manual live-trading review.

    This intentionally evaluates only realized paper closes. Scale-outs, open
    positions, and in-sample-looking prediction scores cannot inflate readiness.
    """
    now = _number(now, time.time()) if now is not None else time.time()
    paper_trades = [
        trade
        for trade in trades
        if isinstance(trade, dict)
        and trade.get("mode", "paper") == "paper"
        and trade.get("event", "close") == "close"
    ]
    paper_trades.sort(key=lambda trade: _number(trade.get("timestamp")))
    timestamps = [_number(trade.get("timestamp")) for trade in paper_trades]
    timestamps = [timestamp for timestamp in timestamps if timestamp > 0]
    first_trade_at = min(timestamps) if timestamps else 0.0
    last_trade_at = max(timestamps) if timestamps else 0.0
    training_days = max(0.0, (now - first_trade_at) / 86_400) if first_trade_at else 0.0
    recent_trades = paper_trades[-READINESS_MIN_RECENT_TRADES:]
    summary = summarize_performance(paper_trades, equity_curve)
    recent_summary = summarize_performance(recent_trades, equity_curve)

    symbol_counts = {}
    for trade in paper_trades:
        symbol = str(trade.get("symbol") or "").strip().upper()
        if symbol:
            symbol_counts[symbol] = symbol_counts.get(symbol, 0) + 1
    covered_symbols = sum(
        count >= READINESS_MIN_TRADES_PER_SYMBOL for count in symbol_counts.values()
    )

    ml_health = ml_health if isinstance(ml_health, dict) else {}
    ml_symbols = ml_health.get("symbols", {}) if isinstance(ml_health.get("symbols", {}), dict) else {}
    evaluated_ml_symbols = []
    weighted_ml_samples = 0
    weighted_ml_correct = 0.0
    for symbol, snapshot in ml_symbols.items():
        if not isinstance(snapshot, dict):
            continue
        samples = int(max(0, _number(snapshot.get("samples"))))
        accuracy = min(1.0, max(0.0, _number(snapshot.get("accuracy"))))
        if samples >= READINESS_MIN_ML_SAMPLES_PER_SYMBOL:
            evaluated_ml_symbols.append(str(symbol))
            weighted_ml_samples += samples
            weighted_ml_correct += samples * accuracy
    weighted_ml_accuracy = (
        weighted_ml_correct / weighted_ml_samples if weighted_ml_samples else 0.0
    )
    ml_updated_at = _number(ml_health.get("updated_at"))
    ml_is_fresh = bool(
        ml_updated_at
        and 0 <= now - ml_updated_at <= READINESS_MAX_ML_STALENESS_SECONDS
    )

    profit_factor = summary["profit_factor"]
    recent_profit_factor = recent_summary["profit_factor"]
    criteria = [
        _criterion(
            "paper_trade_count",
            "Lệnh paper đã chốt",
            len(paper_trades),
            READINESS_MIN_PAPER_TRADES,
            len(paper_trades) >= READINESS_MIN_PAPER_TRADES,
            "Chỉ tính lệnh đã đóng hoàn toàn, không tính vị thế đang mở.",
        ),
        _criterion(
            "training_duration",
            "Thời gian quan sát",
            round(training_days, 1),
            READINESS_MIN_TRADING_DAYS,
            training_days >= READINESS_MIN_TRADING_DAYS,
            "Cần đi qua nhiều ngày thị trường, không chỉ tích lũy lệnh nhanh.",
        ),
        _criterion(
            "symbol_coverage",
            "Coin có đủ mẫu lệnh",
            covered_symbols,
            READINESS_MIN_SYMBOLS,
            covered_symbols >= READINESS_MIN_SYMBOLS,
            f"Mỗi coin cần ít nhất {READINESS_MIN_TRADES_PER_SYMBOL} lệnh đóng.",
        ),
        _criterion(
            "profit_factor",
            "Hiệu quả tổng thể",
            round(profit_factor, 2) if profit_factor is not None else None,
            READINESS_MIN_PROFIT_FACTOR,
            profit_factor is not None and profit_factor >= READINESS_MIN_PROFIT_FACTOR,
            "Tổng lãi phải lớn hơn tổng lỗ một cách có biên an toàn.",
        ),
        _criterion(
            "recent_profit_factor",
            "Hiệu quả 100 lệnh gần nhất",
            round(recent_profit_factor, 2) if recent_profit_factor is not None else None,
            READINESS_MIN_RECENT_PROFIT_FACTOR,
            len(recent_trades) >= READINESS_MIN_RECENT_TRADES
            and recent_profit_factor is not None
            and recent_profit_factor >= READINESS_MIN_RECENT_PROFIT_FACTOR,
            (
                f"Cần đủ {READINESS_MIN_RECENT_TRADES} lệnh và profit factor tối thiểu "
                f"{READINESS_MIN_RECENT_PROFIT_FACTOR:.2f}; hiện có {len(recent_trades)} lệnh."
            ),
            sample_count=len(recent_trades),
        ),
        _criterion(
            "drawdown",
            "Mức giảm vốn lớn nhất",
            round(summary["max_drawdown"] * 100, 2),
            round(READINESS_MAX_DRAWDOWN * 100, 2),
            summary["max_drawdown"] <= READINESS_MAX_DRAWDOWN,
            "Mức giảm vốn phải nằm trong giới hạn bảo vệ đã đặt.",
        ),
        _criterion(
            "sharpe",
            "Độ ổn định lợi nhuận",
            round(summary["sharpe_ratio"], 2),
            READINESS_MIN_SHARPE,
            summary["sharpe_ratio"] >= READINESS_MIN_SHARPE,
            "Đo độ đều của kết quả theo từng lệnh đã đóng.",
        ),
        _criterion(
            "ml_coverage",
            "Coin có ML đủ mẫu kiểm tra",
            len(evaluated_ml_symbols),
            READINESS_MIN_ML_SYMBOLS,
            bool(ml_health.get("model_trained"))
            and len(evaluated_ml_symbols) >= READINESS_MIN_ML_SYMBOLS,
            f"Mỗi coin ML cần ít nhất {READINESS_MIN_ML_SAMPLES_PER_SYMBOL} lần kiểm tra.",
        ),
        _criterion(
            "ml_accuracy",
            "Độ đúng ML có trọng số",
            round(weighted_ml_accuracy * 100, 2),
            round(READINESS_MIN_ML_ACCURACY * 100, 2),
            weighted_ml_samples > 0 and weighted_ml_accuracy >= READINESS_MIN_ML_ACCURACY,
            "Chỉ dùng các coin đã đủ mẫu kiểm tra riêng.",
        ),
        _criterion(
            "ml_freshness",
            "Dữ liệu ML còn mới",
            round(max(0.0, now - ml_updated_at) / 60, 1) if ml_updated_at else None,
            round(READINESS_MAX_ML_STALENESS_SECONDS / 60, 1),
            ml_is_fresh,
            "Snapshot ML phải được cập nhật gần đây khi bot đang chạy.",
        ),
    ]
    passed_count = sum(item["passed"] for item in criteria)
    ready = passed_count == len(criteria)
    has_mature_sample = (
        len(paper_trades) >= READINESS_MIN_PAPER_TRADES
        and training_days >= READINESS_MIN_TRADING_DAYS
    )
    status = "ready_for_manual_review" if ready else "needs_improvement" if has_mature_sample else "training"
    return {
        "calculated_at": now,
        "status": status,
        "all_criteria_met": ready,
        "manual_review_required": True,
        "passed_criteria": passed_count,
        "total_criteria": len(criteria),
        "criteria": criteria,
        "summary": {
            "paper_trades": len(paper_trades),
            "training_days": round(training_days, 1),
            "covered_symbols": covered_symbols,
            "profit_factor": profit_factor,
            "recent_profit_factor": recent_profit_factor,
            "max_drawdown": summary["max_drawdown"],
            "sharpe_ratio": summary["sharpe_ratio"],
            "ml_evaluated_symbols": len(evaluated_ml_symbols),
            "ml_weighted_accuracy": weighted_ml_accuracy,
            "last_paper_trade_at": last_trade_at,
        },
    }


def get_paper_readiness_snapshot(ml_health_file="ml_health.json", now=None):
    """Evaluate the durable Paper ledger used by both runtime and dashboard."""
    training_history = load_paper_training_history()
    trades = training_history.get("trades", [])
    equity_curve = training_history.get("equity_curve", [])
    if not trades:
        rolling_history = _read_json(PERFORMANCE_FILE, {})
        if isinstance(rolling_history, dict):
            trades = rolling_history.get("trades", [])
            equity_curve = rolling_history.get("equity_curve", [])
    ml_health = _read_json(ml_health_file, {})
    return evaluate_paper_readiness(trades, equity_curve, ml_health, now=now)


class PerformanceTracker:
    """Persist paper/live outcomes and calculate rolling performance metrics."""

    def __init__(self, window_size=PERFORMANCE_WINDOW):
        self.window_size = window_size
        self.trades = deque(maxlen=window_size)
        self.equity_curve = deque(maxlen=EQUITY_WINDOW)
        self.training_trades = deque(maxlen=TRAINING_HISTORY_LIMIT)
        self.training_equity_curve = deque(maxlen=TRAINING_EQUITY_HISTORY_LIMIT)
        self.paper_equity_model = None
        self._load_history()

    def _load_history(self):
        data = _read_json(PERFORMANCE_FILE, {})
        if not isinstance(data, dict):
            return
        if data.get("paper_equity_model") == "single_wallet":
            self.paper_equity_model = "single_wallet"
        for trade in data.get("trades", [])[-self.window_size:]:
            if isinstance(trade, dict):
                self.trades.append(trade)
        for snapshot in data.get("equity_curve", [])[-EQUITY_WINDOW:]:
            if isinstance(snapshot, dict):
                self.equity_curve.append(snapshot)

        training_data = _read_json(TRAINING_HISTORY_FILE, {})
        if isinstance(training_data, dict):
            training_trades = training_data.get("trades", [])
            training_equity_curve = training_data.get("equity_curve", [])
        else:
            training_trades = []
            training_equity_curve = []

        # Existing installs only have the rolling file. Seed the durable ledger
        # once so upgrading does not discard the paper evidence already earned.
        if not isinstance(training_trades, list):
            training_trades = []
        if not isinstance(training_equity_curve, list):
            training_equity_curve = []
        if not training_trades:
            training_trades = data.get("trades", [])
        if not training_equity_curve:
            training_equity_curve = data.get("equity_curve", [])
        for trade in training_trades[-TRAINING_HISTORY_LIMIT:]:
            if isinstance(trade, dict):
                self.training_trades.append(trade)
        for snapshot in training_equity_curve[-TRAINING_EQUITY_HISTORY_LIMIT:]:
            if isinstance(snapshot, dict):
                self.training_equity_curve.append(snapshot)

    def _save_history(self):
        with _file_lock:
            _write_json_atomic(
                PERFORMANCE_FILE,
                {
                    "schema_version": 3,
                    "updated_at": time.time(),
                    "trades": list(self.trades),
                    "equity_curve": list(self.equity_curve),
                    "summary": self.get_performance_summary(),
                    **(
                        {"paper_equity_model": self.paper_equity_model}
                        if self.paper_equity_model
                        else {}
                    ),
                },
            )
            _write_json_atomic(
                TRAINING_HISTORY_FILE,
                {
                    "schema_version": 1,
                    "updated_at": time.time(),
                    "trades": list(self.training_trades),
                    "equity_curve": list(self.training_equity_curve),
                },
            )

    def record_trade(
        self,
        symbol,
        trade_type,
        entry_price,
        exit_price,
        profit_usdt,
        profit_pct,
        *,
        mode="paper",
        event="close",
    ):
        """Record a realized position event after validating all numeric fields."""
        numeric_fields = (entry_price, exit_price, profit_usdt, profit_pct)
        if not all(math.isfinite(_number(value, math.nan)) for value in numeric_fields):
            logging.error("Ignoring non-finite trade result for %s", symbol)
            return None

        trade = {
            "symbol": str(symbol),
            "type": str(trade_type),
            "entry_price": _number(entry_price),
            "exit_price": _number(exit_price),
            "profit_usdt": _number(profit_usdt),
            "profit_pct": _number(profit_pct),
            "timestamp": time.time(),
            "is_win": _number(profit_usdt) > 0,
            "mode": mode if mode in {"paper", "live"} else "unknown",
            "event": event if event in {"close", "scale_out"} else "close",
        }
        self.trades.append(trade)
        self.training_trades.append(trade)
        self._save_history()
        return trade

    def record_equity_snapshot(self, total_equity):
        equity = _number(total_equity, math.nan)
        if not math.isfinite(equity):
            logging.error("Ignoring non-finite equity snapshot")
            return
        snapshot = {"equity": equity, "timestamp": time.time()}
        self.equity_curve.append(snapshot)
        self.training_equity_curve.append(snapshot)
        self._save_history()

    def get_win_rate(self):
        return self.get_performance_summary()["win_rate"]

    def get_avg_profit_pct(self):
        return self.get_performance_summary()["avg_profit_pct"]

    def get_max_drawdown(self):
        return self.get_performance_summary()["max_drawdown"]

    def get_estimated_sharpe(self):
        return self.get_performance_summary()["sharpe_ratio"]

    def get_recent_streak(self):
        if not self.trades:
            return 0
        streak = 0
        last_is_win = bool(self.trades[-1].get("is_win", False))
        for trade in reversed(self.trades):
            if bool(trade.get("is_win", False)) != last_is_win:
                break
            streak += 1
        return streak if last_is_win else -streak

    def get_performance_summary(self):
        summary = summarize_performance(list(self.trades), list(self.equity_curve))
        summary["streak"] = self.get_recent_streak()
        return summary


REGIME_PARAM_DEFAULTS = {
    "TRENDING": {"atr_sl_mult": 1.8, "atr_tp_mult": 3.0, "rsi_thresh": 75, "risk_factor": 1.5},
    "MEAN_REVERTING": {"atr_sl_mult": 1.0, "atr_tp_mult": 1.5, "rsi_thresh": 65, "risk_factor": 1.0},
    "HIGH_VOLATILITY": {"atr_sl_mult": 2.0, "atr_tp_mult": 2.5, "rsi_thresh": 70, "risk_factor": 0.8},
    "UNKNOWN": {"atr_sl_mult": 1.2, "atr_tp_mult": 2.0, "rsi_thresh": 70, "risk_factor": 1.2},
}


def load_adaptive_history(limit=30):
    data = _read_json(ADAPTIVE_HISTORY_FILE, {"history": []})
    history = data.get("history", []) if isinstance(data, dict) else []
    return [entry for entry in history if isinstance(entry, dict)][-limit:]


class AdaptiveParameterTuner:
    """Tune parameters smoothly, retaining evidence for every adjustment."""

    TUNE_INTERVAL = 300
    MIN_TRADES_FOR_DEFENSIVE_TUNING = 10
    MIN_TRADES_FOR_EXPANSION = 50
    MIN_PROFIT_FACTOR_FOR_EXPANSION = 1.15
    MAX_DRAWDOWN_FOR_EXPANSION = 0.08
    MAX_RISK_FACTOR = 1.20

    def __init__(self, performance_tracker):
        self.perf = performance_tracker
        self.last_tune_time = 0
        self.current_params = self._load_params()
        self.ema_alpha = 0.3
        self._save_params()

    def _bound_params(self, params):
        bounded = dict(params)
        bounded["atr_sl_mult"] = max(0.8, min(3.5, _number(bounded.get("atr_sl_mult"), 1.5)))
        bounded["atr_tp_mult"] = max(1.5, min(6.0, _number(bounded.get("atr_tp_mult"), 2.0)))
        bounded["rsi_thresh"] = max(55, min(85, _number(bounded.get("rsi_thresh"), 70)))
        bounded["risk_factor"] = max(
            0.3,
            min(self.MAX_RISK_FACTOR, _number(bounded.get("risk_factor"), 1.0)),
        )
        return bounded

    def _load_params(self):
        loaded = _read_json(ADAPTIVE_PARAMS_FILE, {})
        params = REGIME_PARAM_DEFAULTS["UNKNOWN"].copy()
        if isinstance(loaded, dict):
            for key in params:
                value = loaded.get(key)
                if isinstance(value, (int, float)) and math.isfinite(value):
                    params[key] = float(value)
        return self._bound_params(params)

    def _save_params(self):
        with _file_lock:
            _write_json_atomic(ADAPTIVE_PARAMS_FILE, self.current_params)

    def _record_tune(self, regime, performance, before):
        stored_data = _read_json(ADAPTIVE_HISTORY_FILE, {"history": []})
        stored_history = stored_data.get("history", []) if isinstance(stored_data, dict) else []
        history = [entry for entry in stored_history if isinstance(entry, dict)][-ADAPTIVE_HISTORY_LIMIT:]
        delta = {
            key: round(self.current_params[key] - before.get(key, self.current_params[key]), 4)
            for key in self.current_params
        }
        history.append(
            {
                "timestamp": time.time(),
                "regime": regime,
                "params": self.current_params.copy(),
                "delta": delta,
                "performance": performance,
            }
        )
        payload = {"history": history[-ADAPTIVE_HISTORY_LIMIT:]}
        if isinstance(stored_data, dict) and stored_data.get("paper_equity_model"):
            payload["paper_equity_model"] = stored_data["paper_equity_model"]
        if isinstance(stored_data, dict) and stored_data.get("schema_version"):
            payload["schema_version"] = stored_data["schema_version"]
        with _file_lock:
            _write_json_atomic(ADAPTIVE_HISTORY_FILE, payload)

    def should_tune(self):
        return time.time() - self.last_tune_time >= self.TUNE_INTERVAL

    def tune(self, current_regime="UNKNOWN"):
        if not self.should_tune():
            return self.current_params

        self.last_tune_time = time.time()
        before = self.current_params.copy()
        target_params = REGIME_PARAM_DEFAULTS.get(current_regime, REGIME_PARAM_DEFAULTS["UNKNOWN"]).copy()
        performance = self.perf.get_performance_summary()
        win_rate = performance["win_rate"]
        streak = performance["streak"]
        total_trades = performance["total_trades"]
        profit_factor = performance.get("profit_factor")
        max_drawdown = performance.get("max_drawdown", 0.0)

        if win_rate < 0.4 and total_trades >= self.MIN_TRADES_FOR_DEFENSIVE_TUNING:
            target_params["atr_sl_mult"] *= 0.85
            target_params["risk_factor"] *= 0.7
            logging.info("[ADAPTIVE] Low win rate %.0f%%: reducing risk.", win_rate * 100)
        elif (
            win_rate > 0.65
            and performance["avg_profit_pct"] > 0
            and total_trades >= self.MIN_TRADES_FOR_EXPANSION
            and profit_factor is not None
            and profit_factor >= self.MIN_PROFIT_FACTOR_FOR_EXPANSION
            and max_drawdown <= self.MAX_DRAWDOWN_FOR_EXPANSION
        ):
            target_params["atr_sl_mult"] *= 1.1
            target_params["risk_factor"] = min(
                target_params["risk_factor"] * 1.15,
                self.MAX_RISK_FACTOR,
            )
            logging.info(
                "[ADAPTIVE] Validated paper performance %.0f%% with PF %.2f: modest expansion.",
                win_rate * 100,
                profit_factor,
            )

        if streak <= -3:
            target_params["risk_factor"] *= 0.5
            logging.info("[ADAPTIVE] Losing streak %d: defensive sizing enabled.", abs(streak))
        if performance["max_drawdown"] > 0.10:
            target_params["risk_factor"] *= 0.6
            logging.info("[ADAPTIVE] Drawdown %.1f%%: capital protection enabled.", performance["max_drawdown"] * 100)

        for key in ("atr_sl_mult", "atr_tp_mult", "rsi_thresh", "risk_factor"):
            target = target_params[key]
            previous = self.current_params.get(key, target)
            self.current_params[key] = round(self.ema_alpha * target + (1 - self.ema_alpha) * previous, 4)

        self.current_params = self._bound_params(self.current_params)

        self._save_params()
        self._record_tune(current_regime, performance, before)
        logging.info(
            "[ADAPTIVE TUNE] regime=%s atr_sl=%.2f atr_tp=%.2f rsi=%.0f risk=%.2f trades=%d",
            current_regime,
            self.current_params["atr_sl_mult"],
            self.current_params["atr_tp_mult"],
            self.current_params["rsi_thresh"],
            self.current_params["risk_factor"],
            total_trades,
        )
        return self.current_params

    def get_current_params(self):
        return self.current_params.copy()


class DecayingMemory:
    """Give newer lessons more weight than older lessons."""

    DECAY_HALF_LIFE = 7 * 24 * 3600

    @staticmethod
    def get_weighted_lessons(memories, top_n=5):
        if not memories:
            return ""
        now = time.time()
        scored = []
        for memory in memories:
            if not isinstance(memory, dict):
                continue
            age_seconds = max(0, now - _number(memory.get("timestamp"), now - 86400))
            weight = math.exp(-0.693 * age_seconds / DecayingMemory.DECAY_HALF_LIFE)
            scored.append((weight, memory.get("symbol", ""), memory.get("lesson", "")))
        scored.sort(reverse=True)
        return "\n".join(
            f"- [{symbol}] {lesson} (weight: {weight:.2f})"
            for weight, symbol, lesson in scored[:top_n]
        )

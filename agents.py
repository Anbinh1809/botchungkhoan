import os
import json
import os
import time
import logging
import threading
import math
import tempfile
from dataclasses import dataclass
import strategy
from config import (  # MED-03 FIX: import để dùng trong Monte Carlo
    LIVE_TRADING_ACKNOWLEDGED,
    PAPER_TRADING,
    RISK_PER_TRADE_PCT,
    ENTRY_MIN_EXPECTED_VALUE_PCT,
    ENTRY_ROUND_TRIP_COST_PCT,
    ENTRY_SLIPPAGE_PCT,
    resolve_exchange_symbol,
)
from ml_model import predict_next_candle
from memory import get_context_penalty
from whale_tracker import get_whale_movements
from regime import get_market_regime_snapshot
from runtime_metrics import runtime_metrics


def _finite_number(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def calculate_expected_value(signal, entry_price, atr, atr_sl_mult, atr_tp_mult,
                             ml_prob, cost_pct=ENTRY_ROUND_TRIP_COST_PCT,
                             slippage_pct=ENTRY_SLIPPAGE_PCT):
    """Estimate directional return after conservative round-trip costs."""
    signal = str(signal or '').upper()
    entry_price = _finite_number(entry_price, 0.0)
    atr = _finite_number(atr, 0.0)
    sl_mult = _finite_number(atr_sl_mult, 0.0)
    tp_mult = _finite_number(atr_tp_mult, 0.0)
    ml_prob = min(1.0, max(0.0, _finite_number(ml_prob, 0.5)))
    if signal not in {'BUY', 'SELL'} or entry_price <= 0 or atr <= 0 or sl_mult <= 0 or tp_mult <= 0:
        return {
            'valid': False, 'win_probability': ml_prob, 'reward_pct': 0.0,
            'risk_pct': 0.0, 'cost_pct': 0.0, 'net_ev_pct': -1.0,
        }
    win_probability = ml_prob if signal == 'BUY' else 1.0 - ml_prob
    reward_pct = tp_mult * atr / entry_price
    risk_pct = sl_mult * atr / entry_price
    total_cost_pct = max(0.0, _finite_number(cost_pct)) + max(0.0, _finite_number(slippage_pct))
    net_ev_pct = win_probability * reward_pct - (1.0 - win_probability) * risk_pct - total_cost_pct
    return {
        'valid': True,
        'win_probability': round(win_probability, 6),
        'reward_pct': round(reward_pct, 6),
        'risk_pct': round(risk_pct, 6),
        'cost_pct': round(total_cost_pct, 6),
        'net_ev_pct': round(net_ev_pct, 6),
        'minimum_ev_pct': ENTRY_MIN_EXPECTED_VALUE_PCT,
    }


class DeferredHoldTracker:
    """Resolve skipped trade ideas after their future candles have closed."""

    def __init__(self, path='dqn_hold_pending.json', horizon=3, cost_pct=0.004,
                 max_pending=2000):
        self.path = path
        self.horizon = max(1, int(horizon))
        self.cost_pct = max(0.0, _finite_number(cost_pct))
        self.max_pending = max(100, int(max_pending))
        self.pending = {}
        self.lock = threading.RLock()
        self._load()

    @staticmethod
    def _timestamp_key(value):
        try:
            return value.isoformat()
        except AttributeError:
            return str(value)

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, 'r', encoding='utf-8') as handle:
                payload = json.load(handle)
            items = payload.get('pending', []) if isinstance(payload, dict) else []
            if not isinstance(items, list):
                return
            for item in items[-self.max_pending:]:
                if not isinstance(item, dict):
                    continue
                state = item.get('state')
                if not isinstance(state, list) or not state:
                    continue
                numeric_state = [_finite_number(value, math.nan) for value in state]
                if not all(math.isfinite(value) for value in numeric_state):
                    continue
                source_price = _finite_number(item.get('source_price'))
                proposed_action = str(item.get('proposed_action', '')).upper()
                if source_price <= 0 or proposed_action not in {'BUY', 'SELL'}:
                    continue
                item_id = str(item.get('id', ''))
                if not item_id:
                    continue
                self.pending[item_id] = {
                    'id': item_id,
                    'symbol': str(item.get('symbol', '')),
                    'source_timestamp': str(item.get('source_timestamp', '')),
                    'source_price': source_price,
                    'proposed_action': proposed_action,
                    'state': numeric_state,
                    'reason': str(item.get('reason', ''))[:200],
                    'created_at': _finite_number(item.get('created_at'), time.time()),
                }
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            logging.warning("Could not restore pending HOLD outcomes: %s", exc)

    def _persist(self):
        temp_path = None
        try:
            directory = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(directory, exist_ok=True)
            fd, temp_path = tempfile.mkstemp(
                dir=directory, prefix='.dqn-hold-', suffix='.json.tmp'
            )
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                json.dump(
                    {
                        'schema_version': 1,
                        'horizon': self.horizon,
                        'cost_pct': self.cost_pct,
                        'pending': list(self.pending.values()),
                    },
                    handle,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
        except (OSError, TypeError, ValueError) as exc:
            logging.warning("Could not persist pending HOLD outcomes: %s", exc)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    def record(self, symbol, df, proposed_action, state, reason=''):
        proposed_action = str(proposed_action or '').upper()
        if proposed_action not in {'BUY', 'SELL'} or len(df) < 2 or 'timestamp' not in df:
            return False
        try:
            source = df.iloc[-2]
            source_timestamp = self._timestamp_key(source['timestamp'])
            source_price = float(source['close'])
            numeric_state = [_finite_number(value, math.nan) for value in state]
        except (IndexError, KeyError, TypeError, ValueError):
            return False
        if source_price <= 0 or not math.isfinite(source_price):
            return False
        if not numeric_state or not all(math.isfinite(value) for value in numeric_state):
            return False
        item_id = f"{symbol}|{source_timestamp}|{proposed_action}"
        with self.lock:
            if item_id in self.pending:
                return False
            self.pending[item_id] = {
                'id': item_id,
                'symbol': str(symbol),
                'source_timestamp': source_timestamp,
                'source_price': source_price,
                'proposed_action': proposed_action,
                'state': numeric_state,
                'reason': str(reason or '')[:200],
                'created_at': time.time(),
            }
            while len(self.pending) > self.max_pending:
                oldest_id = min(
                    self.pending,
                    key=lambda key: self.pending[key].get('created_at', 0),
                )
                self.pending.pop(oldest_id, None)
            self._persist()
        return True

    def evaluate(self, symbol, df, next_state):
        """Return resolved HOLD rewards using closed candles only."""
        if len(df) < self.horizon + 2 or 'timestamp' not in df:
            return []
        closed_limit = len(df) - 2
        timestamp_positions = {
            self._timestamp_key(df.iloc[index]['timestamp']): index
            for index in range(closed_limit + 1)
        }
        numeric_next_state = [_finite_number(value, math.nan) for value in next_state]
        if not numeric_next_state or not all(math.isfinite(value) for value in numeric_next_state):
            return []

        resolved = []
        changed = False
        with self.lock:
            for item_id, item in list(self.pending.items()):
                if item.get('symbol') != str(symbol):
                    continue
                source_position = timestamp_positions.get(item.get('source_timestamp'))
                if source_position is None or source_position + self.horizon > closed_limit:
                    continue
                target = df.iloc[source_position + self.horizon]
                target_price = _finite_number(target.get('close'))
                source_price = _finite_number(item.get('source_price'))
                if source_price <= 0 or target_price <= 0:
                    continue
                direction = 1.0 if item['proposed_action'] == 'BUY' else -1.0
                missed_net_return = (
                    direction * (target_price - source_price) / source_price
                    - self.cost_pct
                )
                resolved.append({
                    'state': item['state'],
                    'next_state': numeric_next_state,
                    'reward': max(-5.0, min(5.0, -missed_net_return * 100.0)),
                    'proposed_action': item['proposed_action'],
                    'source_timestamp': item['source_timestamp'],
                    'target_timestamp': self._timestamp_key(target['timestamp']),
                })
                self.pending.pop(item_id, None)
                changed = True
            if changed:
                self._persist()
        return resolved


def _approve_local_signal(signal, macro_trend, ml_prob, ml_confidence, ml_is_reliable,
                          signal_quality, vol_ratio):
    """Make the final entry decision from reproducible local evidence only."""
    signal = str(signal or '').upper()
    macro_trend = str(macro_trend or '').upper()
    signal_quality = str(signal_quality or '').upper()
    ml_prob = min(1.0, max(0.0, _finite_number(ml_prob, 0.5)))
    ml_confidence = min(1.0, max(0.0, _finite_number(ml_confidence)))
    vol_ratio = _finite_number(vol_ratio, 0.0)

    if signal not in {'BUY', 'SELL'}:
        return False, 'Không có tín hiệu vào lệnh cục bộ.'
    if signal == 'BUY' and macro_trend == 'DOWNTREND':
        return False, 'Xu hướng khung lớn đang giảm.'
    if signal == 'SELL' and macro_trend == 'UPTREND':
        return False, 'Xu hướng khung lớn đang tăng.'
    if signal_quality not in {'MEDIUM', 'HIGH'}:
        return False, 'Chất lượng tín hiệu kỹ thuật chưa đủ.'
    if not ml_is_reliable:
        return False, 'ML chưa có đủ dữ liệu kiểm chứng.'

    direction_probability = ml_prob if signal == 'BUY' else 1.0 - ml_prob
    if direction_probability < 0.55:
        return False, f'ML mới đồng thuận {direction_probability:.0%} cho hướng {signal}.'
    if ml_confidence < 0.45:
        return False, f'Các mô hình ML còn bất đồng ({ml_confidence:.0%}).'
    if not math.isfinite(vol_ratio) or vol_ratio <= 0:
        return False, 'Dữ liệu khối lượng không hợp lệ.'

    return (
        True,
        f'Cổng cục bộ đạt: TA {signal_quality}, ML {direction_probability:.0%}, '
        f'đồng thuận {ml_confidence:.0%}, volume {vol_ratio:.1f}x.',
    )


def _has_exchange_credentials(exchange):
    """Binance private endpoints require both an API key and a secret."""
    return bool(getattr(exchange, 'apiKey', None) and getattr(exchange, 'secret', None))


def _exchange_market_symbol(exchange, symbol):
    """Use CCXT's explicit USD-M contract notation for Futures-only calls."""
    options = getattr(exchange, "options", {})
    default_type = str(options.get("defaultType", "")).lower() if isinstance(options, dict) else ""
    markets = getattr(exchange, "markets", {})
    has_usdm_market = isinstance(markets, dict) and any(
        isinstance(market_symbol, str) and ":USDT" in market_symbol
        for market_symbol in markets
    )
    if default_type in {"future", "futures", "swap"} or has_usdm_market:
        return resolve_exchange_symbol(exchange, symbol)
    return symbol


@dataclass
class OrderExecutionResult:
    """Outcome of an order that preserves partial execution details."""

    requested_amount: float
    submitted_amount: float = 0.0
    complete: bool = False
    error: str | None = None
    average_price: float | None = None

    def __bool__(self):
        return self.complete

    @classmethod
    def from_exchange_order(cls, requested_amount, order):
        """Build a conservative execution result from CCXT's normalized order payload."""
        try:
            requested = float(requested_amount)
        except (TypeError, ValueError):
            requested = 0.0
        if not math.isfinite(requested) or requested <= 0:
            return cls(requested, error="Order amount must be positive")

        if not isinstance(order, dict):
            return cls(
                requested,
                0.0,
                False,
                "Exchange did not return order details; reconcile before retrying.",
            )

        status = str(order.get("status") or "").lower()
        raw_filled = order.get("filled")
        if raw_filled is None and status in {"closed", "filled"}:
            raw_filled = order.get("amount")
        if raw_filled is None:
            return cls(
                requested,
                0.0,
                False,
                "Exchange did not report a filled amount; reconcile the order before retrying.",
            )
        try:
            filled = float(raw_filled)
        except (TypeError, ValueError):
            if status in {"closed", "filled"}:
                return cls(requested, requested, complete=True)
            return cls(
                requested,
                0.0,
                False,
                "Exchange did not report a filled amount; reconcile the order before retrying.",
            )

        if not math.isfinite(filled):
            return cls(requested, 0.0, False, "Exchange returned a non-finite filled amount")

        filled = max(0.0, min(requested, filled))
        tolerance = max(1e-12, requested * 1e-8)
        terminal_failure = status in {"canceled", "cancelled", "rejected", "expired", "failed"}
        complete = filled >= requested - tolerance and not terminal_failure
        error = None if complete else f"Order {status or 'response'} filled {filled:.8f}/{requested:.8f}"
        average_price = None
        for field_name in ("average", "price"):
            try:
                candidate = float(order.get(field_name))
            except (TypeError, ValueError):
                continue
            if math.isfinite(candidate) and candidate > 0:
                average_price = candidate
                break
        return cls(requested, filled, complete, error, average_price)

class AnalystAgent:
    """Giám đốc Phân tích (Analyst AI): Phân tích đa khung thời gian + ML + Gemini."""
    def __init__(self):
        pass
        
    def analyze(self, symbol, df, df_htf, current_rsi_thresh, market_regime=None):
        # Kiểm tra vĩ mô chuẩn xác trên khung HTF (1H/4H) thay vì LTF
        macro_trend = strategy.check_macro_trend(df_htf.copy()) if df_htf is not None else strategy.check_macro_trend(df.copy())
        
        # Dự đoán Machine Learning (trả về dict với prob, confidence, accuracy)
        ml_result = predict_next_candle(symbol, df)
        ml_prob = ml_result['prob']
        ml_raw_prob = ml_result.get('raw_prob', ml_prob)
        ml_confidence = ml_result.get('confidence', 0.0)
        # Missing reliability evidence must fail closed.  A malformed or
        # partial ML provider result must never become an approval by default.
        ml_is_reliable = ml_result.get('is_reliable', False)
        ml_regime_reliable = ml_result.get('regime_reliable', False)
        
        # Phân tích kỹ thuật (TA) trên khung LTF (hiện tại)
        result = strategy.check_buy_sell_signals(df, rsi_thresh=current_rsi_thresh)
        signal = result['signal']
        raw_signal = signal
        rejection_reason = None
        approval_reason = "Chưa có tín hiệu vào lệnh."
        atr = result['atr']
        signal_quality = result.get('quality', 'LOW')
        vol_ratio = result.get('vol_ratio', 1.0)
        regime_snapshot = (
            market_regime if isinstance(market_regime, dict)
            else get_market_regime_snapshot(df)
        )
        regime = str(regime_snapshot.get('regime', 'UNKNOWN')).upper()
        expected_value = calculate_expected_value(
            signal,
            df.iloc[-2].get('close', 0) if len(df) >= 2 else 0,
            atr,
            1.5,
            3.0,
            ml_prob,
        )
        try:
            last_closed = df.iloc[-2]
            memory_context = get_context_penalty(
                symbol,
                last_closed.get('RSI', 50),
                last_closed.get('MACD_line', 0),
                last_closed.get('MACD_signal', 0),
            )
        except (IndexError, AttributeError, TypeError, ValueError):
            memory_context = {'penalty': 0.0, 'matches': 0, 'symbol': symbol}
        
        # MACRO TREND FILTER: Chặn vào lệnh ngược xu hướng lớn (MTF)
        if signal == 'BUY' and macro_trend == 'DOWNTREND':
            logging.info(f"📉 [MTF FILTER] Hủy BUY {symbol}: Khung 1H đang DOWNTREND")
            signal = 'HOLD'
            rejection_reason = 'macro_filter'
            approval_reason = 'Khung 1H đang giảm, ngược với tín hiệu BUY.'
        elif signal == 'SELL' and macro_trend == 'UPTREND':
            logging.info(f"📈 [MTF FILTER] Hủy SELL {symbol}: Khung 1H đang UPTREND")
            signal = 'HOLD'
            rejection_reason = 'macro_filter'
            approval_reason = 'Khung 1H đang tăng, ngược với tín hiệu SELL.'

        # This strategy is trend-following. In a mean-reverting regime, its
        # breakout triggers are more likely to be whipsaws than edge.
        if signal != 'HOLD' and regime == 'MEAN_REVERTING':
            logging.info("[REGIME FILTER] Skip %s %s: market is mean-reverting.", symbol, signal)
            signal = 'HOLD'
            rejection_reason = 'regime_filter'
            approval_reason = 'Thị trường đang đi ngang; chiến lược bám xu hướng tạm thời không vào lệnh.'
        elif signal != 'HOLD' and regime == 'HIGH_VOLATILITY' and signal_quality != 'HIGH':
            logging.info("[REGIME FILTER] Skip %s %s: high volatility needs a HIGH-quality setup.", symbol, signal)
            signal = 'HOLD'
            rejection_reason = 'regime_filter'
            approval_reason = 'Biến động mạnh nhưng chất lượng tín hiệu chưa đủ cao.'

        if signal != 'HOLD' and not ml_regime_reliable:
            logging.info("[ML REGIME GATING] Skip %s %s: insufficient evidence in %s.", symbol, signal, regime)
            signal = 'HOLD'
            rejection_reason = 'ml_regime_unreliable'
            approval_reason = f'ML chưa đủ mẫu để tin cậy trong regime {regime}.'
        
        # ML CONFIDENCE FILTER (ML GATING)
        # Nếu ML dự đoán xác suất ngược lại với lệnh, chặn lệnh ngay lập tức!
        # Điều này bảo vệ bot khỏi các lệnh rác và giúp bot khôn hơn theo thời gian (vì ML liên tục tự học).
        if signal == 'BUY' and ml_prob < 0.55:
            logging.info(f"🧠 [ML GATING] Hủy BUY {symbol}: ML dự đoán khả năng tăng chỉ {ml_prob*100:.1f}%")
            signal = 'HOLD'
            rejection_reason = 'ml_gate'
            approval_reason = f'ML chưa đồng thuận với BUY (xác suất tăng {ml_prob*100:.1f}%).'
        elif signal == 'SELL' and ml_prob > 0.45:
            logging.info(f"🧠 [ML GATING] Hủy SELL {symbol}: ML dự đoán khả năng giảm quá thấp (Tăng {ml_prob*100:.1f}%)")
            signal = 'HOLD'
            rejection_reason = 'ml_gate'
            approval_reason = f'ML chưa đồng thuận với SELL (xác suất giảm {(1.0 - ml_prob)*100:.1f}%).'
            
        if signal != 'HOLD' and not ml_is_reliable:
            logging.info(f"⚠️ [ML GATING] ML accuracy thấp; chặn tín hiệu {signal} cho {symbol}.")
            signal = 'HOLD'
            rejection_reason = 'ml_unreliable'
            approval_reason = 'Độ tin cậy ML hiện chưa đạt ngưỡng an toàn.'

        # Final approval is deterministic: no external AI provider can block or
        # approve an order. The same local evidence remains auditable in logs.
        is_local_approved = False
        if signal != 'HOLD':
            is_local_approved, approval_reason = _approve_local_signal(
                signal,
                macro_trend,
                ml_prob,
                ml_confidence,
                ml_is_reliable,
                signal_quality,
                vol_ratio,
            )
            if not is_local_approved:
                signal = 'HOLD'
                rejection_reason = 'local_gate'
                approval_reason = f"Cổng cục bộ từ chối: {approval_reason}"

        return {
            'signal': signal,
            'raw_signal': raw_signal,
            'rejection_reason': rejection_reason or ('no_signal' if raw_signal == 'HOLD' else None),
            'macro_trend': macro_trend,
            'ml_prob': ml_prob,
            'ml_raw_prob': ml_raw_prob,
            'ml_confidence': ml_confidence,
            'ml_is_reliable': ml_is_reliable,
            'ml_regime_reliable': ml_regime_reliable,
            'ml_regime_samples': ml_result.get('regime_samples', 0),
            'ml_calibration_strength': ml_result.get('calibration_strength', 0.0),
            'atr': atr,
            'signal_quality': signal_quality,
            'vol_ratio': vol_ratio,
            'memory_penalty': memory_context.get('penalty', 0.0),
            'memory_matches': memory_context.get('matches', 0),
            'regime': regime,
            'regime_snapshot': regime_snapshot,
            # A HOLD produced without an original directional setup has no
            # meaningful EV.  Do not expose calculate_expected_value()'s
            # invalid sentinel (-1.0) as a fake -100% opportunity.
            'expected_value': expected_value if raw_signal in {'BUY', 'SELL'} else None,
            'is_local_approved': is_local_approved,
            'approval_reason': approval_reason,
            'decision_policy': 'local_rules_ml_risk',
        }

class RiskManagerAgent:
    """Giám đốc Quản trị Rủi ro (Risk Manager AI): Sử dụng Q-Learning + Correlation Filter + Dynamic Sizing."""
    def __init__(self):
        self.MAX_SAME_SIDE = 2
        self.MAX_PER_CORR_GROUP = 2
        self._history_lock = threading.Lock()
        try:
            from dqn_agent import DQNAgent
            self.dqn = DQNAgent(state_dim=9, action_dim=3)
            self.dqn_lock = threading.Lock()
        except ImportError:
            logging.warning("Không tìm thấy dqn_agent.py. Bot sẽ không dùng DQN.")
            self.dqn = None
            self.dqn_lock = None
        self.consecutive_wins = 0
        self.consecutive_losses = 0
        self.streak_date = None
        self.trade_history_file = 'trade_history.json'
        self._load_trade_history()
        
        # CORRELATION GROUPS: Nhóm coin tương quan cao
        self.correlation_groups = {
            'BTC_GROUP': ['BTC/USDT', 'ETH/USDT', 'BNB/USDT'],  # Tương quan cao
            'ALT_GROUP': ['SOL/USDT', 'ADA/USDT', 'XRP/USDT'],  # Altcoin tương quan
            'MEME_GROUP': ['DOGE/USDT', 'PEPE/USDT'],            # Meme coin
        }
        # API Caching
        self.api_cache = {}
        self.CACHE_TTL = 60
        self.hold_tracker = DeferredHoldTracker()
        self.correlation_return_cache = {}
        self.correlation_cache_lock = threading.RLock()
        self.CORRELATION_CACHE_TTL = 300
        self.CORRELATION_THRESHOLD = 0.82
        
    def _load_trade_history(self):
        should_persist = False
        try:
            if os.path.exists(self.trade_history_file):
                with open(self.trade_history_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        today = time.strftime('%Y-%m-%d')
                        history_date = data.get('streak_date')
                        if not isinstance(history_date, str) or len(history_date) != 10:
                            # Older files did not persist the streak date. Their
                            # mtime is the safest available indication of age.
                            history_date = time.strftime(
                                '%Y-%m-%d',
                                time.localtime(os.path.getmtime(self.trade_history_file)),
                            )
                        self.streak_date = today
                        if history_date == today:
                            self.consecutive_wins = max(
                                0, int(_finite_number(data.get('consecutive_wins')))
                            )
                            self.consecutive_losses = max(
                                0, int(_finite_number(data.get('consecutive_losses')))
                            )
                        else:
                            # Reset only the adaptive streak; trade history and
                            # daily loss/drawdown guards remain intact.
                            self.consecutive_wins = 0
                            self.consecutive_losses = 0
                            should_persist = True
                        if data.get('streak_date') != self.streak_date:
                            should_persist = True
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as e:
            logging.error(f"Lỗi đọc trade history: {e}")
        if should_persist:
            self._save_trade_history()

    def reset_streak_if_new_day(self, current_date=None):
        """Reset only the adaptive win/loss streak when the local day changes."""
        current_date = current_date or time.strftime('%Y-%m-%d')
        if self.streak_date == current_date:
            return False
        with self._history_lock:
            self.streak_date = current_date
            self.consecutive_wins = 0
            self.consecutive_losses = 0
        self._save_trade_history()
        logging.info("[RISK GUARD] Daily win/loss streak reset for %s.", current_date)
        return True

    def _save_trade_history(self):
        temp_path = None
        try:
            with self._history_lock:
                fd, temp_path = tempfile.mkstemp(
                    dir=os.path.dirname(os.path.abspath(self.trade_history_file)),
                    prefix='.trade-history-',
                    suffix='.json.tmp',
                )
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    json.dump({
                        'consecutive_wins': self.consecutive_wins,
                        'consecutive_losses': self.consecutive_losses,
                        'streak_date': self.streak_date or time.strftime('%Y-%m-%d'),
                    }, f, allow_nan=False)
                os.replace(temp_path, self.trade_history_file)
        except (OSError, TypeError, ValueError) as e:
            logging.error(f"Lỗi lưu trade history: {e}")
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
    
    def record_trade_result(self, is_win):
        """Ghi nhận kết quả lệnh để điều chỉnh risk sizing."""
        if is_win:
            self.consecutive_wins += 1
            self.consecutive_losses = 0
        else:
            self.consecutive_losses += 1
            self.consecutive_wins = 0
        self._save_trade_history()
        
    def get_dqn_state(
        self,
        sentiment_score,
        macro_trend,
        rsi_value,
        active_positions_count,
        ml_prob=0.5,
        ml_confidence=0.0,
        regime='UNKNOWN',
        memory_penalty=0.0,
    ):
        mt = 1.0 if macro_trend == 'UPTREND' else (-1.0 if macro_trend == 'DOWNTREND' else 0.0)
        sentiment = min(100.0, max(0.0, _finite_number(sentiment_score, 50.0))) / 100.0
        rsi = min(100.0, max(0.0, _finite_number(rsi_value, 50.0))) / 100.0
        active_count = max(0.0, _finite_number(active_positions_count)) / 5.0
        regime_code = {
            'TRENDING': 1.0,
            'MEAN_REVERTING': -1.0,
            'HIGH_VOLATILITY': 0.5,
        }.get(str(regime).upper(), 0.0)
        return [
            sentiment,
            mt,
            rsi,
            active_count,
            min(self.consecutive_wins / 5.0, 1.0),
            min(1.0, max(0.0, _finite_number(ml_prob, 0.5))),
            min(1.0, max(0.0, _finite_number(ml_confidence))),
            min(0.25, max(0.0, _finite_number(memory_penalty))),
            regime_code,
        ]
        
    def update_dqn_reward(self, state, action_str, reward, next_state=None):
        if not self.dqn or not self.dqn_lock:
            return
        action_idx = {'HOLD': 0, 'BUY': 1, 'SELL': 2}.get(str(action_str).upper())
        reward = _finite_number(reward, math.nan)
        if action_idx is None or not math.isfinite(reward):
            return
        reward = max(-5.0, min(5.0, reward))
        next_state = state if next_state is None else next_state
        # Terminal state cho trade này
        with self.dqn_lock:
            if self.dqn.remember(state, action_idx, reward, next_state, done=True):
                self.dqn.train()

    def process_deferred_holds(self, symbol, df, next_state):
        """Feed matured shadow outcomes into the durable DQN replay.

        The executed action was HOLD, so that reward remains the primary
        learning target.  The opposite reward is also a counterfactual label
        for the filtered BUY/SELL idea.  It accelerates directional learning
        without creating a position or contaminating Paper performance.
        """
        if not self.dqn:
            return 0
        resolved = self.hold_tracker.evaluate(symbol, df, next_state)
        for outcome in resolved:
            hold_reward = _finite_number(outcome.get('reward'), math.nan)
            self.update_dqn_reward(
                outcome['state'],
                'HOLD',
                hold_reward,
                outcome['next_state'],
            )
            proposed_action = str(outcome.get('proposed_action', '')).upper()
            if proposed_action in {'BUY', 'SELL'} and math.isfinite(hold_reward):
                self.update_dqn_reward(
                    outcome['state'],
                    proposed_action,
                    max(-5.0, min(5.0, -hold_reward)),
                    outcome['next_state'],
                )
        if resolved:
            logging.info(
                "[DQN HOLD] Resolved %d deferred decisions for %s.",
                len(resolved),
                symbol,
            )
        return len(resolved)

    def record_deferred_hold(self, symbol, df, proposed_action, state, reason=''):
        """Remember an actionable idea that a safety layer chose to skip."""
        if not self.dqn:
            return False
        return self.hold_tracker.record(symbol, df, proposed_action, state, reason)
    
    def _get_correlation_group(self, symbol):
        """Tìm nhóm tương quan của 1 symbol."""
        for group_name, symbols in self.correlation_groups.items():
            if symbol in symbols:
                return group_name
        return None
    
    def run_monte_carlo_simulation(self, win_rate, current_kelly, trials=1000, trades=50):
        """
        Monte Carlo Simulation: Mô phỏng 1000 kịch bản tương lai (mỗi kịch bản 50 lệnh).
        Tính xác suất cháy > 50% tài khoản. Nếu rủi ro cao, giảm size.
        """
        import random
        win_rate = min(1.0, max(0.0, _finite_number(win_rate, 0.5)))
        current_kelly = max(0.0, _finite_number(current_kelly))
        ruin_count = 0
        for _ in range(trials):
            capital = 1.0
            for _ in range(trades):
                if random.random() < win_rate:
                    capital += current_kelly * 1.5  # Giả sử Risk:Reward = 1:1.5
                else:
                    capital -= current_kelly
                if capital < 0.5:  # Cháy 50% vốn
                    ruin_count += 1
                    break
        ruin_prob = ruin_count / trials
        return ruin_prob
    
    def _count_same_group_positions(self, symbol, signal, active_positions):
        """Đếm số lệnh cùng nhóm tương quan cùng chiều."""
        group = self._get_correlation_group(symbol)
        if not group:
            return 0
        
        group_symbols = self.correlation_groups[group]
        count = 0
        for pos_key, pos in active_positions.items():
            if not isinstance(pos, dict):
                continue
            # pos_key format: "BTC/USDT_SPOT" hoặc "ETH/USDT_FUTURE"
            # Tách symbol ra bằng cách lấy phần trước "_SPOT" hoặc "_FUTURE"
            pos_parts = pos_key.rsplit('_', 1)  # Tách từ phải: ['BTC/USDT', 'SPOT']
            if len(pos_parts) < 2:
                continue
            pos_symbol = pos_parts[0]  # 'BTC/USDT'
            
            expected_type = 'LONG' if signal == 'BUY' else 'SHORT'
            if pos_symbol in group_symbols and str(pos.get('type', '')).upper() == expected_type:
                count += 1
        return count

    @staticmethod
    def _pearson_correlation(left, right):
        size = min(len(left), len(right))
        if size < 20:
            return 0.0
        left = left[-size:]
        right = right[-size:]
        left_mean = sum(left) / size
        right_mean = sum(right) / size
        numerator = sum(
            (left_value - left_mean) * (right_value - right_mean)
            for left_value, right_value in zip(left, right)
        )
        left_variance = sum((value - left_mean) ** 2 for value in left)
        right_variance = sum((value - right_mean) ** 2 for value in right)
        denominator = math.sqrt(left_variance * right_variance)
        if denominator <= 0:
            return 0.0
        return max(-1.0, min(1.0, numerator / denominator))

    def _get_cached_hourly_returns(self, exchange, symbol):
        cache_key = (id(exchange), str(symbol))
        now = time.time()
        with self.correlation_cache_lock:
            cached = self.correlation_return_cache.get(cache_key)
            if cached and now - cached['time'] < self.CORRELATION_CACHE_TTL:
                return cached['data']
        try:
            exchange_symbol = _exchange_market_symbol(exchange, symbol)
            if not exchange_symbol:
                return []
            bars = exchange.fetch_ohlcv(exchange_symbol, '1h', limit=96)
            closes = []
            for bar in bars or []:
                try:
                    close = float(bar[4])
                except (IndexError, TypeError, ValueError):
                    continue
                if math.isfinite(close) and close > 0:
                    closes.append(close)
            returns = [
                (current - previous) / previous
                for previous, current in zip(closes, closes[1:])
                if previous > 0
            ]
        except Exception as exc:
            logging.debug("Could not load correlation history for %s: %s", symbol, exc)
            returns = []
        with self.correlation_cache_lock:
            self.correlation_return_cache[cache_key] = {
                'data': returns,
                'time': now,
            }
        return returns

    def get_dynamic_correlation_penalty(self, exchange, symbol, signal, active_positions):
        """Measure live return correlation and return a size-only penalty."""
        expected_type = 'LONG' if signal == 'BUY' else 'SHORT'
        candidate_returns = self._get_cached_hourly_returns(exchange, symbol)
        if len(candidate_returns) < 20:
            return 0.0, 0.0, None
        strongest_correlation = 0.0
        strongest_symbol = None
        checked_symbols = set()
        for pos_key, position in active_positions.items():
            if not isinstance(position, dict):
                continue
            if str(position.get('type', '')).upper() != expected_type:
                continue
            parts = str(pos_key).rsplit('_', 1)
            if len(parts) != 2:
                continue
            position_symbol = parts[0]
            if position_symbol in checked_symbols:
                continue
            checked_symbols.add(position_symbol)
            position_returns = self._get_cached_hourly_returns(
                exchange, position_symbol
            )
            correlation = self._pearson_correlation(
                candidate_returns, position_returns
            )
            if correlation > strongest_correlation:
                strongest_correlation = correlation
                strongest_symbol = position_symbol
        if strongest_correlation < self.CORRELATION_THRESHOLD:
            return 0.0, strongest_correlation, strongest_symbol
        severity = (
            (strongest_correlation - self.CORRELATION_THRESHOLD)
            / (1.0 - self.CORRELATION_THRESHOLD)
        )
        penalty = min(0.25, 0.10 + max(0.0, severity) * 0.15)
        return penalty, strongest_correlation, strongest_symbol

    def entry_limit_reason(self, symbol, signal, active_positions):
        """Check deterministic position limits without calling external services."""
        if signal not in {'BUY', 'SELL'}:
            return "Unsupported entry signal."
        valid_positions = [p for p in active_positions.values() if isinstance(p, dict)]
        long_count = sum(1 for position in valid_positions if str(position.get('type', '')).upper() == 'LONG')
        short_count = sum(1 for position in valid_positions if str(position.get('type', '')).upper() == 'SHORT')
        if signal == 'BUY' and long_count >= self.MAX_SAME_SIDE:
            return "Too many LONG positions."
        if signal == 'SELL' and short_count >= self.MAX_SAME_SIDE:
            return "Too many SHORT positions."

        corr_group = self._get_correlation_group(symbol)
        same_group_count = self._count_same_group_positions(symbol, signal, active_positions)
        if corr_group and same_group_count >= self.MAX_PER_CORR_GROUP:
            return f"Too many same-direction positions in {corr_group}."
        return None
        
    def assess_risk(
        self,
        exchange,
        symbol,
        signal,
        ml_prob,
        sentiment_score,
        is_extreme_fud,
        active_positions,
        macro_trend='UNKNOWN',
        rsi_value=50,
        regime='UNKNOWN',
        memory_penalty=0.0,
        ml_confidence=0.0,
        expected_value=None,
    ):
        ml_prob = min(1.0, max(0.0, _finite_number(ml_prob, 0.5)))
        sentiment_score = min(100.0, max(0.0, _finite_number(sentiment_score, 50.0)))
        rsi_value = min(100.0, max(0.0, _finite_number(rsi_value, 50.0)))
        if is_extreme_fud:
            return False, 0, "🚨 VETO: Thị trường đang hoảng loạn cực độ hoặc có tin xấu (Hack/Crash). Dừng mọi giao dịch."

        if isinstance(expected_value, dict):
            ev = _finite_number(expected_value.get('net_ev_pct'), -1.0)
            minimum_ev = max(
                ENTRY_MIN_EXPECTED_VALUE_PCT,
                _finite_number(expected_value.get('minimum_ev_pct'), ENTRY_MIN_EXPECTED_VALUE_PCT),
            )
            if not expected_value.get('valid') or ev < minimum_ev:
                return False, 0, (
                    f"EXPECTED_VALUE_VETO: lợi thế ròng {ev:.2%} thấp hơn ngưỡng {minimum_ev:.2%} "
                    f"sau phí/trượt giá."
                )
            
        # 1. Tư duy bầy đàn: Đếm số lệnh
        valid_positions = [p for p in active_positions.values() if isinstance(p, dict)]
        long_count = sum(1 for p in valid_positions if str(p.get('type', '')).upper() == 'LONG')
        short_count = sum(1 for p in valid_positions if str(p.get('type', '')).upper() == 'SHORT')
        
        if signal == 'BUY' and long_count >= self.MAX_SAME_SIDE:
            return False, 0, "Quá nhiều lệnh LONG. Tạm dừng để né bão."
        if signal == 'SELL' and short_count >= self.MAX_SAME_SIDE:
            return False, 0, "Quá nhiều lệnh SHORT. Tạm dừng để né bão."
        
        # 1.5 CORRELATION FILTER: dùng rsplit nhất quán với _count_same_group_positions
        corr_group = self._get_correlation_group(symbol)
        same_group_count = self._count_same_group_positions(symbol, signal, active_positions)
        if corr_group and same_group_count >= self.MAX_PER_CORR_GROUP:
            return False, 0, f"Too many same-direction positions in {corr_group}."
        # 2. Cảm xúc thị trường
        if signal == 'BUY' and sentiment_score < 25:
            return False, 0, "Thị trường đang quá hoảng loạn."
        if signal == 'SELL' and sentiment_score > 75:
            return False, 0, "Thị trường đang quá hưng phấn."
            
        exchange_symbol = _exchange_market_symbol(exchange, symbol)
        if not exchange_symbol:
            return False, 0, f"Unsupported exchange market for {symbol}."

        try:
            now = time.time()
            cache_key_fr = f"funding_rate_{symbol}"
            if cache_key_fr in self.api_cache and now - self.api_cache[cache_key_fr]['time'] < self.CACHE_TTL:
                funding_rate = self.api_cache[cache_key_fr]['data']
            else:
                exchange_has = getattr(exchange, 'has', {})
                if not isinstance(exchange_has, dict) or not exchange_has.get('fetchFundingRate'):
                    if not PAPER_TRADING:
                        return False, 0, "LIVE_RISK_DATA_UNAVAILABLE: funding rate endpoint."
                    funding_rate = 0
                else:
                    funding_info = exchange.fetch_funding_rate(exchange_symbol)
                    funding_rate = float(funding_info.get('fundingRate', 0) or 0)
                self.api_cache[cache_key_fr] = {'data': funding_rate, 'time': now}
                
            if signal == 'BUY' and funding_rate > 0.001:  # Funding rate > 0.1% (Extreme Longs)
                return False, 0, "Funding Rate quá cao (>0.1%). Đám đông đang fomo LONG, rủi ro bị DUMP."
            elif signal == 'SELL' and funding_rate < -0.001:
                return False, 0, "Funding Rate quá âm (<-0.1%). Đám đông đang fomo SHORT, rủi ro bị PUMP."
        except Exception as e:
            logging.debug(f"Không lấy được funding rate cho {symbol}: {e}")
            if not PAPER_TRADING:
                return False, 0, "LIVE_RISK_DATA_UNAVAILABLE: funding rate response."
            
        # 4. Rada Cá Mập (Whale Tracking - Book & Trades)
        try:
            cache_key_tr = f"trades_{symbol}"
            now = time.time()
            if cache_key_tr in self.api_cache and now - self.api_cache[cache_key_tr]['time'] < self.CACHE_TTL:
                recent_trades = self.api_cache[cache_key_tr]['data']
            else:
                exchange_has = getattr(exchange, 'has', {})
                if not isinstance(exchange_has, dict) or not exchange_has.get('fetchTrades'):
                    if not PAPER_TRADING:
                        return False, 0, "LIVE_RISK_DATA_UNAVAILABLE: recent trades endpoint."
                recent_trades = exchange.fetch_trades(exchange_symbol, limit=20)
                self.api_cache[cache_key_tr] = {'data': recent_trades, 'time': now}
                
            def trade_notional(trade):
                if not isinstance(trade, dict):
                    return 0.0
                return max(0.0, _finite_number(trade.get('amount')) * _finite_number(trade.get('price')))

            massive_buy = sum(
                trade_notional(trade)
                for trade in recent_trades
                if isinstance(trade, dict) and trade.get('side') == 'buy'
            )
            massive_sell = sum(
                trade_notional(trade)
                for trade in recent_trades
                if isinstance(trade, dict) and trade.get('side') == 'sell'
            )
            
            if signal == 'BUY' and massive_sell > massive_buy * 10:
                return False, 0, "Phát hiện Cá Mập XẢ HÀNG (Dòng tiền thực)."
            if signal == 'SELL' and massive_buy > massive_sell * 10:
                return False, 0, "Phát hiện Cá Mập GOM HÀNG (Dòng tiền thực)."
        except Exception as e:
            logging.debug(f"⚠️ Không quét được dòng tiền {symbol}: {e}")
            if not PAPER_TRADING:
                return False, 0, "LIVE_RISK_DATA_UNAVAILABLE: recent trades response."
        
        # 4.5 Quét Order Book (Whale Walls)
        try:
            cache_key_ob = f"ob_wall_{symbol}"
            now = time.time()
            if cache_key_ob in self.api_cache and now - self.api_cache[cache_key_ob]['time'] < self.CACHE_TTL:
                whale_wall_status = self.api_cache[cache_key_ob]['data']
            else:
                exchange_has = getattr(exchange, 'has', {})
                if not isinstance(exchange_has, dict) or not exchange_has.get('fetchOrderBook'):
                    if not PAPER_TRADING:
                        return False, 0, "LIVE_RISK_DATA_UNAVAILABLE: order book endpoint."
                whale_wall_status = strategy.check_whale_walls(exchange, exchange_symbol)
                self.api_cache[cache_key_ob] = {'data': whale_wall_status, 'time': now}
                
            if signal == 'BUY' and whale_wall_status == 'WHALE_SELL':
                return False, 0, "Phát hiện tường BÁN khổng lồ trong sổ lệnh."
            if signal == 'SELL' and whale_wall_status == 'WHALE_BUY':
                return False, 0, "Phát hiện tường MUA khổng lồ trong sổ lệnh."
        except Exception as e:
            logging.debug(f"⚠️ Không quét được Order Book {symbol}: {e}")
            if not PAPER_TRADING:
                return False, 0, "LIVE_RISK_DATA_UNAVAILABLE: order book response."
        
        # 5. Mắt thần On-chain (Whale Tracker)
        whale_status, network_activity = get_whale_movements()
        if "HIGH_ACTIVITY" in network_activity:
            logging.info(f"🐋 [On-chain] Mạng lưới đang quá tải (Phí cao). Nhưng vẫn tiếp tục Scalping.")
            
        if signal == 'BUY' and whale_status == 'WHALE_SELL':
            logging.info(f"🐋 [On-chain] Cá mập đang XẢ HÀNG trên Blockchain, nhưng vẫn thử bắt đáy nhanh (Scalp).")
        if signal == 'SELL' and whale_status == 'WHALE_BUY':
            logging.info(f"🐋 [On-chain] Cá mập đang GOM HÀNG trên Blockchain, nhưng vẫn thử Short ngắn hạn (Scalp).")
        # 6. Deep Reinforcement Learning (DQN) Neural Network
        # Bước 1.1: Tham khảo não bộ DQN
        memory_penalty = min(0.25, max(0.0, _finite_number(memory_penalty)))
        state = self.get_dqn_state(
            sentiment_score,
            macro_trend,
            rsi_value,
            len(active_positions),
            ml_prob,
            ml_confidence,
            regime,
            memory_penalty,
        )
        dqn_is_ready = bool(
            self.dqn
            and self.dqn_lock
            and getattr(self.dqn, 'is_ready_for_inference', lambda: False)()
        )
        if dqn_is_ready:
            try:
                with self.dqn_lock:
                    q_values = self.dqn.get_action_q_values(state)
            except Exception as exc:
                logging.warning("DQN inference failed; ignoring its score for this decision: %s", exc)
                q_values = [0, 0, 0]
        else:
            q_values = [0, 0, 0]
        action_idx = 1 if signal == 'BUY' else 2
        q_score = _finite_number(q_values[action_idx])
            
        if q_score < -2.0:
            logging.info(
                "[DQN ADVISORY] %s %s has a weak historical state (Q-score %.2f); reducing size only.",
                symbol,
                signal,
                q_score,
            )
            
        # 7. Công thức Kelly nâng cao + Dynamic Risk Sizing + Monte Carlo
        win_prob = ml_prob if signal == 'BUY' else (1 - ml_prob)
        # DQN is advisory: it may only reduce size for an unfavorable learned
        # state. Positive Q-values never make a trade larger or bypass a rule.
        q_bonus = min(max(q_score / 10.0, -0.2), 0.0)
        kelly_factor = min(max((win_prob - 0.5) * 2 + q_bonus, 0.1), 1.5)
        
        if self.consecutive_losses >= 3:
            kelly_factor *= 0.5
        elif self.consecutive_losses >= 2:
            kelly_factor *= 0.7
        elif self.consecutive_wins >= 3:
            kelly_factor = min(kelly_factor * 1.2, 1.5)

        if str(regime).upper() == 'HIGH_VOLATILITY':
            kelly_factor *= 0.5
        elif str(regime).upper() == 'TRANSITIONAL':
            kelly_factor *= 0.75

        if memory_penalty > 0:
            kelly_factor *= 1.0 - memory_penalty
            logging.info(
                "[MEMORY ADVISORY] %s %s has similar loss contexts; sizing reduced by %.0f%%.",
                symbol,
                signal,
                memory_penalty * 100,
            )

        correlation_penalty = 0.0
        strongest_correlation = 0.0
        correlated_symbol = None
        if valid_positions:
            (
                correlation_penalty,
                strongest_correlation,
                correlated_symbol,
            ) = self.get_dynamic_correlation_penalty(
                exchange, symbol, signal, active_positions
            )
        if correlation_penalty > 0:
            kelly_factor *= 1.0 - correlation_penalty
            logging.info(
                "[PORTFOLIO CORRELATION] %s tracks %s at %.2f; sizing reduced by %.0f%%.",
                symbol,
                correlated_symbol,
                strongest_correlation,
                correlation_penalty * 100,
            )
            
        # MONTE CARLO CHECK
        # MED-03 FIX: Dùng RISK_PER_TRADE_PCT thực thay vì hardcode 2%
        actual_risk_per_trade = RISK_PER_TRADE_PCT * kelly_factor
        ruin_prob = self.run_monte_carlo_simulation(win_prob, actual_risk_per_trade)
        if ruin_prob > 0.05: # Nếu xác suất cháy > 5%
            kelly_factor *= 0.5
            logging.info(f"⚠️ [MONTE CARLO] Xác suất cháy tài khoản: {ruin_prob*100:.1f}%. Giảm 50% Size.")
        
        return True, kelly_factor, (
            f"An toàn (regime: {regime}, DQN advisory: {q_score:.2f}, memory: -{memory_penalty:.0%}, "
            f"correlation: -{correlation_penalty:.0%}, Kelly: {kelly_factor:.2f})."
        )

class ExecutionerAgent:
    """Sát thủ Khớp lệnh (Execution AI): Chẻ nhỏ lệnh (TWAP) tàng hình."""
    def __init__(self):
        pass
        
    def execute_twap_order(self, exchange, symbol, side, amount, market_type, chunks=3, reduce_only=False):
        """Chia nhỏ 1 lệnh lớn thành 3 lệnh nhỏ rải ra cách nhau vài giây để không bị phát hiện.
        
        Args:
            reduce_only (bool): Nếu True, chỉ đóng position (không mở mới). Bắt buộc khi đóng Future position.
        """
        execution_started = time.perf_counter()
        try:
            result = self._execute_twap_order_safe(
                exchange, symbol, side, amount, market_type, chunks, reduce_only
            )
        except Exception:
            self._record_order_metrics(
                'error', market_type, reduce_only, symbol, execution_started
            )
            raise
        submitted = _finite_number(getattr(result, 'submitted_amount', 0.0))
        if result.complete:
            outcome = 'complete'
        elif submitted > 0:
            outcome = 'partial'
        else:
            outcome = 'rejected'
        self._record_order_metrics(
            outcome, market_type, reduce_only, symbol, execution_started
        )
        return result

    @staticmethod
    def _record_order_metrics(outcome, market_type, reduce_only, symbol, execution_started):
        """Observability must never change or obscure an exchange outcome."""
        try:
            runtime_metrics.record_execution(outcome, market_type, reduce_only)
            runtime_metrics.record_latency(
                'order', (time.perf_counter() - execution_started) * 1000,
                symbol=symbol, status=outcome,
            )
        except Exception as exc:
            logging.warning("Could not record order metrics for %s: %s", symbol, exc)

    def _execute_twap_order_safe(
        self, exchange, symbol, side, amount, market_type, chunks, reduce_only
    ):
        try:
            amount = float(amount)
        except (TypeError, ValueError):
            return OrderExecutionResult(0.0, error="Order amount must be numeric")
        if not math.isfinite(amount) or amount <= 0:
            return OrderExecutionResult(amount, error="Order amount must be positive")

        market_type = str(market_type).lower()
        exchange_symbol = resolve_exchange_symbol(exchange, symbol)
        if not exchange_symbol:
            return OrderExecutionResult(amount, error=f"No active exchange market for {symbol}")

        try:
            chunks = max(1, int(chunks))
        except (TypeError, ValueError):
            return OrderExecutionResult(amount, error="TWAP chunk count must be a whole number")
        chunk_amount = amount / chunks
        try:
            if getattr(exchange, 'markets', None) and exchange_symbol in exchange.markets:
                chunk_amount = float(exchange.amount_to_precision(exchange_symbol, chunk_amount))
        except Exception as exc:
            logging.warning(f"Could not normalize TWAP amount for {symbol}: {exc}")

        if chunk_amount <= 0:
            return OrderExecutionResult(amount, error="Order amount rounded to zero")

        requested_amount = chunk_amount * chunks

        has_credentials = _has_exchange_credentials(exchange)
        if not PAPER_TRADING and not LIVE_TRADING_ACKNOWLEDGED:
            return OrderExecutionResult(
                requested_amount,
                error="Live trading requires an explicit LIVE_TRADING_ACK acknowledgement",
            )
        if not has_credentials and not PAPER_TRADING:
            return OrderExecutionResult(
                requested_amount,
                error="Live trading requires configured exchange API credentials",
            )

        submitted_amount = 0.0
        filled_notional = 0.0
        has_complete_price_data = True
        for index in range(chunks):
            try:
                if has_credentials:
                    if market_type == 'spot':
                        order = exchange.create_market_order(exchange_symbol, side, chunk_amount)
                    else:
                        params = {'positionSide': 'BOTH'}
                        if reduce_only:
                            params['reduceOnly'] = True
                        order = exchange.create_market_order(exchange_symbol, side, chunk_amount, params=params)
                    chunk_result = OrderExecutionResult.from_exchange_order(chunk_amount, order)
                else:
                    chunk_result = OrderExecutionResult(chunk_amount, chunk_amount, complete=True)

                submitted_amount += chunk_result.submitted_amount
                if chunk_result.submitted_amount > 0:
                    if chunk_result.average_price and math.isfinite(chunk_result.average_price):
                        filled_notional += chunk_result.submitted_amount * chunk_result.average_price
                    else:
                        has_complete_price_data = False
                logging.info(
                    f"[TWAP {index + 1}/{chunks}] Submitted {side.upper()} "
                    f"{chunk_result.submitted_amount:.8f}/{chunk_amount:.8f} {symbol}"
                )
                if not chunk_result.complete:
                    return OrderExecutionResult(
                        requested_amount,
                        submitted_amount,
                        False,
                        chunk_result.error,
                        (
                            filled_notional / submitted_amount
                            if submitted_amount > 0 and has_complete_price_data
                            else None
                        ),
                    )
                if index < chunks - 1:
                    time.sleep(2)
            except Exception as exc:
                logging.error(
                    f"TWAP failed at chunk {index + 1}/{chunks} for {symbol}: {exc}; "
                    f"submitted={submitted_amount:.8f}"
                )
                return OrderExecutionResult(requested_amount, submitted_amount, False, str(exc))

        tolerance = max(1e-12, requested_amount * 1e-8)
        return OrderExecutionResult(
            requested_amount,
            submitted_amount,
            submitted_amount >= requested_amount - tolerance,
            None if submitted_amount >= requested_amount - tolerance else "TWAP filled less than requested amount",
            (
                filled_notional / submitted_amount
                if submitted_amount > 0 and has_complete_price_data
                else None
            ),
        )


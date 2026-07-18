import os
import json
import time
import logging
import threading
import math
import os
import tempfile
from dataclasses import dataclass
import strategy
from config import (  # MED-03 FIX: import để dùng trong Monte Carlo
    LIVE_TRADING_ACKNOWLEDGED,
    PAPER_TRADING,
    RISK_PER_TRADE_PCT,
    to_binance_usdm_symbol,
)
from ml_model import predict_next_candle
from whale_tracker import get_whale_movements


def _finite_number(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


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
    if default_type in {"future", "futures", "swap"}:
        return to_binance_usdm_symbol(symbol)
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
        
    def analyze(self, symbol, df, df_htf, current_rsi_thresh):
        # Kiểm tra vĩ mô chuẩn xác trên khung HTF (1H/4H) thay vì LTF
        macro_trend = strategy.check_macro_trend(df_htf.copy()) if df_htf is not None else strategy.check_macro_trend(df.copy())
        
        # Dự đoán Machine Learning (trả về dict với prob, confidence, accuracy)
        ml_result = predict_next_candle(symbol, df)
        ml_prob = ml_result['prob']
        ml_confidence = ml_result.get('confidence', 0.5)
        ml_is_reliable = ml_result.get('is_reliable', True)
        
        # Phân tích kỹ thuật (TA) trên khung LTF (hiện tại)
        result = strategy.check_buy_sell_signals(df, rsi_thresh=current_rsi_thresh)
        signal = result['signal']
        atr = result['atr']
        signal_quality = result.get('quality', 'LOW')
        vol_ratio = result.get('vol_ratio', 1.0)
        
        # MACRO TREND FILTER: Chặn vào lệnh ngược xu hướng lớn (MTF)
        if signal == 'BUY' and macro_trend == 'DOWNTREND':
            logging.info(f"📉 [MTF FILTER] Hủy BUY {symbol}: Khung 1H đang DOWNTREND")
            signal = 'HOLD'
        elif signal == 'SELL' and macro_trend == 'UPTREND':
            logging.info(f"📈 [MTF FILTER] Hủy SELL {symbol}: Khung 1H đang UPTREND")
            signal = 'HOLD'
        
        # ML CONFIDENCE FILTER (ML GATING)
        # Nếu ML dự đoán xác suất ngược lại với lệnh, chặn lệnh ngay lập tức!
        # Điều này bảo vệ bot khỏi các lệnh rác và giúp bot khôn hơn theo thời gian (vì ML liên tục tự học).
        if signal == 'BUY' and ml_prob < 0.55:
            logging.info(f"🧠 [ML GATING] Hủy BUY {symbol}: ML dự đoán khả năng tăng chỉ {ml_prob*100:.1f}%")
            signal = 'HOLD'
        elif signal == 'SELL' and ml_prob > 0.45:
            logging.info(f"🧠 [ML GATING] Hủy SELL {symbol}: ML dự đoán khả năng giảm quá thấp (Tăng {ml_prob*100:.1f}%)")
            signal = 'HOLD'
            
        if signal != 'HOLD' and not ml_is_reliable:
            logging.info(f"⚠️ [ML WARNING] ML accuracy thấp, nhưng ML vẫn đồng thuận đánh lệnh {symbol}.")
            signal = 'HOLD'

        # Final approval is deterministic: no external AI provider can block or
        # approve an order. The same local evidence remains auditable in logs.
        is_local_approved = False
        approval_reason = "Chưa có tín hiệu vào lệnh."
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
                approval_reason = f"Cổng cục bộ từ chối: {approval_reason}"

        return {
            'signal': signal,
            'macro_trend': macro_trend,
            'ml_prob': ml_prob,
            'ml_confidence': ml_confidence,
            'ml_is_reliable': ml_is_reliable,
            'atr': atr,
            'signal_quality': signal_quality,
            'vol_ratio': vol_ratio,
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
            self.dqn = DQNAgent(state_dim=5, action_dim=3)
            self.dqn_lock = threading.Lock()
        except ImportError:
            logging.warning("Không tìm thấy dqn_agent.py. Bot sẽ không dùng DQN.")
            self.dqn = None
            self.dqn_lock = None
        self.consecutive_wins = 0
        self.consecutive_losses = 0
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
        
    def _load_trade_history(self):
        try:
            if os.path.exists(self.trade_history_file):
                with open(self.trade_history_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        self.consecutive_wins = max(0, int(_finite_number(data.get('consecutive_wins'))))
                        self.consecutive_losses = max(0, int(_finite_number(data.get('consecutive_losses'))))
        except Exception as e:
            logging.error(f"Lỗi đọc trade history: {e}")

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
        
    def get_dqn_state(self, sentiment_score, macro_trend, rsi_value, active_positions_count):
        mt = 1.0 if macro_trend == 'UPTREND' else (-1.0 if macro_trend == 'DOWNTREND' else 0.0)
        sentiment = min(100.0, max(0.0, _finite_number(sentiment_score, 50.0))) / 100.0
        rsi = min(100.0, max(0.0, _finite_number(rsi_value, 50.0))) / 100.0
        active_count = max(0.0, _finite_number(active_positions_count)) / 5.0
        return [sentiment, mt, rsi, active_count, min(self.consecutive_wins/5.0, 1.0)]
        
    def update_dqn_reward(self, state, action_str, reward):
        if not self.dqn or not self.dqn_lock:
            return
        action_idx = {'BUY': 1, 'SELL': 2}.get(str(action_str).upper())
        if action_idx is None or not math.isfinite(_finite_number(reward, math.nan)):
            return
        # Terminal state cho trade này
        with self.dqn_lock:
            if self.dqn.remember(state, action_idx, reward, state, done=True):
                self.dqn.train()
    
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
        
    def assess_risk(self, exchange, symbol, signal, ml_prob, sentiment_score, is_extreme_fud, active_positions, macro_trend='UNKNOWN', rsi_value=50, regime='UNKNOWN'):
        ml_prob = min(1.0, max(0.0, _finite_number(ml_prob, 0.5)))
        sentiment_score = min(100.0, max(0.0, _finite_number(sentiment_score, 50.0)))
        rsi_value = min(100.0, max(0.0, _finite_number(rsi_value, 50.0)))
        if is_extreme_fud:
            return False, 0, "🚨 VETO: Thị trường đang hoảng loạn cực độ hoặc có tin xấu (Hack/Crash). Dừng mọi giao dịch."
            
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

        try:
            now = time.time()
            cache_key_fr = f"funding_rate_{symbol}"
            if cache_key_fr in self.api_cache and now - self.api_cache[cache_key_fr]['time'] < self.CACHE_TTL:
                funding_rate = self.api_cache[cache_key_fr]['data']
            else:
                if exchange.has.get('fetchFundingRate'):
                    funding_info = exchange.fetch_funding_rate(exchange_symbol)
                    funding_rate = float(funding_info.get('fundingRate', 0) or 0)
                else:
                    funding_rate = 0
                self.api_cache[cache_key_fr] = {'data': funding_rate, 'time': now}
                
            if signal == 'BUY' and funding_rate > 0.001:  # Funding rate > 0.1% (Extreme Longs)
                return False, 0, "Funding Rate quá cao (>0.1%). Đám đông đang fomo LONG, rủi ro bị DUMP."
            elif signal == 'SELL' and funding_rate < -0.001:
                return False, 0, "Funding Rate quá âm (<-0.1%). Đám đông đang fomo SHORT, rủi ro bị PUMP."
        except Exception as e:
            logging.debug(f"Không lấy được funding rate cho {symbol}: {e}")
            
        # 4. Rada Cá Mập (Whale Tracking - Book & Trades)
        try:
            cache_key_tr = f"trades_{symbol}"
            now = time.time()
            if cache_key_tr in self.api_cache and now - self.api_cache[cache_key_tr]['time'] < self.CACHE_TTL:
                recent_trades = self.api_cache[cache_key_tr]['data']
            else:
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
        
        # 4.5 Quét Order Book (Whale Walls)
        try:
            cache_key_ob = f"ob_wall_{symbol}"
            now = time.time()
            if cache_key_ob in self.api_cache and now - self.api_cache[cache_key_ob]['time'] < self.CACHE_TTL:
                whale_wall_status = self.api_cache[cache_key_ob]['data']
            else:
                whale_wall_status = strategy.check_whale_walls(exchange, exchange_symbol)
                self.api_cache[cache_key_ob] = {'data': whale_wall_status, 'time': now}
                
            if signal == 'BUY' and whale_wall_status == 'WHALE_SELL':
                return False, 0, "Phát hiện tường BÁN khổng lồ trong sổ lệnh."
            if signal == 'SELL' and whale_wall_status == 'WHALE_BUY':
                return False, 0, "Phát hiện tường MUA khổng lồ trong sổ lệnh."
        except Exception as e:
            logging.debug(f"⚠️ Không quét được Order Book {symbol}: {e}")
        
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
        state = self.get_dqn_state(sentiment_score, macro_trend, rsi_value, len(active_positions))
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
            
        # MONTE CARLO CHECK
        # MED-03 FIX: Dùng RISK_PER_TRADE_PCT thực thay vì hardcode 2%
        actual_risk_per_trade = RISK_PER_TRADE_PCT * kelly_factor
        ruin_prob = self.run_monte_carlo_simulation(win_prob, actual_risk_per_trade)
        if ruin_prob > 0.05: # Nếu xác suất cháy > 5%
            kelly_factor *= 0.5
            logging.info(f"⚠️ [MONTE CARLO] Xác suất cháy tài khoản: {ruin_prob*100:.1f}%. Giảm 50% Size.")
        
        return True, kelly_factor, f"An toàn (DQN advisory: {q_score:.2f}, Kelly: {kelly_factor:.2f})."

class ExecutionerAgent:
    """Sát thủ Khớp lệnh (Execution AI): Chẻ nhỏ lệnh (TWAP) tàng hình."""
    def __init__(self):
        pass
        
    def execute_twap_order(self, exchange, symbol, side, amount, market_type, chunks=3, reduce_only=False):
        """Chia nhỏ 1 lệnh lớn thành 3 lệnh nhỏ rải ra cách nhau vài giây để không bị phát hiện.
        
        Args:
            reduce_only (bool): Nếu True, chỉ đóng position (không mở mới). Bắt buộc khi đóng Future position.
        """
        return self._execute_twap_order_safe(
            exchange, symbol, side, amount, market_type, chunks, reduce_only
        )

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
        exchange_symbol = to_binance_usdm_symbol(symbol) if market_type == 'future' else symbol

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


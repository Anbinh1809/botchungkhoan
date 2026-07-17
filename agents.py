import os
import json
import time
import logging
import threading
import strategy
from config import RISK_PER_TRADE_PCT  # MED-03 FIX: import để dùng trong Monte Carlo
from ml_model import predict_next_candle
from sentiment import analyze_chart_with_groq
from whale_tracker import get_whale_movements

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

        # Đánh giá Groq (chỉ khi vượt qua lớp giáp ML Gating)
        is_groq_approved = False
        groq_reason = "Không có API Key"
        if signal != 'HOLD':
            prob_to_pass = ml_prob if signal == 'BUY' else (1 - ml_prob)
            is_groq_approved, groq_reason = analyze_chart_with_groq(symbol, df, prob_to_pass, signal_type=signal)
            if not is_groq_approved:
                signal = 'HOLD'
                groq_reason = f"GROQ VETO: {groq_reason}"

        return {
            'signal': signal,
            'macro_trend': macro_trend,
            'ml_prob': ml_prob,
            'ml_confidence': ml_confidence,
            'ml_is_reliable': ml_is_reliable,
            'atr': atr,
            'signal_quality': signal_quality,
            'vol_ratio': vol_ratio,
            'is_groq_approved': is_groq_approved,
            'groq_reason': groq_reason
        }

class RiskManagerAgent:
    """Giám đốc Quản trị Rủi ro (Risk Manager AI): Sử dụng Q-Learning + Correlation Filter + Dynamic Sizing."""
    def __init__(self):
        self.MAX_SAME_SIDE = 20  # Nới giới hạn lỪ đảo cứng, vốn là giới hạn thực tế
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
        self.MAX_PER_CORR_GROUP = 5  # Nới giới hạn nhóm tương quan — vốn tự điều tiết
        
        # API Caching
        self.api_cache = {}
        self.CACHE_TTL = 60
        
    def _load_trade_history(self):
        try:
            if os.path.exists(self.trade_history_file):
                with open(self.trade_history_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.consecutive_wins = data.get('consecutive_wins', 0)
                    self.consecutive_losses = data.get('consecutive_losses', 0)
        except Exception as e:
            logging.error(f"Lỗi đọc trade history: {e}")
            
    def _save_trade_history(self):
        try:
            with open(self.trade_history_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'consecutive_wins': self.consecutive_wins,
                    'consecutive_losses': self.consecutive_losses
                }, f)
        except Exception as e:
            logging.error(f"Lỗi lưu trade history: {e}")
    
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
        return [sentiment_score/100.0, mt, rsi_value/100.0, active_positions_count/5.0, min(self.consecutive_wins/5.0, 1.0)]
        
    def update_dqn_reward(self, state, action_str, reward):
        if not self.dqn or not self.dqn_lock: return
        action_idx = 1 if action_str == 'BUY' else 2
        # Terminal state cho trade này
        with self.dqn_lock:
            self.dqn.remember(state, action_idx, reward, state, done=True)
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
            # pos_key format: "BTC/USDT_SPOT" hoặc "ETH/USDT_FUTURE"
            # Tách symbol ra bằng cách lấy phần trước "_SPOT" hoặc "_FUTURE"
            pos_parts = pos_key.rsplit('_', 1)  # Tách từ phải: ['BTC/USDT', 'SPOT']
            if len(pos_parts) < 2:
                continue
            pos_symbol = pos_parts[0]  # 'BTC/USDT'
            
            expected_type = 'LONG' if signal == 'BUY' else 'SHORT'
            if pos_symbol in group_symbols and pos.get('type') == expected_type:
                count += 1
        return count
        
    def assess_risk(self, exchange, symbol, signal, ml_prob, sentiment_score, is_extreme_fud, active_positions, macro_trend='UNKNOWN', rsi_value=50, regime='UNKNOWN'):
        if is_extreme_fud:
            return False, 0, "🚨 VETO: Thị trường đang hoảng loạn cực độ hoặc có tin xấu (Hack/Crash). Dừng mọi giao dịch."
            
        # 1. Tư duy bầy đàn: Đếm số lệnh
        long_count = sum(1 for p in active_positions.values() if p['type'] == 'LONG')
        short_count = sum(1 for p in active_positions.values() if p['type'] == 'SHORT')
        
        if signal == 'BUY' and long_count >= self.MAX_SAME_SIDE:
            return False, 0, "Quá nhiều lệnh LONG. Tạm dừng để né bão."
        if signal == 'SELL' and short_count >= self.MAX_SAME_SIDE:
            return False, 0, "Quá nhiều lệnh SHORT. Tạm dừng để né bão."
        
        # 1.5 CORRELATION FILTER: dùng rsplit nhất quán với _count_same_group_positions
        corr_group = self._get_correlation_group(symbol)
        if corr_group:
            group_symbols = self.correlation_groups[corr_group]
            same_group_count = 0
            for pos_key, pos in active_positions.items():
                # pos_key format: "BTC/USDT_SPOT" → rsplit('_', 1) → ['BTC/USDT', 'SPOT']
                parts = pos_key.rsplit('_', 1)
                if len(parts) == 2 and parts[0] in group_symbols:
                    same_group_count += 1
            if same_group_count >= self.MAX_PER_CORR_GROUP:
                return False, 0, f"Đã có {same_group_count} lệnh trong nhóm {corr_group}. Tránh tập trung rủi ro."
            
        # 2. Cảm xúc thị trường
        if signal == 'BUY' and sentiment_score < 25:
            return False, 0, "Thị trường đang quá hoảng loạn."
        if signal == 'SELL' and sentiment_score > 75:
            return False, 0, "Thị trường đang quá hưng phấn."
            
        try:
            now = time.time()
            cache_key_fr = f"funding_rate_{symbol}"
            if cache_key_fr in self.api_cache and now - self.api_cache[cache_key_fr]['time'] < self.CACHE_TTL:
                funding_rate = self.api_cache[cache_key_fr]['data']
            else:
                if exchange.has.get('fetchFundingRate'):
                    funding_info = exchange.fetch_funding_rate(symbol)
                    funding_rate = funding_info.get('fundingRate', 0)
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
                recent_trades = exchange.fetch_trades(symbol, limit=20)
                self.api_cache[cache_key_tr] = {'data': recent_trades, 'time': now}
                
            massive_buy = sum(t['amount'] * t['price'] for t in recent_trades if t['side'] == 'buy')
            massive_sell = sum(t['amount'] * t['price'] for t in recent_trades if t['side'] == 'sell')
            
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
                whale_wall_status = strategy.check_whale_walls(exchange, symbol)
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
        if self.dqn and self.dqn_lock:
            with self.dqn_lock:
                q_values = self.dqn.get_action_q_values(state)
        else:
            q_values = [0, 0, 0]
        action_idx = 1 if signal == 'BUY' else 2
        q_score = float(q_values[action_idx])
            
        if q_score < -2.0:
            return False, 0, f"DQN Neural Network cảnh báo: Đã thua lỗ rất nhiều ở State này (Q-Score: {q_score:.2f})."
            
        # 7. Công thức Kelly nâng cao + Dynamic Risk Sizing + Monte Carlo
        win_prob = ml_prob if signal == 'BUY' else (1 - ml_prob)
        q_bonus = min(max(q_score / 10.0, -0.2), 0.5) 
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
        
        return True, kelly_factor, f"An toàn (DQN Score: {q_score:.2f}, Kelly: {kelly_factor:.2f})."

class ExecutionerAgent:
    """Sát thủ Khớp lệnh (Execution AI): Chẻ nhỏ lệnh (TWAP) tàng hình."""
    def __init__(self):
        pass
        
    def execute_twap_order(self, exchange, symbol, side, amount, market_type, chunks=3, reduce_only=False):
        """Chia nhỏ 1 lệnh lớn thành 3 lệnh nhỏ rải ra cách nhau vài giây để không bị phát hiện.
        
        Args:
            reduce_only (bool): Nếu True, chỉ đóng position (không mở mới). Bắt buộc khi đóng Future position.
        """
        if amount == 0: return False
        
        chunk_amount = amount / chunks
        
        try:
            if hasattr(exchange, 'markets') and exchange.markets and symbol in exchange.markets:
                chunk_amount = float(exchange.amount_to_precision(symbol, chunk_amount))
        except Exception:
            pass
            
        for i in range(chunks):
            try:
                # Bypass thực tế để test giả lập nếu chưa có API Key
                if not exchange.apiKey:
                    pass
                else:
                    if market_type == 'spot':
                        exchange.create_market_order(symbol, side, chunk_amount)
                    else:
                        # BUG-3 FIX: Thêm reduceOnly khi đóng position tránh mở double position
                        params = {'positionSide': 'BOTH'}
                        if reduce_only:
                            params['reduceOnly'] = True
                        exchange.create_market_order(symbol, side, chunk_amount, params=params)
                        
                logging.info(f"🥷 [TWAP {i+1}/{chunks}] Khớp ngầm lệnh {side.upper()} {symbol}: {chunk_amount:.4f}")
                time.sleep(2) # Tàng hình 2 giây trước khi phóng phi tiêu tiếp theo
            except Exception as e:
                logging.error(f"Lỗi TWAP chunk {i+1}/{chunks} {side} {symbol}: {e}")
                return False
        return True


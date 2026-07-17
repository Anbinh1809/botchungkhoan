"""
Adaptive Learning Engine — Hệ thống học thông minh liên tục.
Bot tự điều chỉnh strategy parameters (ATR, RSI, Risk sizing) mỗi 5 phút
dựa trên hiệu suất thực tế và regime thị trường hiện tại.
"""

import time
import json
import os
import logging
import math
from collections import deque

# ===== PERFORMANCE TRACKER =====
# Theo dõi hiệu suất real-time: win rate, avg profit, drawdown, Sharpe ratio

PERFORMANCE_FILE = 'performance_history.json'
ADAPTIVE_PARAMS_FILE = 'adaptive_params.json'


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder hỗ trợ numpy types — dùng khi lưu trade history."""
    def default(self, obj):
        import numpy as np
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.bool_): return bool(obj)
        return super(NumpyEncoder, self).default(obj)


class PerformanceTracker:
    """
    Theo dõi hiệu suất giao dịch theo thời gian thực.
    Cập nhật rolling metrics (win_rate, avg_profit, max_drawdown, sharpe)
    mỗi khi có lệnh đóng.
    """
    def __init__(self, window_size=50):
        self.window_size = window_size
        self.trades = deque(maxlen=window_size)  # Lưu {profit_pct, profit_usdt, timestamp, symbol, type}
        self.equity_curve = deque(maxlen=200)     # Lưu equity snapshots
        self._load_history()
        
    def _load_history(self):
        try:
            if os.path.exists(PERFORMANCE_FILE):
                with open(PERFORMANCE_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for trade in data.get('trades', [])[-self.window_size:]:
                        self.trades.append(trade)
                    for eq in data.get('equity_curve', [])[-200:]:
                        self.equity_curve.append(eq)
        except (json.JSONDecodeError, IOError) as e:
            logging.error(f"⚠️ Lỗi đọc performance history: {e}")

    def _save_history(self):
        """Lưu lịch sử trade và equity curve xuống disk."""
        try:
            with open(PERFORMANCE_FILE, 'w', encoding='utf-8') as f:
                json.dump({
                    'trades': list(self.trades),
                    'equity_curve': list(self.equity_curve)
                }, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
        except Exception as e:
            logging.error(f"⚠️ Lỗi lưu performance history: {e}")
    
    def record_trade(self, symbol, trade_type, entry_price, exit_price, profit_usdt, profit_pct):
        """Ghi nhận kết quả 1 lệnh đã đóng."""
        trade = {
            'symbol': symbol,
            'type': trade_type,
            'entry_price': entry_price,
            'exit_price': exit_price,
            'profit_usdt': profit_usdt,
            'profit_pct': profit_pct,
            'timestamp': time.time(),
            'is_win': profit_usdt > 0
        }
        self.trades.append(trade)
        self._save_history()
        
    def record_equity_snapshot(self, total_equity):
        """Lưu snapshot equity mỗi N phút."""
        self.equity_curve.append({
            'equity': total_equity,
            'timestamp': time.time()
        })
        # Chỉ lưu vào disk mỗi 10 snapshots để giảm I/O
        if len(self.equity_curve) % 10 == 0:
            self._save_history()
    
    def get_win_rate(self):
        """Tỷ lệ thắng trên N trades gần nhất."""
        if len(self.trades) == 0:
            return 0.5  # Mặc định 50% khi chưa có dữ liệu
        wins = sum(1 for t in self.trades if t.get('is_win', False))
        return wins / len(self.trades)
    
    def get_avg_profit_pct(self):
        """Lợi nhuận trung bình (%) trên N trades gần nhất."""
        if len(self.trades) == 0:
            return 0.0
        return sum(t.get('profit_pct', 0) for t in self.trades) / len(self.trades)
    
    def get_max_drawdown(self):
        """Max drawdown (%) từ equity curve."""
        if len(self.equity_curve) < 2:
            return 0.0
        
        peak = 0
        max_dd = 0
        for snapshot in self.equity_curve:
            equity = snapshot.get('equity', 0)
            if equity > peak:
                peak = equity
            if peak > 0:
                dd = (peak - equity) / peak
                if dd > max_dd:
                    max_dd = dd
        return max_dd
    
    def get_estimated_sharpe(self):
        """Ước lượng Sharpe ratio từ N trades gần nhất (annualized giả định)."""
        if len(self.trades) < 5:
            return 0.0
        
        returns = [t.get('profit_pct', 0) for t in self.trades]
        avg_ret = sum(returns) / len(returns)
        
        # Standard deviation
        variance = sum((r - avg_ret) ** 2 for r in returns) / len(returns)
        std_ret = math.sqrt(variance) if variance > 0 else 0.001
        
        # Sharpe ratio (risk-free = 0 cho đơn giản)
        sharpe = avg_ret / std_ret if std_ret > 0 else 0
        return sharpe
    
    def get_recent_streak(self):
        """Đếm chuỗi thắng/thua liên tiếp gần nhất."""
        if len(self.trades) == 0:
            return 0
        
        streak = 0
        last_is_win = self.trades[-1].get('is_win', False)
        for trade in reversed(self.trades):
            if trade.get('is_win', False) == last_is_win:
                streak += 1
            else:
                break
        return streak if last_is_win else -streak
    
    def get_performance_summary(self):
        """Tổng hợp toàn bộ metrics."""
        return {
            'total_trades': len(self.trades),
            'win_rate': self.get_win_rate(),
            'avg_profit_pct': self.get_avg_profit_pct(),
            'max_drawdown': self.get_max_drawdown(),
            'sharpe_ratio': self.get_estimated_sharpe(),
            'streak': self.get_recent_streak()
        }

# ===== ADAPTIVE PARAMETER TUNER =====
# Tự điều chỉnh ATR, RSI, DCA params dựa trên hiệu suất + regime

# Lookup table: regime → params tối ưu (nghiên cứu thị trường)
REGIME_PARAM_DEFAULTS = {
    'TRENDING': {
        'atr_sl_mult': 1.8,    # Trailing rộng hơn trong trending (Aggressive mode)
        'atr_tp_mult': 3.0,    # TP xa hơn để gồng lãi
        'rsi_thresh': 75,      # RSI cao hơn chấp nhận khi trending
        'risk_factor': 1.5     # Đánh MẠNH khi trending
    },
    'MEAN_REVERTING': {
        'atr_sl_mult': 1.0,    # SL rất chặt (Aggressive)
        'atr_tp_mult': 1.5,    # TP RẤT GẦN, ăn mỏng số lượng lớn
        'rsi_thresh': 65,      
        'risk_factor': 1.0     # Risk trung bình
    },
    'HIGH_VOLATILITY': {
        'atr_sl_mult': 2.0,    # SL rộng tránh bị quét
        'atr_tp_mult': 2.5,    # TP vừa phải, chốt nhanh
        'rsi_thresh': 70,
        'risk_factor': 0.8     # Giảm size để tránh rủi ro cao
    },
    'UNKNOWN': {
        'atr_sl_mult': 1.2,
        'atr_tp_mult': 2.0,
        'rsi_thresh': 70,
        'risk_factor': 1.2
    }
}

class AdaptiveParameterTuner:
    """
    Tự động tinh chỉnh strategy parameters dựa trên:
    1. Regime thị trường hiện tại (TRENDING/SIDEWAY/HIGH_VOL)
    2. Hiệu suất giao dịch gần nhất (win_rate, avg_profit)
    3. Exponential Moving Average (EMA) — thay đổi mượt, không giật cục
    """
    
    TUNE_INTERVAL = 300  # Chỉnh params mỗi 5 phút
    
    def __init__(self, performance_tracker):
        self.perf = performance_tracker
        self.last_tune_time = 0
        self.current_params = self._load_params()
        self.ema_alpha = 0.3  # EMA smoothing factor (0.3 = khá nhanh adapt)
        
    def _load_params(self):
        """Nạp params đã lưu hoặc dùng defaults."""
        try:
            if os.path.exists(ADAPTIVE_PARAMS_FILE):
                with open(ADAPTIVE_PARAMS_FILE, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logging.error(f"⚠️ Lỗi đọc adaptive params: {e}")
        
        return REGIME_PARAM_DEFAULTS['UNKNOWN'].copy()
    
    def _save_params(self):
        """Lưu params hiện tại vào disk."""
        try:
            with open(ADAPTIVE_PARAMS_FILE, 'w', encoding='utf-8') as f:
                json.dump(self.current_params, f, indent=2)
        except IOError as e:
            logging.error(f"⚠️ Lỗi lưu adaptive params: {e}")
    
    def should_tune(self):
        """Kiểm tra xem đã đến lúc chỉnh params chưa (mỗi 5 phút)."""
        return time.time() - self.last_tune_time >= self.TUNE_INTERVAL
    
    def tune(self, current_regime='UNKNOWN'):
        """
        Chỉnh params dựa trên regime + performance.
        Sử dụng EMA để thay đổi mượt mà (không giật cục).
        """
        if not self.should_tune():
            return self.current_params
            
        self.last_tune_time = time.time()
        
        # 1. Lấy target params từ regime hiện tại
        target_params = REGIME_PARAM_DEFAULTS.get(current_regime, REGIME_PARAM_DEFAULTS['UNKNOWN']).copy()
        
        # 2. Điều chỉnh theo performance gần nhất
        perf = self.perf.get_performance_summary()
        win_rate = perf['win_rate']
        streak = perf['streak']
        avg_profit = perf['avg_profit_pct']
        max_dd = perf['max_drawdown']
        
        # Nếu win rate quá thấp → siết SL chặt hơn, giảm risk
        if win_rate < 0.4 and perf['total_trades'] >= 10:
            target_params['atr_sl_mult'] *= 0.85  # SL chặt hơn 15%
            target_params['risk_factor'] *= 0.7    # Giảm size 30%
            logging.info(f"📉 [ADAPTIVE] Win rate thấp ({win_rate:.0%}). Siết SL và giảm size.")
            
        # Nếu win rate cao → nới SL, tăng risk nhẹ
        elif win_rate > 0.65 and perf['total_trades'] >= 10:
            target_params['atr_sl_mult'] *= 1.1   # Nới SL 10%
            target_params['risk_factor'] = min(target_params['risk_factor'] * 1.15, 1.8)  # Cap 1.8x
            logging.info(f"📈 [ADAPTIVE] Win rate cao ({win_rate:.0%}). Nới SL và tăng size nhẹ.")
        
        # Nếu đang losing streak >= 3 → phòng thủ
        if streak <= -3:
            target_params['risk_factor'] *= 0.5
            logging.info(f"🛡️ [ADAPTIVE] Losing streak {abs(streak)} lệnh. Giảm 50% size phòng thủ.")
        
        # Nếu max drawdown > 10% → bảo vệ vốn
        if max_dd > 0.10:
            target_params['risk_factor'] *= 0.6
            logging.info(f"🛡️ [ADAPTIVE] Drawdown lớn ({max_dd:.1%}). Giảm size bảo vệ vốn.")
        
        # 3. Áp dụng EMA smoothing (thay đổi mượt, không giật cục)
        alpha = self.ema_alpha
        for key in ['atr_sl_mult', 'atr_tp_mult', 'rsi_thresh', 'risk_factor']:
            if key in target_params and key in self.current_params:
                old_val = self.current_params[key]
                new_val = target_params[key]
                # EMA: new = alpha * target + (1-alpha) * old
                smoothed = alpha * new_val + (1 - alpha) * old_val
                self.current_params[key] = round(smoothed, 4)
            elif key in target_params:
                self.current_params[key] = target_params[key]
        
        # Enforce bounds (đảm bảo params nằm trong giới hạn an toàn)
        self.current_params['atr_sl_mult'] = max(0.8, min(3.5, self.current_params['atr_sl_mult']))
        self.current_params['atr_tp_mult'] = max(1.5, min(6.0, self.current_params['atr_tp_mult']))
        self.current_params['rsi_thresh'] = max(55, min(85, self.current_params['rsi_thresh']))
        self.current_params['risk_factor'] = max(0.3, min(1.8, self.current_params['risk_factor']))
        
        self._save_params()
        
        logging.info(
            f"🧠 [ADAPTIVE TUNE] Regime: {current_regime} | "
            f"ATR_SL: {self.current_params['atr_sl_mult']:.2f} | "
            f"ATR_TP: {self.current_params['atr_tp_mult']:.2f} | "
            f"RSI: {self.current_params['rsi_thresh']:.0f} | "
            f"Risk Factor: {self.current_params['risk_factor']:.2f} | "
            f"Win Rate: {win_rate:.0%} ({perf['total_trades']} trades)"
        )
        
        return self.current_params
    
    def get_current_params(self):
        """Trả về params hiện tại (không tune lại)."""
        return self.current_params


# ===== DECAYING MEMORY =====
# Bài học cũ có trọng số thấp hơn bài học mới

class DecayingMemory:
    """
    Bộ nhớ có trọng số suy giảm theo thời gian.
    Bài học gần đây quan trọng hơn bài học cũ.
    """
    DECAY_HALF_LIFE = 7 * 24 * 3600  # 7 ngày → trọng số giảm 50%
    
    @staticmethod
    def get_weighted_lessons(memories, top_n=5):
        """Lấy N bài học quan trọng nhất (mới + liên quan nhất)."""
        if not memories:
            return ""
        
        now = time.time()
        scored_lessons = []
        
        for mem in memories:
            # Thời gian bài học (fallback nếu không có timestamp)
            lesson_time = mem.get('timestamp', now - 86400)
            age_seconds = now - lesson_time
            
            # Exponential decay: trọng số giảm dần theo thời gian
            decay = math.exp(-0.693 * age_seconds / DecayingMemory.DECAY_HALF_LIFE)  # ln(2) ≈ 0.693
            
            scored_lessons.append({
                'lesson': mem.get('lesson', ''),
                'symbol': mem.get('symbol', ''),
                'weight': decay
            })
        
        # Sắp xếp theo trọng số giảm dần
        scored_lessons.sort(key=lambda x: x['weight'], reverse=True)
        
        top_lessons = scored_lessons[:top_n]
        return "\n".join(f"- [{l['symbol']}] {l['lesson']} (weight: {l['weight']:.2f})" for l in top_lessons)

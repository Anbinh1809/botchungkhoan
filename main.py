import traceback
import ccxt
import time
import pandas as pd
import sys
import json
import os
import logging
from logging.handlers import RotatingFileHandler
import threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from config import (API_KEY, SECRET_KEY, SYMBOLS, TIMEFRAME, RISK_PER_TRADE_PCT, 
                    MAX_DAILY_LOSS, ATR_SL_MULTIPLIER, ATR_TP_MULTIPLIER, 
                    MAX_DCA_STEPS, DCA_PRICE_DROP_PCT, DCA_MULTIPLIER)
from agents import AnalystAgent, RiskManagerAgent, ExecutionerAgent
from backtest import run_auto_optimization
from ml_model import train_online_model
from sentiment import get_fear_and_greed_index
from skynet import run_skynet_evolution
from memory import reflect_on_loss
from regime import detect_market_regime
from adaptive_learning import PerformanceTracker, AdaptiveParameterTuner

sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%H:%M:%S',
    force=True,
    handlers=[
        RotatingFileHandler("bot.log", maxBytes=5_000_000, backupCount=3, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

POSITIONS_FILE = 'positions.json'
PNL_FILE = 'pnl.json'
SETTINGS_FILE = 'settings.json'

file_lock = threading.Lock()
# CRIT-03 FIX: Lock riêng bảo vệ active_positions dict khỏi race condition
# khi ThreadPoolExecutor chạy song song nhiều symbol
positions_lock = threading.Lock()

def load_json(file_path):
    with file_lock:
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f: return json.load(f)
            except Exception as e:
                logging.error(f"⚠️ Lỗi đọc file {file_path}: {e}")
                return {}
        return {}

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.bool_): return bool(obj)
        return super(NumpyEncoder, self).default(obj)

def save_json(data, file_path):
    with file_lock:
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4, ensure_ascii=False, cls=NumpyEncoder)
        except Exception as e:
            logging.error(f"⚠️ Lỗi lưu file {file_path}: {e}")

def load_positions(): return load_json(POSITIONS_FILE)
def save_positions(positions): save_json(positions, POSITIONS_FILE)

def _save_positions_unlocked(positions):
    """BUG-5 FIX: Save positions mà KHÔNG acquire file_lock — chỉ dùng khi đã đang giữ positions_lock
    để tránh deadlock nested locks (positions_lock → file_lock)."""
    try:
        with open(POSITIONS_FILE, 'w', encoding='utf-8') as f:
            json.dump(positions, f, indent=4, ensure_ascii=False, cls=NumpyEncoder)
    except Exception as e:
        logging.error(f"⚠️ Lỗi lưu positions (unlocked): {e}")

_pnl_cache = None
_pnl_last_mtime = 0

def _load_pnl_cached():
    global _pnl_cache, _pnl_last_mtime
    if not os.path.exists(PNL_FILE):
        return {}
    try:
        mtime = os.path.getmtime(PNL_FILE)
        if _pnl_cache is None or mtime > _pnl_last_mtime:
            with open(PNL_FILE, 'r', encoding='utf-8') as f:
                _pnl_cache = json.load(f)
            _pnl_last_mtime = mtime
        return _pnl_cache
    except Exception:
        return _pnl_cache if _pnl_cache is not None else {}

def update_daily_pnl(profit_usdt):
    with file_lock:
        today_str = datetime.now().strftime('%Y-%m-%d')
        pnl_data = _load_pnl_cached()
        if today_str not in pnl_data: pnl_data[today_str] = 0.0
        pnl_data[today_str] += profit_usdt
        
        try:
            with open(PNL_FILE, 'w', encoding='utf-8') as f:
                json.dump(pnl_data, f, indent=4, ensure_ascii=False, cls=NumpyEncoder)
            global _pnl_cache, _pnl_last_mtime
            _pnl_cache = pnl_data
            _pnl_last_mtime = os.path.getmtime(PNL_FILE)
        except Exception: pass
        
    return pnl_data[today_str]

def get_daily_pnl():
    with file_lock:
        today_str = datetime.now().strftime('%Y-%m-%d')
        pnl_data = _load_pnl_cached()
        return pnl_data.get(today_str, 0.0)

def get_total_pnl():
    with file_lock:
        pnl_data = _load_pnl_cached()
        return sum(pnl_data.values()) if pnl_data else 0.0

def init_exchange(market_type='spot'):
    options = {
        'enableRateLimit': True,
    }
    if not API_KEY or "your_api_key" in API_KEY.lower():
        logging.warning("⚠️ Chưa cấu hình Binance API Key. Bot sẽ chạy ở chế độ CHỈ PHÂN TÍCH (không thể đặt lệnh thật).")
    else:
        options['apiKey'] = API_KEY
        options['secret'] = SECRET_KEY
        
    if market_type == 'future':
        options['options'] = {'defaultType': 'future'}
        
    exchange = ccxt.binance(options)
    # TẮT SANDBOX ĐỂ ĐÁNH TIỀN THẬT THEO YÊU CẦU CỦA USER
    # exchange.set_sandbox_mode(True) 
    try:
        exchange.load_markets()
    except Exception as e:
        logging.warning(f"⚠️ Lỗi load_markets ({market_type}): {e}")
        
    return exchange

def fetch_data(exchange, symbol, timeframe, limit=50):
    bars = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
    df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    return df

# Cache balance để tránh gọi API mỗi 20 giây
_balance_cache = {}
_balance_cache_time = {}
BALANCE_CACHE_TTL = 60  # Cache 60 giây

def get_balance(exchange, market_type='spot'):
    now = time.time()
    cache_key = market_type
    
    # Trả về cache nếu còn hạn
    if cache_key in _balance_cache and now - _balance_cache_time.get(cache_key, 0) < BALANCE_CACHE_TTL:
        return _balance_cache[cache_key]
    
    try:
        balance = exchange.fetch_balance()
        if 'USDT' in balance:
            _balance_cache[cache_key] = balance['USDT']['free']
            _balance_cache_time[cache_key] = now
            return balance['USDT']['free']
    except Exception as e:
        if "API-key format invalid" in str(e) or "Signature for this request is not valid" in str(e):
            # Chỉ log 1 lần khi chưa có cache
            if cache_key not in _balance_cache:
                logging.error(f"🛑 LỖI API KEY: Chưa cài đặt API Key hợp lệ cho ví {market_type.upper()}. Chạy giả lập vốn 1000$!")
        else:
            if cache_key not in _balance_cache_time or now - _balance_cache_time.get(cache_key, 0) >= BALANCE_CACHE_TTL:
                logging.error(f"⚠️ Không lấy được Balance {market_type}: {e}")
                
        # Cập nhật thời gian cache để tránh spam API liên tục
        if cache_key not in _balance_cache:
            # BUG-5 FIX: Paper Trading Dynamic Balance
            total_pnl = get_total_pnl()
            fake_balance = 1000.0 + (total_pnl / 2) # Chia đều Spot và Future
            _balance_cache[cache_key] = fake_balance
        _balance_cache_time[cache_key] = now
        
    # Fallback: dùng cache cũ hoặc 1000$ + pnl/2
    if cache_key not in _balance_cache:
        total_pnl = get_total_pnl()
        return 1000.0 + (total_pnl / 2)
    return _balance_cache[cache_key]

def place_real_order(exchange, symbol, side, amount, market_type='spot', reduce_only=False):
    """
    Hàm đặt lệnh THẬT trên Binance
    side: 'buy' hoặc 'sell'
    """
    try:
        params = {}
        if market_type == 'future' and reduce_only:
            params['reduceOnly'] = True
            
        if not exchange.apiKey:
            logging.info(f"🎭 [PAPER TRADING] Khớp lệnh ẢO thành công: {side.upper()} {amount:.4f} {symbol} trên {market_type.upper()}")
            return True
            
        if side == 'buy':
            order = exchange.create_market_buy_order(symbol, amount, params)
        else:
            order = exchange.create_market_sell_order(symbol, amount, params)
            
        logging.info(f"✅ Khớp lệnh THẬT thành công: {side.upper()} {amount} {symbol} trên {market_type.upper()}")
        return True
    except Exception as e:
        logging.error(f"❌ Lỗi đặt lệnh THẬT {side.upper()} {symbol}: {e}")
        return False

def background_evolution_thread():
    from evolution import GeneticEvolutionEngine
    from config import SYMBOLS
    import time
    while True:
        try:
            # Ngủ 24h rồi chạy ngầm tiến hóa
            time.sleep(86400)
            logging.info("🧬 [META-LEARNING] Bắt đầu tiến trình chạy ngầm thuật toán di truyền...")
            ex_spot = init_exchange('spot')
            engine = GeneticEvolutionEngine(ex_spot, SYMBOLS[0], population_size=30, generations=3)
            best_genome = engine.run_evolution()
            if best_genome:
                with file_lock:
                    with open('adaptive_params.json', 'w', encoding='utf-8') as f:
                        json.dump(best_genome, f, indent=4)
                logging.info(f"🏆 [META-LEARNING] Cập nhật bộ Gen mới thành công!")
        except Exception as e:
            logging.error(f"⚠️ Lỗi thread tiến hóa: {e}")
            time.sleep(3600)

def dqn_replay_loop(risk_manager):
    while True:
        try:
            if risk_manager and getattr(risk_manager, 'dqn', None) and getattr(risk_manager, 'dqn_lock', None):
                with risk_manager.dqn_lock:
                    risk_manager.dqn.train()
            time.sleep(60)
        except Exception as e:
            logging.error(f"Lỗi DQN Replay thread: {e}")
            time.sleep(60)

def run_bot():
    logging.info("🚀 KHỞI ĐỘNG HEDGE FUND AI - LEVEL 5 (MULTI-AGENT SWARM)...")
    
    # Khởi động thread chạy ngầm Meta-Learning
    evo_thread = threading.Thread(target=background_evolution_thread, daemon=True)
    evo_thread.start()
    
    analyst = AnalystAgent()
    risk_manager = RiskManagerAgent()
    executioner = ExecutionerAgent()
    
    # HFT FIX: Khởi động luồng Replay để DQN tiến hóa liên tục mỗi 60s
    dqn_thread = threading.Thread(target=dqn_replay_loop, args=(risk_manager,), daemon=True)
    dqn_thread.start()
    
    # ADAPTIVE LEARNING ENGINE: Thông minh hơn qua từng giây, từng phút
    perf_tracker = PerformanceTracker()
    adaptive_tuner = AdaptiveParameterTuner(perf_tracker)
    

    exchange_spot = init_exchange('spot')
    exchange_future = init_exchange('future')
            
    active_positions = load_positions()
    
    # --- ĐỒNG BỘ TRẠNG THÁI (STATE SYNC) ---
    logging.info("🔄 Đang đồng bộ trạng thái lệnh với Binance...")
    try:
        if exchange_future.apiKey:
            try:
                positions = exchange_future.fetch_positions()
                open_futures = {pos['symbol'] for pos in positions if float(pos['info']['positionAmt']) != 0}
            except Exception as e:
                logging.warning(f"⚠️ Lỗi fetch_positions future: {e}")
                open_futures = None
        else:
            open_futures = None
            
        keys_to_remove = []
        for pos_key, pos_data in active_positions.items():
            symbol, market = pos_key.rsplit('_', 1)
            if market == 'FUTURE' and open_futures is not None:
                found = False
                for sym in open_futures:
                    if sym.startswith(symbol.split('/')[0]):
                        found = True
                        break
                if not found:
                    logging.info(f"🛑 Phát hiện lệnh {pos_key} không còn trên sàn. Xóa khỏi local JSON.")
                    keys_to_remove.append(pos_key)
                    
        with positions_lock:
            for k in keys_to_remove:
                del active_positions[k]
            
            _save_positions_unlocked(active_positions)
    except Exception as e:
        logging.error(f"⚠️ Lỗi đồng bộ trạng thái: {e}")

    last_optimization_time = 0
    current_atr_sl_mult = ATR_SL_MULTIPLIER
    current_atr_tp_mult = ATR_TP_MULTIPLIER
    current_rsi_thresh = 70
    adaptive_risk_factor = 1.0  # Hệ số rủi ro thích ứng
    
    last_leverage = 0
    loop_count = 0
    last_skynet_time = time.time()
    max_peak_equity = 0.0
    last_perf_snapshot_time = 0
    
    last_settings_time = 0
    settings = {"trade_spot": True, "trade_futures": True, "leverage": 10}
    
    # COOLDOWN: Ghi nhớ thời điểm bị stoploss cho từng symbol
    cooldown_until = {}  # {symbol: timestamp khi hết cooldown}
    COOLDOWN_SECONDS = 900  # 15 phút hồi chiêu sau khi thua
    
    last_strategy_mtime = 0
    if os.path.exists('strategy.py'):
        last_strategy_mtime = os.path.getmtime('strategy.py')
    
    while True:
        try:
            if os.path.exists('strategy.py'):
                current_mtime = os.path.getmtime('strategy.py')
                if current_mtime > last_strategy_mtime:
                    import importlib
                    importlib.reload(sys.modules['strategy'])
                    last_strategy_mtime = current_mtime
                    logging.info("♻️ [SKYNET] Đã tải lại mã gen chiến lược mới (Hot Reload) thành công!")
                    
            # Tối ưu I/O: Chỉ đọc settings từ file mỗi 10 giây thay vì mỗi vòng lặp
            now_settings = time.time()
            if now_settings - last_settings_time >= 10:
                loaded_settings = load_json(SETTINGS_FILE)
                if loaded_settings:
                    settings = loaded_settings
                last_settings_time = now_settings
                
            trade_spot = settings.get("trade_spot", True)
            trade_futures = settings.get("trade_futures", True)
            leverage = settings.get("leverage", 10)
            
            if leverage != last_leverage:
                logging.info(f"🔧 Cập nhật Đòn bẩy Futures thành x{leverage}")
                for sym in SYMBOLS:
                    try: exchange_future.set_leverage(leverage, sym)
                    except Exception as e: logging.warning(f"⚠️ Không thể set leverage {sym}: {e}")
                last_leverage = leverage

            # 1. AUTO-OPTIMIZATION (Học hỏi liên tục mỗi 1 giờ)
            now = time.time()
            if now - last_optimization_time >= 3600:
                logging.info("⏳ Bot đang tạm dừng để học hỏi (Auto-Optimization)...")
                best_params = run_auto_optimization(exchange_spot, SYMBOLS[0], TIMEFRAME)
                current_atr_sl_mult = best_params['ATR_MULTIPLIER']
                current_rsi_thresh = best_params['RSI_THRESH']
                last_optimization_time = now
                logging.info(f"🧠 Đã Cập Nhật NÃO BỘ: ATR Mới {current_atr_sl_mult} | RSI Mới {current_rsi_thresh}")
                
            # 1.5 ADAPTIVE TUNING (Thông minh hơn mỗi 5 phút)
            if adaptive_tuner.should_tune():
                regime_for_tune = detect_market_regime(fetch_data(exchange_spot, SYMBOLS[0], TIMEFRAME, limit=200))
                adaptive_params = adaptive_tuner.tune(regime_for_tune)
                current_atr_sl_mult = adaptive_params.get('atr_sl_mult', current_atr_sl_mult)
                current_atr_tp_mult = adaptive_params.get('atr_tp_mult', ATR_TP_MULTIPLIER)
                current_rsi_thresh = int(adaptive_params.get('rsi_thresh', current_rsi_thresh))
                adaptive_risk_factor = adaptive_params.get('risk_factor', 1.0)
                
            # 2. AUTO-MUTATION (Skynet tự viết lại code mỗi 24h)
            if now - last_skynet_time >= 86400:
                logging.info("🧬 ĐẾN GIỜ TIẾN HÓA SKYNET: Đang gọi Gemini để viết lại mã nguồn...")
                run_skynet_evolution()
                last_skynet_time = now
            
            today_pnl = get_daily_pnl()
            if today_pnl <= -MAX_DAILY_LOSS and len(active_positions) == 0:
                logging.warning(f"🛑 Chạm MAX DAILY LOSS ({today_pnl:.2f}$). Bot ngủ đông tới mai.")
                time.sleep(3600)
                continue
                
            balance_spot = get_balance(exchange_spot, 'spot')
            balance_future = get_balance(exchange_future, 'future')
            
            total_equity = balance_spot + balance_future
            if total_equity > max_peak_equity:
                max_peak_equity = total_equity
            elif max_peak_equity > 0 and total_equity < max_peak_equity * 0.85:
                logging.warning(f"🛑 [DRAWDOWN] Vốn giảm >15% từ đỉnh ({max_peak_equity:.2f}$). Bot ngủ đông 1 giờ để bảo vệ vốn.")
                time.sleep(3600)
                continue
            
            sentiment_score, sentiment_status, is_extreme_fud = get_fear_and_greed_index()
                
            def process_symbol(symbol):
                    df = fetch_data(exchange_spot, symbol, TIMEFRAME, limit=200)
                    current_price = df.iloc[-1]['close']
                
                    # TIẾN HÓA TOÁN HỌC (Online Machine Learning)
                    # Huấn luyện mô hình ngay lập tức với dữ liệu nến mới nhất
                    train_online_model(df)
                
                    # Phân tích Regime
                    regime = detect_market_regime(df)
                
                    # MULTI-TIMEFRAME: Tải thêm nến 1H để làm la bàn định hướng
                    try:
                        df_htf = fetch_data(exchange_spot, symbol, '1h', limit=100)
                    except Exception as e:
                        logging.warning(f"⚠️ Không lấy được dữ liệu 1H cho {symbol}, dùng tạm LTF. Lỗi: {e}")
                        df_htf = None
                
                    # Phân tích biểu đồ bằng Analyst Agent (thêm cột RSI, MACD vào df)
                    analysis = analyst.analyze(symbol, df, df_htf, current_rsi_thresh)
                    signal = analysis['signal']
                    atr = analysis['atr']
                    ml_prob = analysis['ml_prob']
                
                    # ĐỌC RSI sau khi analyze() đã tính — tránh BUG-03 (RSI luôn = 50)
                    rsi_value = df.iloc[-1].get('RSI', 50) if 'RSI' in df.columns else 50
                
                    # CRIT-03 FIX: Bảo vệ toàn bộ logic đọc/ghi active_positions bằng lock
                    # list() để tránh RuntimeError khi iterate + delete đồng thời
                    with positions_lock:
                        # --- QUẢN LÝ LỆNH ĐANG GỒNG ---
                        keys_to_remove = []
                        for pos_key, pos in list(active_positions.items()):
                            if not pos_key.startswith(f"{symbol}_"): continue

                            pos_market = pos_key.rsplit('_', 1)[1]  # 'SPOT' or 'FUTURE'
                            pos_type = pos.get('type', 'LONG')
                            avg_price = pos['average_price']

                            if pos_type == 'LONG':
                                if current_price > pos.get('highest_price', avg_price):
                                    pos['highest_price'] = current_price
                                    _save_positions_unlocked(active_positions)  # BUG-5 FIX: inside positions_lock

                                highest_price = pos.get('highest_price', avg_price)

                                # Tính Phí Giao Dịch
                                fee_rate = 0.001 if pos_market == 'FUTURE' else 0.002
                                fee_usdt = pos['total_amount_coin'] * current_price * fee_rate

                                gross_profit_usdt = (current_price - avg_price) * pos['total_amount_coin']
                                profit_usdt = gross_profit_usdt - fee_usdt
                                profit_pct = profit_usdt / pos['total_amount_usdt']

                                multiplier = leverage if pos_market == 'FUTURE' else 1
                                # SMART DCA LONG
                                last_buy_price = pos.get('last_price', avg_price)
                                if current_price <= last_buy_price * (1 - DCA_PRICE_DROP_PCT) and pos['dca_steps'] < MAX_DCA_STEPS:
                                    dca_step = pos['dca_steps'] + 1
                                    kelly_f = pos.get('kelly_factor', 1.0)
                                    adapt_f = pos.get('adaptive_risk_factor', 1.0)
                                    base_usdt = (balance_spot if pos_market == 'SPOT' else balance_future) * RISK_PER_TRADE_PCT * kelly_f * adapt_f
                                    dca_amount_usdt = base_usdt * (DCA_MULTIPLIER ** dca_step)
                                    dca_amount_coin = dca_amount_usdt / current_price if pos_market == 'SPOT' else (dca_amount_usdt * leverage) / current_price

                                    ex = exchange_spot if pos_market == 'SPOT' else exchange_future
                                    success = place_real_order(ex, symbol, 'buy', dca_amount_coin, pos_market.lower())
                                    if not success:
                                        logging.error(f"❌ [DCA LONG] Thất bại cho {pos_key}, thử lại vòng sau.")
                                        continue  # CRIT-02 FIX

                                    new_total_usdt = pos['total_amount_usdt'] + dca_amount_usdt
                                    new_total_coin = pos['total_amount_coin'] + dca_amount_coin
                                    old_notional = pos['total_amount_coin'] * pos['average_price']
                                    new_notional = dca_amount_coin * current_price
                                    new_avg_price = (old_notional + new_notional) / new_total_coin
                                    new_sl_price = new_avg_price - (current_atr_sl_mult * atr)
                                    new_tp_price = new_avg_price + (current_atr_tp_mult * atr)

                                    logging.info(f"🔄 [DCA LONG {dca_step}] {pos_key} tại {current_price}$. Giá TB: {new_avg_price:.2f}$")
                                    pos['average_price'] = new_avg_price
                                    pos['last_price'] = current_price
                                    pos['total_amount_usdt'] = new_total_usdt
                                    pos['total_amount_coin'] = new_total_coin
                                    pos['sl_price'] = new_sl_price
                                    pos['tp_price'] = new_tp_price
                                    pos['dca_steps'] = dca_step
                                    _save_positions_unlocked(active_positions)  # BUG-5 FIX: inside positions_lock
                                    continue  # CRIT-02 FIX: sau DCA, skip tín hiệu mới

                                # CHỐT LỜI TỪNG PHẦN (SCALE-OUT 50%)
                                pos_tp_price = pos['tp_price']
                                tp1_price = avg_price + (pos_tp_price - avg_price) / 2
                                if current_price >= tp1_price and current_price < pos_tp_price and not pos.get('scaled_out', False):
                                    ex = exchange_spot if pos_market == 'SPOT' else exchange_future
                                    scale_amount = pos['total_amount_coin'] / 2
                                    success = place_real_order(ex, symbol, 'sell', scale_amount, pos_market.lower(), reduce_only=True)
                                    if success:
                                        scale_profit_usdt = (current_price - avg_price) * scale_amount
                                        scale_profit_pct = scale_profit_usdt / (scale_amount * avg_price) if avg_price > 0 else 0
                                        perf_tracker.record_trade(symbol, 'LONG', avg_price, current_price, scale_profit_usdt, scale_profit_pct)
                                        
                                        # HFT FIX: Cập nhật PNL, Kelly và DQN cho lệnh Scale-out
                                        update_daily_pnl(scale_profit_usdt)
                                        risk_manager.record_trade_result(True)
                                        state_array = risk_manager.get_dqn_state(sentiment_score, analysis['macro_trend'], rsi_value, len(active_positions))
                                        risk_manager.update_dqn_reward(state_array, 'BUY', scale_profit_pct * 100)
                                        
                                        pos['total_amount_coin'] /= 2
                                        pos['total_amount_usdt'] /= 2
                                        pos['scaled_out'] = True
                                        pos['sl_price'] = avg_price  # Dịch SL về Hòa Vốn
                                        _save_positions_unlocked(active_positions)  # BUG-5 FIX: inside positions_lock
                                        logging.info(f"💎 [CHỐT TỪNG PHẦN] Đã chốt 50% lệnh {pos_key} tại {current_price}$ (+{scale_profit_usdt:.2f}$). Dịch SL về hòa vốn!")
                                    else:
                                        logging.error(f"❌ [SCALE OUT LONG] Thất bại cho {pos_key}, thử lại vòng sau.")

                                # AGGRESSIVE TRAILING STOP (LONG)
                                profit_atr = (highest_price - avg_price) / atr if atr > 0 else 0
                                updated_sl = False
                                
                                # Lãi > 1.5 ATR -> Kéo SL về hòa vốn + tí xíu phí
                                if profit_atr > 1.5 and pos['sl_price'] < avg_price:
                                    pos['sl_price'] = avg_price + (atr * 0.1)
                                    updated_sl = True
                                    logging.info(f"🛡️ [BREAKEVEN LONG] {pos_key} kéo SL về hòa vốn (Lãi > 1.5 ATR)")
                                
                                # Lãi > 2.0 ATR -> Kéo đuổi gắt (cách đỉnh 1.0 ATR)
                                trailing_stop_price = highest_price - (atr * 1.0)
                                if profit_atr > 2.0 and trailing_stop_price > pos['sl_price']:
                                    pos['sl_price'] = trailing_stop_price
                                    updated_sl = True
                                    logging.info(f"🚀 [HFT TRAILING LONG] {pos_key} kéo SL lên {trailing_stop_price:.4f}$")
                                    
                                if updated_sl:
                                    _save_positions_unlocked(active_positions)

                                # KIỂM TRA ĐÓNG TOÀN BỘ LỆNH (LONG)
                                sl_price = pos['sl_price']
                                tp_price = pos['tp_price']

                                if current_price <= sl_price or current_price >= tp_price:
                                    ex = exchange_spot if pos_market == 'SPOT' else exchange_future
                                    success = place_real_order(ex, symbol, 'sell', pos['total_amount_coin'], pos_market.lower(), reduce_only=True)
                                    if success:
                                        msg = f"🛡️ [ĐÓNG {pos_key}] tại {current_price}$ (Lợi nhuận: {profit_usdt:.2f}$ | {profit_pct*100:.2f}%)"
                                        logging.info(msg)
                                        is_win = profit_usdt > 0
                                        risk_manager.record_trade_result(is_win)
                                        perf_tracker.record_trade(symbol, 'LONG', avg_price, current_price, profit_usdt, profit_pct)
                                        state_array = risk_manager.get_dqn_state(sentiment_score, analysis['macro_trend'], rsi_value, len(active_positions))
                                        q_reward = profit_pct * 100
                                        risk_manager.update_dqn_reward(state_array, 'BUY', q_reward)
                                        if profit_usdt < 0:
                                            rsi = df.iloc[-1].get('RSI', 50)
                                            macd_line = df.iloc[-1].get('MACD_line', 0)
                                            macd_signal = df.iloc[-1].get('MACD_signal', 0)
                                            reflect_on_loss(symbol, 'LONG', avg_price, current_price, profit_usdt, rsi, macd_line, macd_signal)
                                            cooldown_until[symbol] = time.time() + COOLDOWN_SECONDS
                                            logging.info(f"⏸️ [COOLDOWN] {symbol} nghỉ ngơi {COOLDOWN_SECONDS//60} phút sau khi bị stoploss.")
                                        update_daily_pnl(profit_usdt)
                                        keys_to_remove.append(pos_key)
                                    else:
                                        logging.error(f"❌ [CLOSE LONG] Thất bại cho {pos_key}, thử lại vòng sau.")

                            elif pos_type == 'SHORT':
                                if current_price < pos.get('lowest_price', avg_price):
                                    pos['lowest_price'] = current_price
                                    _save_positions_unlocked(active_positions)  # BUG-5 FIX: inside positions_lock

                                lowest_price = pos.get('lowest_price', avg_price)
                                fee_rate = 0.001 if pos_market == 'FUTURE' else 0.002
                                fee_usdt = pos['total_amount_coin'] * current_price * fee_rate
                                gross_profit_usdt = (avg_price - current_price) * pos['total_amount_coin']
                                profit_usdt = gross_profit_usdt - fee_usdt
                                profit_pct = profit_usdt / pos['total_amount_usdt']

                                # SMART DCA SHORT
                                last_sell_price = pos.get('last_price', avg_price)
                                if current_price >= last_sell_price * (1 + DCA_PRICE_DROP_PCT) and pos['dca_steps'] < MAX_DCA_STEPS:
                                    dca_step = pos['dca_steps'] + 1
                                    kelly_f = pos.get('kelly_factor', 1.0)
                                    adapt_f = pos.get('adaptive_risk_factor', 1.0)
                                    base_usdt = balance_future * RISK_PER_TRADE_PCT * kelly_f * adapt_f
                                    dca_amount_usdt = base_usdt * (DCA_MULTIPLIER ** dca_step)
                                    dca_amount_coin = (dca_amount_usdt * leverage) / current_price

                                    success = place_real_order(exchange_future, symbol, 'sell', dca_amount_coin, 'future')
                                    if not success:
                                        logging.error(f"❌ [DCA SHORT] Thất bại cho {pos_key}, thử lại vòng sau.")
                                        continue  # CRIT-02 FIX

                                    new_total_usdt = pos['total_amount_usdt'] + dca_amount_usdt
                                    new_total_coin = pos['total_amount_coin'] + dca_amount_coin
                                    old_notional = pos['total_amount_coin'] * pos['average_price']
                                    new_notional = dca_amount_coin * current_price
                                    new_avg_price = (old_notional + new_notional) / new_total_coin
                                    new_sl_price = new_avg_price + (current_atr_sl_mult * atr)
                                    new_tp_price = new_avg_price - (current_atr_tp_mult * atr)

                                    logging.info(f"🔄 [DCA SHORT {dca_step}] {pos_key} tại {current_price}$. Giá TB: {new_avg_price:.2f}$")
                                    pos['average_price'] = new_avg_price
                                    pos['last_price'] = current_price
                                    pos['total_amount_usdt'] = new_total_usdt
                                    pos['total_amount_coin'] = new_total_coin
                                    pos['sl_price'] = new_sl_price
                                    pos['tp_price'] = new_tp_price
                                    pos['dca_steps'] = dca_step
                                    _save_positions_unlocked(active_positions)  # BUG-5 FIX: inside positions_lock
                                    continue  # CRIT-02 FIX: sau DCA SHORT thành công

                                # CHỐT LỜI TỪNG PHẦN (SCALE-OUT 50%) - SHORT
                                pos_tp_price = pos['tp_price']
                                tp1_price = avg_price - (avg_price - pos_tp_price) / 2
                                if current_price <= tp1_price and current_price > pos_tp_price and not pos.get('scaled_out', False):
                                    scale_amount = pos['total_amount_coin'] / 2
                                    success = place_real_order(exchange_future, symbol, 'buy', scale_amount, 'future', reduce_only=True)
                                    if success:
                                        scale_profit_usdt = (avg_price - current_price) * scale_amount
                                        scale_profit_pct = scale_profit_usdt / (scale_amount * avg_price) if avg_price > 0 else 0
                                        perf_tracker.record_trade(symbol, 'SHORT', avg_price, current_price, scale_profit_usdt, scale_profit_pct)
                                        
                                        # HFT FIX: Cập nhật PNL, Kelly và DQN cho lệnh Scale-out
                                        update_daily_pnl(scale_profit_usdt)
                                        risk_manager.record_trade_result(True)
                                        state_array = risk_manager.get_dqn_state(sentiment_score, analysis['macro_trend'], rsi_value, len(active_positions))
                                        risk_manager.update_dqn_reward(state_array, 'SELL', scale_profit_pct * 100)
                                        
                                        pos['total_amount_coin'] /= 2
                                        pos['total_amount_usdt'] /= 2
                                        pos['scaled_out'] = True
                                        pos['sl_price'] = avg_price  # Dịch SL về Hòa Vốn
                                        _save_positions_unlocked(active_positions)  # BUG-5 FIX: inside positions_lock
                                        logging.info(f"💎 [CHỐT TỪNG PHẦN] Đã chốt 50% lệnh SHORT {pos_key} tại {current_price}$ (+{scale_profit_usdt:.2f}$)!")
                                    else:
                                        logging.error(f"❌ [SCALE OUT SHORT] Thất bại cho {pos_key}, thử lại vòng sau.")

                                # AGGRESSIVE TRAILING STOP (SHORT)
                                profit_atr = (avg_price - lowest_price) / atr if atr > 0 else 0
                                updated_sl = False
                                
                                # Lãi > 1.5 ATR -> Kéo SL về hòa vốn
                                if profit_atr > 1.5 and pos['sl_price'] > avg_price:
                                    pos['sl_price'] = avg_price - (atr * 0.1)
                                    updated_sl = True
                                    logging.info(f"🛡️ [BREAKEVEN SHORT] {pos_key} kéo SL về hòa vốn (Lãi > 1.5 ATR)")
                                
                                # Lãi > 2.0 ATR -> Kéo đuổi gắt (cách đáy 1.0 ATR)
                                trailing_stop_price = lowest_price + (atr * 1.0)
                                if profit_atr > 2.0 and trailing_stop_price < pos['sl_price']:
                                    pos['sl_price'] = trailing_stop_price
                                    updated_sl = True
                                    logging.info(f"🚀 [HFT TRAILING SHORT] {pos_key} kéo SL xuống {trailing_stop_price:.4f}$")
                                    
                                if updated_sl:
                                    _save_positions_unlocked(active_positions)

                                # KIỂM TRA ĐÓNG TOÀN BỘ LỆNH (SHORT)
                                sl_price = pos['sl_price']
                                tp_price = pos['tp_price']

                                if current_price >= sl_price or current_price <= tp_price:
                                    success = place_real_order(exchange_future, symbol, 'buy', pos['total_amount_coin'], 'future', reduce_only=True)
                                    if success:
                                        msg = f"🛡️ [ĐÓNG {pos_key}] tại {current_price}$ (Lợi nhuận: {profit_usdt:.2f}$ | {profit_pct*100:.2f}%)"
                                        logging.info(msg)
                                        is_win = profit_usdt > 0
                                        risk_manager.record_trade_result(is_win)
                                        perf_tracker.record_trade(symbol, 'SHORT', avg_price, current_price, profit_usdt, profit_pct)
                                        state_array = risk_manager.get_dqn_state(sentiment_score, analysis['macro_trend'], rsi_value, len(active_positions))
                                        q_reward = profit_pct * 100
                                        risk_manager.update_dqn_reward(state_array, 'SELL', q_reward)
                                        if profit_usdt < 0:
                                            rsi = df.iloc[-1].get('RSI', 50)
                                            macd_line = df.iloc[-1].get('MACD_line', 0)
                                            macd_signal = df.iloc[-1].get('MACD_signal', 0)
                                            reflect_on_loss(symbol, 'SHORT', avg_price, current_price, profit_usdt, rsi, macd_line, macd_signal)
                                            cooldown_until[symbol] = time.time() + COOLDOWN_SECONDS
                                            logging.info(f"⏸️ [COOLDOWN] {symbol} nghỉ ngơi {COOLDOWN_SECONDS//60} phút sau khi bị stoploss.")
                                        update_daily_pnl(profit_usdt)
                                        keys_to_remove.append(pos_key)
                                    else:
                                        logging.error(f"❌ [CLOSE SHORT] Thất bại cho {pos_key}, thử lại vòng sau.")




                            

                    if keys_to_remove:
                        # BUG-C1 FIX: Đã trong positions_lock (L376) rồi, KHÔNG acquire lại!
                        # Double-locking threading.Lock gây DEADLOCK
                        for k in keys_to_remove:
                            if k in active_positions:
                                del active_positions[k]
                        _save_positions_unlocked(active_positions)  # BUG-5 FIX: inside positions_lock
                        
                    # --- TÌM KẾM CƠ HỘI MỚI ---
                    spot_key = f"{symbol}_SPOT"
                    future_key = f"{symbol}_FUTURE"
                
                    can_open_spot = trade_spot and spot_key not in active_positions
                    can_open_future = trade_futures and future_key not in active_positions
                
                    # COOLDOWN CHECK: Bỏ qua symbol đang trong thời gian hồi chiêu
                    if symbol in cooldown_until and time.time() < cooldown_until[symbol]:
                        remaining = int(cooldown_until[symbol] - time.time())
                        if loop_count % 30 == 0:  # Log mỗi 10 phút
                            logging.info(f"⏸️ {symbol} đang cooldown, còn {remaining//60} phút.")
                        return
                    elif symbol in cooldown_until:
                        del cooldown_until[symbol]  # Hết cooldown, xóa để cho vào lệnh mới
                
                    if (can_open_spot or can_open_future) and today_pnl > -MAX_DAILY_LOSS:
                    
                        if signal == 'BUY':
                            ex_check = exchange_future if can_open_future else exchange_spot
                            is_safe, kelly_factor, risk_reason = risk_manager.assess_risk(ex_check, symbol, signal, ml_prob, sentiment_score, is_extreme_fud, active_positions, analysis['macro_trend'], rsi_value, regime)
                        
                            if not is_safe:
                                logging.info(f"🛡️ Hủy lệnh BUY {symbol}: {risk_reason}")
                                return  # return là đúng ở đây: thoát process_symbol để tiết kiệm tài nguyên (không có positions nào cần quản lý cho symbol này)
                            
                            if not analysis.get('is_groq_approved', False): 
                                logging.info(f"🤖 [GROQ TỪ CHỐI BUY] {symbol}: {analysis.get('groq_reason', 'Không đạt chuẩn AI')}")
                                return  # return đúng ở đây (positions đã được xử lý, chỉ bỏ qua mở mới)
                            
                            sl_price = current_price - (current_atr_sl_mult * atr)
                            tp_price = current_price + (current_atr_tp_mult * atr)
                        
                            # MỞ LỆNH SPOT
                            if can_open_spot:
                                dynamic_trade_amount = balance_spot * RISK_PER_TRADE_PCT * kelly_factor * adaptive_risk_factor
                                amount_coin = dynamic_trade_amount / current_price
                            
                                success = executioner.execute_twap_order(exchange_spot, symbol, 'buy', amount_coin, 'spot', chunks=3)
                            
                                if success:
                                    logging.info(f"🚀 [MỞ SPOT LONG] {symbol} | Vốn: {dynamic_trade_amount:.2f}$ | Quality: {analysis.get('signal_quality', 'N/A')} | Vol: {analysis.get('vol_ratio', 1.0):.1f}x | Lý do: {analysis.get('groq_reason', '')}")
                                    with positions_lock:
                                        active_positions[spot_key] = {
                                            'type': 'LONG',
                                            'average_price': current_price, 'last_price': current_price, 'highest_price': current_price,
                                            'sl_price': sl_price, 'tp_price': tp_price,
                                            'total_amount_usdt': dynamic_trade_amount, 'total_amount_coin': amount_coin,
                                            'dca_steps': 0, 'scaled_out': False, 'real_order': True,  # IMPR-4 FIX: thêm scaled_out
                                            'kelly_factor': kelly_factor, 'adaptive_risk_factor': adaptive_risk_factor
                                        }
                                        _save_positions_unlocked(active_positions)
                            
                            # MỞ LỆNH FUTURES LONG
                            if can_open_future:
                                dynamic_trade_amount = balance_future * RISK_PER_TRADE_PCT * kelly_factor * adaptive_risk_factor
                                amount_coin = (dynamic_trade_amount * leverage) / current_price
                            
                                success = executioner.execute_twap_order(exchange_future, symbol, 'buy', amount_coin, 'future', chunks=3)
                            
                                if success:
                                    logging.info(f"🚀 [MỞ FUTURE LONG] {symbol} (x{leverage}) | Vốn: {dynamic_trade_amount:.2f}$ | Lý do: {analysis.get('groq_reason', '')}")
                                    with positions_lock:
                                        active_positions[future_key] = {
                                            'type': 'LONG',
                                            'average_price': current_price, 'last_price': current_price, 'highest_price': current_price,
                                            'sl_price': sl_price, 'tp_price': tp_price,
                                            'total_amount_usdt': dynamic_trade_amount, 'total_amount_coin': amount_coin,
                                            'dca_steps': 0, 'scaled_out': False, 'real_order': True,  # H3 FIX: thêm scaled_out
                                            'kelly_factor': kelly_factor, 'adaptive_risk_factor': adaptive_risk_factor
                                        }
                                        _save_positions_unlocked(active_positions)
                        elif signal == 'SELL' and can_open_future:
                            is_safe, kelly_factor, risk_reason = risk_manager.assess_risk(exchange_future, symbol, signal, ml_prob, sentiment_score, is_extreme_fud, active_positions, analysis['macro_trend'], rsi_value, regime)
                        
                            if not is_safe:
                                logging.info(f"🛡️ Hủy lệnh SHORT {symbol}: {risk_reason}")
                                return
                            
                            if not analysis.get('is_groq_approved', False): 
                                logging.info(f"🤖 [GROQ TỪ CHỐI SHORT] {symbol}: {analysis.get('groq_reason', 'Không đạt chuẩn AI')}")
                                return  # return đúng ở đây (positions đã được xử lý)
                            
                            sl_price = current_price + (current_atr_sl_mult * atr)
                            tp_price = current_price - (current_atr_tp_mult * atr)
                        
                            dynamic_trade_amount = balance_future * RISK_PER_TRADE_PCT * kelly_factor * adaptive_risk_factor
                            amount_coin = (dynamic_trade_amount * leverage) / current_price
                        
                            # MỞ LỆNH THẬT SHORT TWAP
                            success = executioner.execute_twap_order(exchange_future, symbol, 'sell', amount_coin, 'future', chunks=3)
                        
                            if success:
                                logging.info(f"📉 [MỞ FUTURE SHORT] {symbol} (x{leverage}) | Vốn: {dynamic_trade_amount:.2f}$ | Lý do: {analysis.get('groq_reason', '')}")
                                with positions_lock:
                                    active_positions[future_key] = {
                                        'type': 'SHORT',
                                        'average_price': current_price, 'last_price': current_price, 'lowest_price': current_price,
                                        'sl_price': sl_price, 'tp_price': tp_price,
                                        'total_amount_usdt': dynamic_trade_amount, 'total_amount_coin': amount_coin,
                                        'dca_steps': 0, 'scaled_out': False, 'real_order': True,  # BUG-M1 FIX: thêm scaled_out
                                        'kelly_factor': kelly_factor, 'adaptive_risk_factor': adaptive_risk_factor
                                    }
                                    _save_positions_unlocked(active_positions)
                    

            # Chạy đa luồng cho các symbol
            with ThreadPoolExecutor(max_workers=min(4, len(SYMBOLS))) as executor:
                futures = []
                for sym in SYMBOLS:
                    futures.append(executor.submit(process_symbol, sym))
                    time.sleep(0.1) # Jitter: Tránh 4 luồng xuất phát cùng 1 mili-giây
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as e:
                        logging.error(f"⚠️ Lỗi khi xử lý 1 cặp coin: {e}")
                        logging.error(traceback.format_exc())
            
            loop_count += 1
            
            # ADAPTIVE: Snapshot equity mỗi 10 phút
            if now - last_perf_snapshot_time >= 600:
                perf_tracker.record_equity_snapshot(total_equity)
                last_perf_snapshot_time = now
            
            if loop_count % 30 == 0:
                tinh_trang = "Bình thường"
                if "Fear" in sentiment_status: tinh_trang = "Sợ hãi"
                if "Extreme Fear" in sentiment_status: tinh_trang = "Cực kỳ hoảng loạn"
                if "Greed" in sentiment_status: tinh_trang = "Tham lam"
                if "Extreme Greed" in sentiment_status: tinh_trang = "Cực kỳ tham lam"
                
                # PERFORMANCE SNAPSHOT
                perf_summary = perf_tracker.get_performance_summary()
                logging.info(
                    f"📡 Radar đang quét ngầm... | Gồng: {len(active_positions)} lệnh | "
                    f"Spot: {balance_spot:.0f}$ | Futures: {balance_future:.0f}$ | "
                    f"Win Rate: {perf_summary['win_rate']:.0%} | "
                    f"Sharpe: {perf_summary['sharpe_ratio']:.2f} | "
                    f"Streak: {perf_summary['streak']:+d}"
                )
            time.sleep(20)
            
        except Exception as e:
            logging.error(f"⚠️ [LOI] Bot gặp sự cố: {e}")
            logging.error(traceback.format_exc())
            time.sleep(10)

if __name__ == "__main__":
    run_bot()

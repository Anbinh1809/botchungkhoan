import pandas as pd
from ta.trend import MACD
from ta.momentum import RSIIndicator
from ta.volatility import AverageTrueRange
import logging

def run_auto_optimization(exchange, symbol, timeframe='5m', limit=1000):
    """
    Chạy mô phỏng 1000 nến quá khứ để tìm ra bộ thông số tối ưu nhất
    cho tình hình thị trường hiện tại.
    Trả về: dictionary {'ATR_MULTIPLIER': float, 'RSI_THRESH': int}
    """
    logging.info(f"🔬 Bắt đầu quá trình Tự Động Tối Ưu Hóa (Auto-Optimization) cho {symbol}...")
    try:
        bars = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
        df = pd.DataFrame(bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        
        atr_multipliers = [1.0, 1.2, 1.5, 1.8, 2.0]
        rsi_thresholds = [65, 70, 75, 80]
        
        best_profit = -9999
        # Mặc định trả về thông số tiêu chuẩn nếu có lỗi
        best_params = {'ATR_MULTIPLIER': 1.5, 'RSI_THRESH': 70}
        
        for atr_mult in atr_multipliers:
            for rsi_thresh in rsi_thresholds:
                df_sim = df.copy()
                macd = MACD(close=df_sim['close'])
                df_sim['MACD_line'] = macd.macd()
                df_sim['MACD_signal'] = macd.macd_signal()
                df_sim['RSI'] = RSIIndicator(close=df_sim['close'], window=14).rsi()
                df_sim['ATR'] = AverageTrueRange(high=df_sim['high'], low=df_sim['low'], close=df_sim['close'], window=14).average_true_range()
                
                in_position = False
                position_type = None
                entry_price = 0
                sl_price = 0
                tp_price = 0
                profit_pct = 0
                
                for i in range(35, len(df_sim) - 1):
                    curr = df_sim.iloc[i]
                    prev = df_sim.iloc[i-1]
                    next_candle = df_sim.iloc[i+1]
                    
                    if not in_position:
                        macd_cross_up = prev['MACD_line'] <= prev['MACD_signal'] and curr['MACD_line'] > curr['MACD_signal']
                        macd_cross_down = prev['MACD_line'] >= prev['MACD_signal'] and curr['MACD_line'] < curr['MACD_signal']
                        
                        if macd_cross_up and curr['RSI'] < rsi_thresh:
                            in_position = True
                            position_type = 'LONG'
                            entry_price = next_candle['open'] # Realistic entry at next open
                            sl_price = entry_price - (atr_mult * curr['ATR'])
                            tp_price = entry_price + ((atr_mult * 2.0) * curr['ATR']) 
                        elif macd_cross_down and curr['RSI'] > (100 - rsi_thresh):
                            in_position = True
                            position_type = 'SHORT'
                            entry_price = next_candle['open']
                            sl_price = entry_price + (atr_mult * curr['ATR'])
                            tp_price = entry_price - ((atr_mult * 2.0) * curr['ATR'])
                    else:
                        if position_type == 'LONG':
                            if next_candle['low'] <= sl_price:
                                profit_pct -= (entry_price - sl_price) / entry_price
                                in_position = False
                            elif next_candle['high'] >= tp_price:
                                profit_pct += (tp_price - entry_price) / entry_price
                                in_position = False
                        elif position_type == 'SHORT':
                            if next_candle['high'] >= sl_price:
                                profit_pct -= (sl_price - entry_price) / entry_price
                                in_position = False
                            elif next_candle['low'] <= tp_price:
                                profit_pct += (entry_price - tp_price) / entry_price
                                in_position = False
                
                if profit_pct > best_profit:
                    best_profit = profit_pct
                    best_params = {'ATR_MULTIPLIER': atr_mult, 'RSI_THRESH': rsi_thresh}

        logging.info(f"✅ Hoàn tất Tối Ưu. Lợi nhuận mô phỏng: {best_profit*100:.2f}%. Bộ thông số vàng: {best_params}")
        return best_params
        
    except Exception as e:
        logging.error(f"Lỗi khi chạy Auto-Optimization: {e}")
        return {'ATR_MULTIPLIER': 1.5, 'RSI_THRESH': 70}

if __name__ == "__main__":
    # Test độc lập
    import ccxt
    ex = ccxt.binance()
    res = run_auto_optimization(ex, 'BTC/USDT')
    print(res)

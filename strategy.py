import numpy as np
from ta.trend import SMAIndicator, MACD, ADXIndicator
from ta.momentum import RSIIndicator, StochRSIIndicator
from ta.volatility import AverageTrueRange, BollingerBands
import logging


def check_macro_trend(df):
    if len(df) < 200:
        return 'UNKNOWN'

    df['SMA_50'] = SMAIndicator(close=df['close'], window=50).sma_indicator()
    df['SMA_200'] = SMAIndicator(close=df['close'], window=200).sma_indicator()

    # FIX REPAINTING: Sử dụng nến đã đóng
    last_row = df.iloc[-2]
    if last_row['SMA_50'] > last_row['SMA_200']:
        return 'UPTREND'
    elif last_row['SMA_50'] < last_row['SMA_200']:
        return 'DOWNTREND'

    return 'SIDEWAY'


def calculate_vwap(df):
    """
    Tính Volume Weighted Average Price (VWAP).
    VWAP cho biết giá trung bình có trọng số khối lượng — vùng giá "hợp lý" của thị trường.
    """
    typical_price = (df['high'] + df['low'] + df['close']) / 3
    cumulative_tp_vol = (typical_price * df['volume']).cumsum()
    cumulative_vol = df['volume'].cumsum()

    # Tránh chia cho 0
    vwap = cumulative_tp_vol / cumulative_vol.replace(0, np.nan)
    return vwap.fillna(typical_price)


def detect_volume_spike(df, lookback=20, spike_multiplier=2.0):
    """
    Phát hiện Volume đột biến (Volume Spike).
    Nếu volume hiện tại > 2x trung bình 20 nến → Tín hiệu xác nhận mạnh.
    """
    avg_volume = df['volume'].rolling(window=lookback).mean()
    # FIX REPAINTING: Sử dụng volume của nến đã đóng
    current_volume = df['volume'].iloc[-2]
    avg_vol = avg_volume.iloc[-2]

    if avg_vol and avg_vol > 0:
        return current_volume > (
            avg_vol * spike_multiplier), current_volume / avg_vol
    return False, 1.0


def compute_indicators(df):
    required_columns = {
        'RSI', 'StochRSI_K', 'StochRSI_D', 'MACD_line', 'MACD_signal',
        'MACD_hist', 'ADX', 'ATR', 'VWAP', 'BB_upper', 'BB_lower',
        'BB_middle', 'avg_volume',
    }
    if required_columns.issubset(df.columns):
        return df

    df['RSI'] = RSIIndicator(close=df['close'], window=14).rsi()
    
    stoch_rsi = StochRSIIndicator(close=df['close'], window=14, smooth1=3, smooth2=3)
    df['StochRSI_K'] = stoch_rsi.stochrsi_k()
    df['StochRSI_D'] = stoch_rsi.stochrsi_d()

    macd = MACD(close=df['close'])
    df['MACD_line'] = macd.macd()
    df['MACD_signal'] = macd.macd_signal()
    df['MACD_hist'] = macd.macd_diff()

    adx_indicator = ADXIndicator(
        high=df['high'],
        low=df['low'],
        close=df['close'],
        window=14)
    df['ADX'] = adx_indicator.adx()

    atr_indicator = AverageTrueRange(
        high=df['high'],
        low=df['low'],
        close=df['close'],
        window=14)
    df['ATR'] = atr_indicator.average_true_range()

    # VWAP (Volume Weighted Average Price)
    df['VWAP'] = calculate_vwap(df)

    # Bollinger Bands
    bb = BollingerBands(close=df['close'], window=20, window_dev=2)
    df['BB_upper'] = bb.bollinger_hband()
    df['BB_lower'] = bb.bollinger_lband()
    df['BB_middle'] = bb.bollinger_mavg()
    
    # Volume avg
    df['avg_volume'] = df['volume'].rolling(window=20).mean()

    return df

def check_buy_sell_signals(df, rsi_thresh=70, compute_inds=True):
    # Kiểm tra độ dài TRƯỚC khi tính indicators (tránh crash TA library)
    if len(df) < 35:
        return {'signal': 'HOLD', 'atr': 0, 'quality': 'LOW', 'vol_ratio': 1.0}

    if compute_inds:
        df = compute_indicators(df)



    # FIX REPAINTING: Sử dụng nến đã đóng hoàn toàn (iloc[-2]) thay vì nến
    # đang chạy (iloc[-1])
    last_row = df.iloc[-2]
    prev_row = df.iloc[-3]
    atr_val = last_row['ATR']
    
    # HFT SCALPING FIX: Hạ mốc ADX xuống 15 để bắt tín hiệu sớm hơn
    trend_is_strong = last_row['ADX'] > 15
    
    macd_bullish = last_row['MACD_line'] > last_row['MACD_signal']
    macd_bearish = last_row['MACD_line'] < last_row['MACD_signal']

    # VWAP FILTER
    price_above_vwap = last_row['close'] > last_row['VWAP']
    price_below_vwap = last_row['close'] < last_row['VWAP']

    # VOLUME SPIKE: Hạ mốc xác nhận xuống 1.5x để ra tín hiệu nhanh hơn
    current_volume = df['volume'].iloc[-2]
    avg_vol = df['avg_volume'].iloc[-2] if 'avg_volume' in df.columns else df['volume'].rolling(window=20).mean().iloc[-2]
    if avg_vol and avg_vol > 0:
        has_volume_spike, vol_ratio = current_volume > (avg_vol * 1.5), current_volume / avg_vol
    else:
        has_volume_spike, vol_ratio = False, 1.0

    macd_hist_increasing = len(df) >= 4 and df['MACD_hist'].iloc[-2] > df['MACD_hist'].iloc[-3]
    macd_hist_decreasing = len(df) >= 4 and df['MACD_hist'].iloc[-2] < df['MACD_hist'].iloc[-3]
    
    # HFT SCALPING FIX: Thêm StochRSI để bắt đáy đỉnh
    stoch_bullish_cross = last_row['StochRSI_K'] > last_row['StochRSI_D'] and last_row['StochRSI_K'] < 0.20
    stoch_bearish_cross = last_row['StochRSI_K'] < last_row['StochRSI_D'] and last_row['StochRSI_K'] > 0.80

    if trend_is_strong:
        # BUY SIGNAL: Kết hợp StochRSI hoặc MACD truyền thống
        if (macd_bullish and last_row['RSI'] < rsi_thresh) or stoch_bullish_cross:
            if price_above_vwap or (has_volume_spike and macd_hist_increasing):
                quality = 'HIGH' if (price_above_vwap and has_volume_spike and stoch_bullish_cross) else 'MEDIUM'
                logging.info(f"📈 [SCALPING LÕI] BUY | RSI: {last_row['RSI']:.1f} | ADX: {last_row['ADX']:.1f} | Vol: {vol_ratio:.1f}x | StochK: {last_row.get('StochRSI_K',0):.2f}")
                return {'signal': 'BUY', 'atr': atr_val, 'quality': quality, 'vol_ratio': vol_ratio}

        # SELL SIGNAL: Kết hợp StochRSI hoặc MACD truyền thống
        if (macd_bearish and last_row['RSI'] > (100 - rsi_thresh)) or stoch_bearish_cross:
            if price_below_vwap or (has_volume_spike and macd_hist_decreasing):
                quality = 'HIGH' if (price_below_vwap and has_volume_spike and stoch_bearish_cross) else 'MEDIUM'
                logging.info(f"📉 [SCALPING LÕI] SELL | RSI: {last_row['RSI']:.1f} | ADX: {last_row['ADX']:.1f} | Vol: {vol_ratio:.1f}x | StochK: {last_row.get('StochRSI_K',0):.2f}")
                return {'signal': 'SELL', 'atr': atr_val, 'quality': quality, 'vol_ratio': vol_ratio}

    return {'signal': 'HOLD', 'atr': atr_val, 'quality': 'LOW', 'vol_ratio': vol_ratio}


def check_whale_walls(exchange, symbol, limit=50):
    """
    Quét Sổ Lệnh (Order Book) thời gian thực để tìm tường Mua/Bán của Cá Mập.
    """
    try:
        try:
            markets = exchange.markets
        except AttributeError:
            markets = None
        if isinstance(markets, dict) and markets and symbol not in markets:
            return 'NEUTRAL'
        order_book = exchange.fetch_order_book(symbol, limit=limit)
        bids = order_book['bids']
        asks = order_book['asks']

        total_bid_vol = sum([bid[1] for bid in bids])
        total_ask_vol = sum([ask[1] for ask in asks])

        if total_bid_vol == 0 or total_ask_vol == 0:
            return 'NEUTRAL'

        ratio = total_bid_vol / total_ask_vol

        if ratio > 2.5:
            return 'WHALE_BUY'  # Khối lượng chờ mua gấp 2.5 lần khối lượng chờ bán
        elif ratio < 0.4:
            return 'WHALE_SELL'  # Khối lượng chờ bán gấp 2.5 lần khối lượng chờ mua

        return 'NEUTRAL'
    except Exception as e:
        logging.error(f"Lỗi quét Order Book {symbol}: {e}")
        return 'NEUTRAL'

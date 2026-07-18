import logging
import math
from ta.trend import ADXIndicator

def detect_market_regime(df):
    """
    Nhận diện chế độ thị trường (Market Regime Detection).
    Sử dụng ADX (sức mạnh xu hướng) và ATR (biến động) để phân loại:
    - TRENDING: Xu hướng rõ ràng (ADX > 25, Volatility vừa phải)
    - MEAN_REVERTING: Đi ngang / Sideway (ADX < 25)
    - HIGH_VOLATILITY: Biến động dữ dội (ADX > 25 và Volatility cực cao)
    """
    if len(df) < 30:
        return 'UNKNOWN'
        
    try:
        # 1. Tính ADX để đo sức mạnh xu hướng (sử dụng nến đã đóng)
        adx_indicator = ADXIndicator(high=df['high'], low=df['low'], close=df['close'], window=14)
        adx = float(adx_indicator.adx().iloc[-2])
        
        # 2. Tính Volatility (Dựa trên độ lệch chuẩn của giá so với SMA)
        sma = df['close'].rolling(20).mean()
        volatility = (df['close'].rolling(20).std() / sma) * 100
        current_vol = float(volatility.iloc[-2])
        if not math.isfinite(adx) or not math.isfinite(current_vol):
            return 'UNKNOWN'
        
        # 3. Phân loại Regime
        if adx > 25:
            if current_vol > 1.5:  # Biến động giá > 1.5% trong khung thời gian ngắn
                return 'HIGH_VOLATILITY'
            return 'TRENDING'
        else:
            return 'MEAN_REVERTING'
    except Exception as e:
        logging.error(f"⚠️ Lỗi phân tích Regime: {e}")
        return 'UNKNOWN'

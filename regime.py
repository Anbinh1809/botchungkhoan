import logging
import math

from ta.trend import ADXIndicator
from ta.volatility import AverageTrueRange


def _finite(value, default=0.0):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def get_market_regime_snapshot(df):
    """Return a closed-candle regime snapshot for gating and observability."""
    base = {
        'regime': 'UNKNOWN',
        'direction': 'UNKNOWN',
        'confidence': 0.0,
        'adx': 0.0,
        'atr_pct': 0.0,
        'vol_ratio': 1.0,
        'trend_slope_pct': 0.0,
    }
    if df is None or len(df) < 35:
        return base

    try:
        frame = df.copy()
        adx = ADXIndicator(
            high=frame['high'],
            low=frame['low'],
            close=frame['close'],
            window=14,
        ).adx()
        atr = AverageTrueRange(
            high=frame['high'],
            low=frame['low'],
            close=frame['close'],
            window=14,
        ).average_true_range()
        closed_index = -2
        close = _finite(frame['close'].iloc[closed_index])
        adx_value = _finite(adx.iloc[closed_index], math.nan)
        atr_value = _finite(atr.iloc[closed_index], math.nan)
        if close <= 0 or not all(math.isfinite(value) for value in (adx_value, atr_value)):
            return base

        atr_pct = atr_value / close * 100.0
        volume_window = frame['volume'].iloc[:-1].tail(20)
        current_volume = _finite(volume_window.iloc[-1], 0.0) if len(volume_window) else 0.0
        average_volume = _finite(volume_window.mean(), 0.0)
        vol_ratio = current_volume / average_volume if average_volume > 0 else 1.0

        closes = frame['close'].iloc[:-1]
        lookback_close = _finite(closes.iloc[-21], close) if len(closes) >= 21 else close
        trend_slope_pct = (close / lookback_close - 1.0) * 100.0 if lookback_close > 0 else 0.0
        sma_fast = _finite(closes.tail(20).mean(), close)
        sma_slow = _finite(closes.tail(50).mean(), close)
        if sma_fast > sma_slow * 1.001 or trend_slope_pct > 0.25:
            direction = 'UPTREND'
        elif sma_fast < sma_slow * 0.999 or trend_slope_pct < -0.25:
            direction = 'DOWNTREND'
        else:
            direction = 'SIDEWAY'

        if adx_value >= 25 and atr_pct >= 2.0:
            regime = 'HIGH_VOLATILITY'
        elif adx_value >= 25:
            regime = 'TRENDING'
        elif adx_value <= 18:
            regime = 'MEAN_REVERTING'
        else:
            regime = 'TRANSITIONAL'

        confidence = min(
            1.0,
            max(
                0.0,
                0.5 * min(adx_value / 35.0, 1.0)
                + 0.5 * min(abs(trend_slope_pct) / 2.0, 1.0),
            ),
        )
        return {
            'regime': regime,
            'direction': direction,
            'confidence': round(confidence, 6),
            'adx': round(adx_value, 6),
            'atr_pct': round(atr_pct, 6),
            'vol_ratio': round(max(0.0, vol_ratio), 6),
            'trend_slope_pct': round(trend_slope_pct, 6),
        }
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as exc:
        logging.debug("Could not calculate market regime snapshot: %s", exc)
        return base


def detect_market_regime(df):
    """Backward-compatible regime label used by adaptive tuning."""
    return get_market_regime_snapshot(df).get('regime', 'UNKNOWN')

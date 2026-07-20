import traceback
import ccxt
import time
import pandas as pd
import sys
import json
import os
import logging
import math
import random
import tempfile
from logging.handlers import RotatingFileHandler
import threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from config import (API_KEY, SECRET_KEY, SYMBOLS, TIMEFRAME, RISK_PER_TRADE_PCT, 
                    MAX_DAILY_LOSS, ATR_SL_MULTIPLIER, ATR_TP_MULTIPLIER, 
                    MAX_DCA_STEPS, DCA_PRICE_DROP_PCT, DCA_MULTIPLIER, MAX_LEVERAGE,
                    DCA_ENABLED, EFFECTIVE_MAX_LEVERAGE,
                    PAPER_TRADING, LIVE_TRADING_ACKNOWLEDGED, EXCHANGE_TIMEOUT_MS,
                    MAX_EQUITY_DRAWDOWN_PCT, MAX_CONSECUTIVE_LOSSES,
                    MAX_PORTFOLIO_RISK_PCT, MIN_AVG_QUOTE_VOLUME_USDT,
                    LIQUIDITY_LOOKBACK_CANDLES, get_supported_symbols,
                    FUTURES_SYMBOL_ALIASES,
                    get_futures_leverage_overview,
                    record_binance_futures_leverage_tiers, to_binance_usdm_symbol,
                    resolve_exchange_symbol,
                    SKYNET_EVOLUTION_ENABLED, ENTRY_ROUND_TRIP_COST_PCT)
from agents import (
    AnalystAgent,
    RiskManagerAgent,
    ExecutionerAgent,
    OrderExecutionResult,
    calculate_expected_value,
)
from backtest import run_walk_forward_optimization
from ml_model import train_online_model
from sentiment import get_fear_and_greed_index
from memory import reflect_on_loss
from regime import detect_market_regime, get_market_regime_snapshot
from adaptive_learning import (
    ADAPTIVE_HISTORY_FILE,
    DecisionFunnel,
    PERFORMANCE_FILE,
    AdaptiveParameterTuner,
    PerformanceTracker,
    get_paper_readiness_snapshot,
)
from instance_lock import ProcessInstanceLock, remove_heartbeat, write_heartbeat
from runtime_metrics import runtime_metrics
from paper_ledger import repair_known_paper_ledger
from shadow_ledger import ShadowTradingLedger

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
INSTANCE_LOCK_FILE = 'bot_instance.lock'
HEARTBEAT_FILE = 'bot_heartbeat.json'
RISK_GUARD_STATE_FILE = 'risk_guard_state.json'

file_lock = threading.Lock()
# CRIT-03 FIX: Lock riêng bảo vệ active_positions dict khỏi race condition
# khi ThreadPoolExecutor chạy song song nhiều symbol
positions_lock = threading.RLock()
DEFAULT_SETTINGS = {"trade_spot": True, "trade_futures": False, "leverage": 10}
PAPER_STARTING_BALANCE = 1000.0
paper_mark_prices = {}
paper_mark_lock = threading.RLock()

# Keep the hot path responsive without reusing stale prices.  Current prices
# come from one batched ticker request per scan, while candle data can safely
# be reused until the next refresh window.
OHLCV_CACHE_TTLS = {
    # A 5m candle does not change its closed-candle indicators every scan.
    # Keep live prices uncached via fetch_current_prices(), while reusing the
    # candle frame long enough to avoid refetching it every ~10s scan cycle.
    '5m': 30.0,
    '1h': 300.0,
}
MAX_OHLCV_CACHE_ENTRIES = 256
EXCHANGE_RETRY_ATTEMPTS = 2
EXCHANGE_RETRY_BASE_DELAY_SECONDS = 0.15
OHLCV_COLUMNS = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
_ohlcv_cache = {}
_ohlcv_cache_lock = threading.RLock()
SCAN_INTERVAL_SECONDS = 8.0
SYMBOL_SUBMISSION_JITTER_SECONDS = 0.02


def _finite_number(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _risk_gate_reason(risk_reason):
    """Map risk-manager diagnostics to one stable decision-funnel gate."""
    text = str(risk_reason or "").upper()
    if "EXPECTED_VALUE_VETO" in text:
        return "expected_value_veto"
    if "VETO" in text:
        return "fud_veto"
    return "risk_rejected"


def _is_retryable_exchange_error(error):
    """Retry only transient network/rate-limit failures, never bad symbols."""
    retryable_types = tuple(
        error_type
        for error_type in (
            getattr(ccxt, "NetworkError", None),
            getattr(ccxt, "RequestTimeout", None),
            getattr(ccxt, "RateLimitExceeded", None),
        )
        if isinstance(error_type, type)
    )
    if retryable_types and isinstance(error, retryable_types):
        return True
    message = str(error or "").lower()
    return any(
        marker in message
        for marker in (
            "429",
            "rate limit",
            "timeout",
            "timed out",
            "connection reset",
            "temporarily unavailable",
        )
    )


def _exchange_retry_delay(attempt):
    """Bound retry delay so one bad endpoint cannot stall the scan loop."""
    base = EXCHANGE_RETRY_BASE_DELAY_SECONDS * (2 ** max(0, int(attempt)))
    return min(0.75, base + random.uniform(0.0, 0.05))


def _sanitize_ohlcv_payload(bars):
    """Drop malformed, non-finite and duplicate candles before caching."""
    try:
        frame = pd.DataFrame([] if bars is None else bars, columns=OHLCV_COLUMNS)
    except (TypeError, ValueError):
        return pd.DataFrame(columns=OHLCV_COLUMNS)
    if frame.empty:
        return frame
    raw_timestamp = frame['timestamp']
    frame['timestamp'] = pd.to_datetime(raw_timestamp, unit='ms', errors='coerce')
    if frame['timestamp'].isna().all():
        frame['timestamp'] = pd.to_datetime(raw_timestamp, errors='coerce')
    for column in OHLCV_COLUMNS[1:]:
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=OHLCV_COLUMNS)
    frame = frame[
        (frame['open'] > 0)
        & (frame['high'] > 0)
        & (frame['low'] > 0)
        & (frame['close'] > 0)
        & (frame['volume'] >= 0)
    ]
    return (
        frame.sort_values('timestamp')
        .drop_duplicates(subset=['timestamp'], keep='last')
        .reset_index(drop=True)
    )


def _setting_bool(value, default=False):
    """Accept JSON booleans without treating the string ``'false'`` as true."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    return default


def _live_trading_start_allowed():
    """Refuse a live process until Paper evidence and manual acknowledgement exist."""
    if PAPER_TRADING:
        return True
    if not LIVE_TRADING_ACKNOWLEDGED:
        logging.critical(
            "Live trading is locked: set LIVE_TRADING_ACK only after a manual Paper review."
        )
        return False
    readiness = get_paper_readiness_snapshot()
    if not readiness.get("all_criteria_met"):
        logging.critical(
            "Live trading is blocked by the Paper readiness checklist (%s/%s passed).",
            readiness.get("passed_criteria", 0),
            readiness.get("total_criteria", 0),
        )
        return False
    return True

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
            _write_json_atomic(data, file_path)
        except Exception as e:
            logging.error(f"⚠️ Lỗi lưu file {file_path}: {e}")


def _write_json_atomic(data, file_path):
    temp_path = None
    try:
        fd, temp_path = tempfile.mkstemp(
            dir=os.path.dirname(os.path.abspath(file_path)),
            prefix='.bot-state-',
            suffix='.json.tmp',
        )
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False, cls=NumpyEncoder, allow_nan=False)
        os.replace(temp_path, file_path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def load_positions():
    positions = load_json(POSITIONS_FILE)
    if not isinstance(positions, dict):
        logging.error("⚠️ positions.json phải là một object JSON; bỏ qua trạng thái không hợp lệ.")
        return {}
    valid_positions = {
        key: value
        for key, value in positions.items()
        if isinstance(key, str)
        and len(key.rsplit('_', 1)) == 2
        and bool(key.rsplit('_', 1)[0])
        and key.rsplit('_', 1)[1] in {'SPOT', 'FUTURE'}
        and isinstance(value, dict)
    }
    if len(valid_positions) != len(positions):
        logging.error("⚠️ Bỏ qua bản ghi position không hợp lệ để bot không bị dừng toàn bộ.")
    return valid_positions


def save_positions(positions): save_json(positions, POSITIONS_FILE)

def _save_positions_unlocked(positions):
    """Save positions while holding ``positions_lock`` without taking ``file_lock``."""
    try:
        _write_json_atomic(positions, POSITIONS_FILE)
    except Exception as e:
        logging.error(f"⚠️ Lỗi lưu positions (unlocked): {e}")


def _position_leverage(position, fallback_leverage, leverage_cap=MAX_LEVERAGE):
    """Prefer stored leverage and infer it for legacy Futures positions when possible."""
    try:
        cap = max(1, min(MAX_LEVERAGE, int(leverage_cap)))
    except (TypeError, ValueError):
        cap = MAX_LEVERAGE
    try:
        stored_leverage = int(position.get('leverage'))
        return max(1, min(cap, stored_leverage))
    except (AttributeError, TypeError, ValueError):
        pass

    try:
        margin = float(position.get('total_amount_usdt') or 0)
        notional = float(position.get('total_amount_coin') or 0) * float(position.get('average_price') or 0)
        if margin > 0 and notional > 0:
            return max(1, min(cap, int(round(notional / margin))))
    except (AttributeError, TypeError, ValueError):
        pass

    try:
        return max(1, min(cap, int(fallback_leverage)))
    except (TypeError, ValueError):
        return 1


def _load_risk_guard_state():
    """Load only finite, non-secret risk guard state across restarts."""
    payload = load_json(RISK_GUARD_STATE_FILE)
    if not isinstance(payload, dict):
        payload = {}
    return {
        'date': str(payload.get('date') or datetime.now().strftime('%Y-%m-%d')),
        'peak_equity': max(0.0, _finite_number(payload.get('peak_equity'), PAPER_STARTING_BALANCE)),
        'halt_reason': str(payload.get('halt_reason') or '')[:160],
        'updated_at': _finite_number(payload.get('updated_at'), 0.0),
    }


def _save_risk_guard_state(state):
    if not isinstance(state, dict):
        return
    safe_state = {
        'schema_version': 1,
        'date': str(state.get('date') or datetime.now().strftime('%Y-%m-%d')),
        'peak_equity': max(0.0, _finite_number(state.get('peak_equity'))),
        'halt_reason': str(state.get('halt_reason') or '')[:160],
        'updated_at': time.time(),
    }
    save_json(safe_state, RISK_GUARD_STATE_FILE)


def _assess_liquidity(df):
    """Return a conservative quote-volume check using closed candles only."""
    if not isinstance(df, pd.DataFrame) or len(df) < LIQUIDITY_LOOKBACK_CANDLES + 2:
        return False, 0.0, 'not_enough_closed_candles'
    try:
        closed = df.iloc[-(LIQUIDITY_LOOKBACK_CANDLES + 1):-1]
        quote_volume = pd.to_numeric(closed['close'], errors='coerce') * pd.to_numeric(
            closed['volume'], errors='coerce'
        )
        values = quote_volume.replace([np.inf, -np.inf], np.nan).dropna()
        values = values[values > 0]
        if len(values) < max(4, LIQUIDITY_LOOKBACK_CANDLES // 2):
            return False, 0.0, 'invalid_quote_volume'
        average_quote_volume = float(values.mean())
        if not math.isfinite(average_quote_volume):
            return False, 0.0, 'non_finite_quote_volume'
        if average_quote_volume < MIN_AVG_QUOTE_VOLUME_USDT:
            return False, average_quote_volume, 'below_minimum_quote_volume'
        return True, average_quote_volume, 'ok'
    except (KeyError, TypeError, ValueError):
        return False, 0.0, 'missing_volume_columns'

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
                loaded_pnl = json.load(f)
            _pnl_cache = loaded_pnl if isinstance(loaded_pnl, dict) else {}
            _pnl_last_mtime = mtime
        return _pnl_cache
    except Exception:
        return _pnl_cache if _pnl_cache is not None else {}

def update_daily_pnl(profit_usdt):
    profit_usdt = _finite_number(profit_usdt, math.nan)
    if not math.isfinite(profit_usdt):
        logging.error("Ignoring non-finite realized PnL update")
        return get_daily_pnl()
    with file_lock:
        today_str = datetime.now().strftime('%Y-%m-%d')
        pnl_data = _load_pnl_cached()
        pnl_data[today_str] = _finite_number(pnl_data.get(today_str), 0.0)
        pnl_data[today_str] += profit_usdt
        
        try:
            _write_json_atomic(pnl_data, PNL_FILE)
            global _pnl_cache, _pnl_last_mtime
            _pnl_cache = pnl_data
            _pnl_last_mtime = os.path.getmtime(PNL_FILE)
        except Exception as exc:
            logging.error(f"Could not persist daily PnL: {exc}")
        
    return pnl_data[today_str]

def get_daily_pnl():
    with file_lock:
        today_str = datetime.now().strftime('%Y-%m-%d')
        pnl_data = _load_pnl_cached()
        return _finite_number(pnl_data.get(today_str), 0.0)

def get_total_pnl():
    with file_lock:
        pnl_data = _load_pnl_cached()
        return sum(_finite_number(value) for value in pnl_data.values()) if pnl_data else 0.0


def _paper_unrealized_pnl():
    """Mark paper positions so risk controls see open losses, not only closes."""
    if not PAPER_TRADING:
        return 0.0
    positions = load_positions()
    with paper_mark_lock:
        marks = dict(paper_mark_prices)
    unrealized = 0.0
    for position_key, position in positions.items():
        symbol, market = position_key.rsplit('_', 1)
        # A legacy position without an exchange symbol must not be marked with
        # a renamed asset's price (for example RNDR -> RENDER).  Keep its last
        # known local price until a human reconciles the position.
        has_alias = str(symbol).upper() in FUTURES_SYMBOL_ALIASES
        stored_exchange_symbol = position.get('exchange_symbol') if isinstance(position, dict) else None
        if has_alias and not stored_exchange_symbol:
            mark_price = position.get('last_price', position.get('average_price'))
        else:
            mark_price = marks.get(symbol, position.get('last_price', position.get('average_price')))
        profit, _ = _position_pnl(position, mark_price, market)
        unrealized += _finite_number(profit)
    return unrealized


def get_paper_risk_snapshot():
    """Expose realized plus marked-to-market paper risk for guards and tests."""
    realized = get_total_pnl()
    unrealized = _paper_unrealized_pnl()
    return {
        'realized_pnl': realized,
        'unrealized_pnl': unrealized,
        'total_pnl': realized + unrealized,
        'equity': PAPER_STARTING_BALANCE + realized + unrealized,
        'daily_pnl': get_daily_pnl(),
        'daily_marked_pnl': get_daily_pnl() + unrealized,
    }

def init_exchange(market_type='spot'):
    options = {
        'enableRateLimit': True,
        'timeout': EXCHANGE_TIMEOUT_MS,
    }
    if PAPER_TRADING:
        logging.warning("Paper trading is enabled: exchange credentials are intentionally disabled.")
    elif not LIVE_TRADING_ACKNOWLEDGED:
        logging.warning("Live trading acknowledgement is missing: exchange credentials stay disabled.")
    elif (
        not API_KEY
        or not SECRET_KEY
        or "your_api_key" in API_KEY.lower()
        or "your_secret" in SECRET_KEY.lower()
    ):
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

def fetch_data(exchange, symbol, timeframe, limit=50, cache_ttl=None):
    """Fetch OHLCV with a bounded cache; never cache live ticker prices."""
    ttl = OHLCV_CACHE_TTLS.get(str(timeframe), 0.0) if cache_ttl is None else max(0.0, float(cache_ttl))
    cache_key = (id(exchange), str(symbol), str(timeframe), int(limit))
    now = time.monotonic()
    if ttl > 0:
        with _ohlcv_cache_lock:
            cached = _ohlcv_cache.get(cache_key)
            if cached and now < cached['expires_at']:
                runtime_metrics.record_cache('ohlcv', 'hit')
                return cached['data'].copy(deep=True)
            runtime_metrics.record_cache('ohlcv', 'miss')

    exchange_symbol = resolve_exchange_symbol(exchange, symbol)
    if not exchange_symbol:
        runtime_metrics.record_market(symbol, 'unavailable', reason='market_not_loaded')
        logging.warning("[MARKET] Bỏ qua %s: không có Futures contract hợp lệ trên CCXT.", symbol)
        return pd.DataFrame(columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    fetch_started = time.perf_counter()
    bars = None
    for attempt in range(EXCHANGE_RETRY_ATTEMPTS):
        try:
            bars = exchange.fetch_ohlcv(exchange_symbol, timeframe, limit=limit)
            break
        except ccxt.BadSymbol:
            runtime_metrics.record_market(symbol, 'unavailable', reason='ccxt_bad_symbol')
            runtime_metrics.record_latency(
                'ohlcv_fetch', (time.perf_counter() - fetch_started) * 1000,
                symbol=symbol, status='bad_symbol'
            )
            logging.warning(
                "[MARKET] Bỏ qua %s: CCXT không nhận diện contract %s.",
                symbol,
                exchange_symbol,
            )
            return pd.DataFrame(columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        except Exception as exc:
            if attempt + 1 < EXCHANGE_RETRY_ATTEMPTS and _is_retryable_exchange_error(exc):
                delay = _exchange_retry_delay(attempt)
                runtime_metrics.record_latency(
                    'exchange_retry', delay * 1000, symbol=symbol, status='retry'
                )
                logging.debug(
                    "Retrying OHLCV for %s after transient exchange error (%d/%d).",
                    symbol,
                    attempt + 1,
                    EXCHANGE_RETRY_ATTEMPTS,
                )
                time.sleep(delay)
                continue
            runtime_metrics.record_latency(
                'ohlcv_fetch', (time.perf_counter() - fetch_started) * 1000,
                symbol=symbol, status='error'
            )
            raise
    runtime_metrics.record_latency(
        'ohlcv_fetch', (time.perf_counter() - fetch_started) * 1000,
        symbol=symbol,
    )
    df = _sanitize_ohlcv_payload(bars)
    if df.empty:
        runtime_metrics.record_latency(
            'ohlcv_payload', 0.0, symbol=symbol, status='invalid_payload'
        )
        logging.warning("[MARKET] Bỏ qua %s: OHLCV payload không hợp lệ hoặc rỗng.", symbol)
        return df
    if ttl > 0:
        with _ohlcv_cache_lock:
            if cache_key not in _ohlcv_cache and len(_ohlcv_cache) >= MAX_OHLCV_CACHE_ENTRIES:
                _ohlcv_cache.pop(next(iter(_ohlcv_cache)), None)
            _ohlcv_cache[cache_key] = {
                'expires_at': now + ttl,
                'data': df.copy(deep=True),
            }
        runtime_metrics.record_cache('ohlcv', 'write')
    return df.copy(deep=True)


def fetch_current_prices(exchange, symbols):
    """Fetch current prices in one public batch, failing back to candle data."""
    if not symbols or not getattr(exchange, 'has', {}).get('fetchTickers'):
        return {}
    symbol_map = {
        symbol: resolve_exchange_symbol(exchange, symbol)
        for symbol in symbols
    }
    symbol_map = {symbol: market_symbol for symbol, market_symbol in symbol_map.items() if market_symbol}
    if not symbol_map:
        return {}
    ticker_started = time.perf_counter()
    tickers = None
    for attempt in range(EXCHANGE_RETRY_ATTEMPTS):
        try:
            tickers = exchange.fetch_tickers(list(symbol_map.values()))
            break
        except Exception as exc:
            if attempt + 1 < EXCHANGE_RETRY_ATTEMPTS and _is_retryable_exchange_error(exc):
                delay = _exchange_retry_delay(attempt)
                runtime_metrics.record_latency(
                    'exchange_retry', delay * 1000, status='retry'
                )
                logging.debug(
                    "Retrying ticker batch after transient exchange error (%d/%d).",
                    attempt + 1,
                    EXCHANGE_RETRY_ATTEMPTS,
                )
                time.sleep(delay)
                continue
            runtime_metrics.record_latency(
                'ticker_batch', (time.perf_counter() - ticker_started) * 1000,
                status='error'
            )
            logging.debug("Could not fetch batched tickers: %s", exc)
            return {}
    runtime_metrics.record_latency(
        'ticker_batch', (time.perf_counter() - ticker_started) * 1000
    )
    prices = {}
    for symbol, market_symbol in symbol_map.items():
        ticker = tickers.get(market_symbol, {}) if isinstance(tickers, dict) else {}
        if not isinstance(ticker, dict):
            continue
        price = _finite_number(ticker.get('last', ticker.get('close')), math.nan)
        if math.isfinite(price) and price > 0:
            prices[symbol] = price
    return prices


def _settle_shadow_with_ohlcv_fallback(shadow_ledger, symbol, current_price, ticker_prices):
    """Use a validated candle close for Shadow only when a ticker is absent."""
    if not isinstance(ticker_prices, dict) or symbol in ticker_prices:
        return 0
    return shadow_ledger.mark_prices({symbol: current_price})


def _closed_candle_key(df):
    """Return the latest closed candle timestamp used for analysis caching."""
    if not isinstance(df, pd.DataFrame) or len(df) < 2:
        return None
    try:
        value = df.iloc[-2].get('timestamp')
    except (IndexError, AttributeError):
        return None
    return str(value)

# Cache balance để tránh gọi API mỗi 20 giây
_balance_cache = {}
_balance_cache_time = {}
BALANCE_CACHE_TTL = 60  # Cache 60 giây

def get_balance(exchange, market_type='spot'):
    now = time.time()
    cache_key = market_type

    # Paper trading has no need for a private exchange call. Keep the virtual
    # wallet tied to realized paper PnL so the dashboard remains consistent.
    if PAPER_TRADING:
        virtual_balance = PAPER_STARTING_BALANCE + get_total_pnl() + _paper_unrealized_pnl()
        _balance_cache[cache_key] = virtual_balance
        _balance_cache_time[cache_key] = now
        return virtual_balance
    
    # Trả về cache nếu còn hạn
    if cache_key in _balance_cache and now - _balance_cache_time.get(cache_key, 0) < BALANCE_CACHE_TTL:
        return _balance_cache[cache_key]
    
    try:
        balance = exchange.fetch_balance()
        free_balance = (balance.get('USDT') or {}).get('free') if isinstance(balance, dict) else None
        if free_balance is not None:
            _balance_cache[cache_key] = max(0.0, float(free_balance))
            _balance_cache_time[cache_key] = now
            return _balance_cache[cache_key]
        raise ValueError("USDT free balance is unavailable")
    except Exception as e:
        if "API-key format invalid" in str(e) or "Signature for this request is not valid" in str(e):
            # Chỉ log 1 lần khi chưa có cache
            if cache_key not in _balance_cache:
                logging.error(f"🛑 LỖI API KEY: Chưa cài đặt API Key hợp lệ cho ví {market_type.upper()}. Không mở lệnh live mới.")
        else:
            if cache_key not in _balance_cache_time or now - _balance_cache_time.get(cache_key, 0) >= BALANCE_CACHE_TTL:
                logging.error(f"⚠️ Không lấy được Balance {market_type}: {e}")

        # A live process without a verified balance must not place a new order
        # from stale or invented buying power. Existing positions can still be
        # managed and closed without this value.
        _balance_cache[cache_key] = 0.0
        _balance_cache_time[cache_key] = now

    return _balance_cache[cache_key]

def place_real_order(exchange, symbol, side, amount, market_type='spot', reduce_only=False):
    """
    Hàm đặt lệnh THẬT trên Binance
    side: 'buy' hoặc 'sell'
    """
    try:
        result = _place_real_order_safe(exchange, symbol, side, amount, market_type, reduce_only)
    except Exception:
        _record_execution_metric_safely('error', market_type, reduce_only)
        raise
    submitted = _finite_number(result.submitted_amount)
    outcome = 'complete' if result.complete else 'partial' if submitted > 0 else 'rejected'
    _record_execution_metric_safely(outcome, market_type, reduce_only)
    return result


def _record_execution_metric_safely(outcome, market_type, reduce_only):
    """Never let optional observability alter a direct exchange outcome."""
    try:
        runtime_metrics.record_execution(outcome, market_type, reduce_only)
    except Exception as exc:
        logging.warning("Could not record direct-order metrics: %s", exc)


def _normalized_order_amount(exchange, symbol, amount):
    """Use exchange precision for direct DCA and close orders when it is available."""
    try:
        markets = getattr(exchange, 'markets', None)
        if markets and symbol in markets:
            normalized = float(exchange.amount_to_precision(symbol, amount))
            if math.isfinite(normalized):
                return normalized
    except Exception as exc:
        logging.warning("Could not normalize order amount for %s: %s", symbol, exc)
    return amount


def _has_exchange_credentials(exchange):
    """Reject incomplete API configuration before any live private request."""
    return bool(getattr(exchange, 'apiKey', None) and getattr(exchange, 'secret', None))


FUTURES_LEVERAGE_REFRESH_SECONDS = 6 * 60 * 60


def _refresh_binance_futures_leverage_limits(exchange):
    """Sync account-specific USD-M leverage brackets before configuring live orders."""
    if not _has_exchange_credentials(exchange):
        return 0
    try:
        exchange_symbols = []
        for symbol in SYMBOLS:
            exchange_symbol = resolve_exchange_symbol(exchange, symbol)
            if exchange_symbol:
                exchange_symbols.append(to_binance_usdm_symbol(exchange_symbol))
        if not exchange_symbols:
            logging.warning("Binance Futures has no supported project symbols for leverage sync.")
            return 0
        tiers_by_symbol = exchange.fetch_leverage_tiers(exchange_symbols)
        refreshed = record_binance_futures_leverage_tiers(tiers_by_symbol)
        if refreshed:
            logging.info("Synced Binance Futures leverage brackets for %s symbols.", refreshed)
        else:
            logging.warning("Binance returned no usable Futures leverage brackets.")
        return refreshed
    except Exception as exc:
        logging.warning("Could not sync Binance Futures leverage brackets: %s", exc)
        return 0


def _execution_price(order_result, fallback_price):
    """Prefer the exchange-reported fill price while keeping paper mode deterministic."""
    reported_price = _finite_number(getattr(order_result, 'average_price', None), math.nan)
    if math.isfinite(reported_price) and reported_price > 0:
        return reported_price
    fallback_price = _finite_number(fallback_price, math.nan)
    return fallback_price if math.isfinite(fallback_price) and fallback_price > 0 else 0.0


def _place_real_order_safe(exchange, symbol, side, amount, market_type, reduce_only):
    try:
        amount = float(amount)
    except (TypeError, ValueError):
        return OrderExecutionResult(0.0, error="Order amount must be numeric")
    if not math.isfinite(amount) or amount <= 0:
        return OrderExecutionResult(amount, error="Order amount must be positive")
    if not PAPER_TRADING and not LIVE_TRADING_ACKNOWLEDGED:
        return OrderExecutionResult(
            amount,
            error="Live trading requires an explicit LIVE_TRADING_ACK acknowledgement",
        )

    exchange_symbol = resolve_exchange_symbol(exchange, symbol)
    if not exchange_symbol:
        return OrderExecutionResult(amount, error=f"No active exchange market for {symbol}")
    amount = _normalized_order_amount(exchange, exchange_symbol, amount)
    if not math.isfinite(amount) or amount <= 0:
        return OrderExecutionResult(amount, error="Order amount rounded to zero")

    params = {'reduceOnly': True} if market_type == 'future' and reduce_only else {}
    try:
        if not _has_exchange_credentials(exchange):
            if PAPER_TRADING:
                logging.info(
                    f"[PAPER] Submitted {side.upper()} {amount:.8f} {symbol} on {market_type.upper()}"
                )
                return OrderExecutionResult(amount, amount, complete=True)
            return OrderExecutionResult(
                amount,
                error="Live trading requires configured exchange API credentials",
            )

        if side == 'buy':
            order = exchange.create_market_buy_order(exchange_symbol, amount, params)
        else:
            order = exchange.create_market_sell_order(exchange_symbol, amount, params)
        result = OrderExecutionResult.from_exchange_order(amount, order)
        if result.complete:
            logging.info(f"Submitted {side.upper()} {amount:.8f} {symbol} on {market_type.upper()}")
        else:
            logging.warning(
                "Order for %s was only partially filled: %.8f/%.8f (%s)",
                symbol,
                result.submitted_amount,
                amount,
                result.error,
            )
        return result
    except Exception as exc:
        logging.error(f"Order failed {side.upper()} {symbol}: {exc}")
        return OrderExecutionResult(amount, 0.0, False, str(exc))


def _filled_amount(order_result, requested_amount):
    """Return the confirmed amount from an order result, bounded by the request."""
    try:
        requested = max(0.0, float(requested_amount))
        filled = max(0.0, float(getattr(order_result, 'submitted_amount', 0.0)))
    except (TypeError, ValueError):
        return 0.0
    return min(requested, filled)


def _position_pnl(position, current_price, market, amount=None):
    """Calculate realized PnL for all or part of a local position, including both fees."""
    try:
        total_coin = float(position['total_amount_coin'])
        total_margin = float(position['total_amount_usdt'])
        average_price = float(position['average_price'])
        current_price = float(current_price)
    except (KeyError, TypeError, ValueError):
        return 0.0, 0.0

    if not all(math.isfinite(value) for value in (total_coin, total_margin, average_price, current_price)):
        return 0.0, 0.0
    if total_coin <= 0 or average_price <= 0 or current_price <= 0:
        return 0.0, 0.0
    try:
        close_amount = total_coin if amount is None else min(total_coin, max(0.0, float(amount)))
    except (TypeError, ValueError):
        return 0.0, 0.0
    if not math.isfinite(close_amount) or close_amount <= 0:
        return 0.0, 0.0
    direction = 1.0 if position.get('type', 'LONG') == 'LONG' else -1.0
    gross_profit = direction * (current_price - average_price) * close_amount
    fee_rate = 0.001 if market == 'FUTURE' else 0.002
    fees = close_amount * (average_price + current_price) * fee_rate
    profit_usdt = gross_profit - fees
    allocated_margin = total_margin * (close_amount / total_coin)
    # Isolated Futures cannot lose more than the margin assigned to the
    # closed quantity.  Capping Paper losses prevents a stale/gapped price
    # from creating an impossible negative wallet.
    if market == 'FUTURE' and allocated_margin > 0:
        profit_usdt = max(-allocated_margin, profit_usdt)
    profit_pct = profit_usdt / allocated_margin if allocated_margin > 0 else 0.0
    return profit_usdt, profit_pct


def _position_symbol_is_compatible(symbol, position, exchange):
    """Reject legacy positions whose project symbol maps to a new market."""
    if not isinstance(position, dict):
        return False
    resolved = resolve_exchange_symbol(exchange, symbol)
    if not resolved:
        return False
    stored = str(position.get('exchange_symbol') or '').strip().upper()
    if stored:
        return stored == str(resolved).upper()
    options = getattr(exchange, 'options', {})
    default_type = str(options.get('defaultType', '')).lower() if isinstance(options, dict) else ''
    expected_legacy = (
        to_binance_usdm_symbol(symbol)
        if default_type in {'future', 'futures', 'swap'}
        else str(symbol).upper()
    )
    return str(resolved).upper() == expected_legacy


def _reduce_local_position(position, filled_amount):
    """Apply a confirmed partial close and return whether no local quantity remains."""
    try:
        total_coin = float(position['total_amount_coin'])
        total_margin = float(position['total_amount_usdt'])
        filled_amount = min(total_coin, max(0.0, float(filled_amount)))
    except (KeyError, TypeError, ValueError):
        return False
    if not all(math.isfinite(value) for value in (total_coin, total_margin, filled_amount)):
        return False
    if total_coin <= 0 or filled_amount <= 0:
        return False

    remaining_coin = max(0.0, total_coin - filled_amount)
    tolerance = max(1e-12, total_coin * 1e-8)
    if remaining_coin <= tolerance:
        position['total_amount_coin'] = 0.0
        position['total_amount_usdt'] = 0.0
        return True

    remaining_ratio = remaining_coin / total_coin
    position['total_amount_coin'] = remaining_coin
    position['total_amount_usdt'] = max(0.0, total_margin * remaining_ratio)
    return False


def _can_dca_position(position, current_price, side):
    """Never average down after the position has already reached its stop-loss."""
    try:
        current_price = float(current_price)
        last_price = float(position.get('last_price', position['average_price']))
        stop_price = float(position['sl_price'])
        dca_steps = int(position.get('dca_steps', 0))
    except (KeyError, TypeError, ValueError):
        return False

    if not all(math.isfinite(value) for value in (current_price, last_price, stop_price)):
        return False
    if current_price <= 0 or last_price <= 0 or stop_price <= 0 or dca_steps >= MAX_DCA_STEPS:
        return False
    if _setting_bool(position.get('scaled_out'), False):
        return False
    if side == 'LONG':
        return current_price > stop_price and current_price <= last_price * (1 - DCA_PRICE_DROP_PCT)
    if side == 'SHORT':
        return current_price < stop_price and current_price >= last_price * (1 + DCA_PRICE_DROP_PCT)
    return False


def _dca_stop_price(position, new_average_price, atr, side, atr_sl_mult):
    """Averaging into a trade may never widen its pre-existing stop-loss."""
    current_stop = _finite_number(position.get('sl_price'), math.nan)
    new_average_price = _finite_number(new_average_price, math.nan)
    atr = _finite_number(atr, math.nan)
    atr_sl_mult = _finite_number(atr_sl_mult, math.nan)
    if not all(math.isfinite(value) and value > 0 for value in (current_stop, new_average_price, atr, atr_sl_mult)):
        return current_stop
    if side == 'LONG':
        return max(current_stop, new_average_price - (atr_sl_mult * atr))
    if side == 'SHORT':
        return min(current_stop, new_average_price + (atr_sl_mult * atr))
    return current_stop


def _reflect_on_loss_async(*args):
    """A lesson is non-critical and is recorded outside the position lock."""
    threading.Thread(target=reflect_on_loss, args=args, daemon=True, name="loss-reflection").start()


def _position_dqn_state(position, risk_manager, sentiment_score, macro_trend, rsi_value, active_count):
    """Train DQN on the state that existed when the position was opened."""
    candidate = position.get('dqn_state') if isinstance(position, dict) else None
    if isinstance(candidate, (list, tuple)):
        state = [_finite_number(value, math.nan) for value in candidate]
        expected_dim = getattr(getattr(risk_manager, 'dqn', None), 'state_dim', len(state))
        if len(state) < expected_dim:
            state.extend([0.0] * (expected_dim - len(state)))
        state = state[:expected_dim]
        if len(state) == expected_dim and all(math.isfinite(value) for value in state):
            return state
    return risk_manager.get_dqn_state(sentiment_score, macro_trend, rsi_value, active_count)


def _migrate_legacy_adaptive_performance(performance):
    """Normalize a historical paper summary that used two virtual wallets."""
    if not isinstance(performance, dict):
        return False
    equity_start = _finite_number(performance.get('equity_start'), math.nan)
    equity_current = _finite_number(performance.get('equity_current'), math.nan)
    expected_legacy_start = PAPER_STARTING_BALANCE * 2
    if (
        not math.isfinite(equity_start)
        or not math.isfinite(equity_current)
        or not math.isclose(equity_start, expected_legacy_start, abs_tol=1.0)
    ):
        return False

    new_start = max(0.0, equity_start - PAPER_STARTING_BALANCE)
    new_current = max(0.0, equity_current - PAPER_STARTING_BALANCE)
    performance['equity_start'] = new_start
    performance['equity_current'] = new_current
    performance['equity_return_pct'] = (
        (new_current - new_start) / new_start if new_start > 0 else 0.0
    )
    drawdown = _finite_number(performance.get('max_drawdown'), math.nan)
    if math.isfinite(drawdown) and new_start > 0:
        performance['max_drawdown'] = min(1.0, max(0.0, drawdown * equity_start / new_start))
    performance['paper_equity_model'] = 'single_wallet'
    return True


def _migrate_legacy_paper_equity_history():
    """Convert former two-wallet paper state, including tuning evidence, once."""
    if not PAPER_TRADING:
        return False
    migrated = False
    history = load_json(PERFORMANCE_FILE)
    if isinstance(history, dict) and history.get('paper_equity_model') != 'single_wallet':
        snapshots = history.get('equity_curve')
        if isinstance(snapshots, list):
            for snapshot in snapshots:
                if not isinstance(snapshot, dict):
                    continue
                equity = _finite_number(snapshot.get('equity'), math.nan)
                if math.isfinite(equity):
                    snapshot['equity'] = max(0.0, equity - PAPER_STARTING_BALANCE)
            history['paper_equity_model'] = 'single_wallet'
            history['schema_version'] = max(3, int(_finite_number(history.get('schema_version'), 0)))
            save_json(history, PERFORMANCE_FILE)
            migrated = True

    adaptive_data = load_json(ADAPTIVE_HISTORY_FILE)
    if isinstance(adaptive_data, dict) and adaptive_data.get('paper_equity_model') != 'single_wallet':
        entries = adaptive_data.get('history')
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict):
                    _migrate_legacy_adaptive_performance(entry.get('performance'))
            adaptive_data['paper_equity_model'] = 'single_wallet'
            adaptive_data['schema_version'] = max(2, int(_finite_number(adaptive_data.get('schema_version'), 0)))
            save_json(adaptive_data, ADAPTIVE_HISTORY_FILE)
            migrated = True

    if migrated:
        logging.info("Migrated legacy paper equity state to a single virtual wallet.")
    return migrated


def _place_order_while_managing_position(*args, **kwargs):
    """Release the single position-state lock while an exchange request is in flight.

    This helper is only valid inside the one-level ``with positions_lock`` block
    used by the position manager. The local position stays in the dictionary, so
    concurrent workers still count it for entry limits while the exchange responds.
    """
    positions_lock.release()
    try:
        return place_real_order(*args, **kwargs)
    finally:
        positions_lock.acquire()


def _normalize_position_for_management(position):
    """Normalize persisted numeric state and fail closed for an unreconcilable position."""
    if not isinstance(position, dict):
        return False
    position_type = str(position.get('type', '')).upper()
    if position_type not in {'LONG', 'SHORT'}:
        return False

    average_price = _finite_number(position.get('average_price'), math.nan)
    last_price = _finite_number(position.get('last_price', average_price), math.nan)
    sl_price = _finite_number(position.get('sl_price'), math.nan)
    tp_price = _finite_number(position.get('tp_price'), math.nan)
    total_usdt = _finite_number(position.get('total_amount_usdt'), math.nan)
    total_coin = _finite_number(position.get('total_amount_coin'), math.nan)
    values = (average_price, last_price, sl_price, tp_price, total_usdt, total_coin)
    if not all(math.isfinite(value) and value > 0 for value in values):
        return False
    try:
        dca_steps = int(position.get('dca_steps', 0))
    except (TypeError, ValueError):
        return False
    if dca_steps < 0:
        return False

    position['type'] = position_type
    position['average_price'] = average_price
    position['last_price'] = last_price
    position['sl_price'] = sl_price
    position['tp_price'] = tp_price
    position['total_amount_usdt'] = total_usdt
    position['total_amount_coin'] = total_coin
    position['dca_steps'] = min(MAX_DCA_STEPS, dca_steps)
    position['scaled_out'] = _setting_bool(position.get('scaled_out'), False)
    if position_type == 'LONG':
        position['highest_price'] = max(
            average_price,
            _finite_number(position.get('highest_price', average_price), average_price),
        )
    else:
        position['lowest_price'] = min(
            average_price,
            _finite_number(position.get('lowest_price', average_price), average_price),
        )
    return True

def background_evolution_thread():
    if not SKYNET_EVOLUTION_ENABLED:
        logging.info("[META-LEARNING] Strategy evolution disabled by local policy.")
        return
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
                save_json(
                    {
                        'status': 'advisory_only',
                        'generated_at': time.time(),
                        'symbol': SYMBOLS[0],
                        'parameters': best_genome,
                    },
                    'evolution_candidates.json',
                )
                logging.info(
                    "[META-LEARNING] Generated a genetic parameter proposal; "
                    "it does not modify the live strategy automatically."
                )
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
    if not _live_trading_start_allowed():
        return
    logging.info(
        "[LOCAL LEARNING] External AI APIs are disabled. Online ML, advisory DQN, "
        "and evidence-gated adaptive tuning remain active."
    )
    
    # Do not allocate a long-lived evolution thread while strategy evolution is disabled.
    if SKYNET_EVOLUTION_ENABLED:
        evo_thread = threading.Thread(target=background_evolution_thread, daemon=True)
        evo_thread.start()
    
    analyst = AnalystAgent()
    risk_manager = RiskManagerAgent()
    executioner = ExecutionerAgent()
    
    # HFT FIX: Khởi động luồng Replay để DQN tiến hóa liên tục mỗi 60s
    dqn_thread = threading.Thread(target=dqn_replay_loop, args=(risk_manager,), daemon=True)
    dqn_thread.start()
    
    # ADAPTIVE LEARNING ENGINE: Thông minh hơn qua từng giây, từng phút
    repair_known_paper_ledger()
    _migrate_legacy_paper_equity_history()
    perf_tracker = PerformanceTracker()
    perf_tracker.persist()
    adaptive_tuner = AdaptiveParameterTuner(perf_tracker)
    decision_funnel = DecisionFunnel()
    shadow_ledger = ShadowTradingLedger(round_trip_cost_pct=ENTRY_ROUND_TRIP_COST_PCT)
    

    exchange_spot = init_exchange('spot')
    exchange_future = init_exchange('future')
            
    active_positions = load_positions()

    migrated_positions = False
    with positions_lock:
        for position_key, position in active_positions.items():
            if not isinstance(position, dict):
                continue
            if position_key.endswith('_FUTURE'):
                previous_leverage = position.get('leverage')
                normalized_leverage = _position_leverage(
                    position,
                    1,
                    EFFECTIVE_MAX_LEVERAGE,
                )
                if previous_leverage != normalized_leverage:
                    # Normalize metadata only; preserve quantity, notional,
                    # entry price, and the existing Paper PnL ledger.
                    position['leverage'] = normalized_leverage
                    migrated_positions = True
            if PAPER_TRADING:
                if position.get('real_order') or position.get('mode') != 'paper':
                    position['real_order'] = False
                    position['mode'] = 'paper'
                    migrated_positions = True
        if migrated_positions:
            _save_positions_unlocked(active_positions)
            logging.info("Migrated restored local position metadata.")
    
    # --- ĐỒNG BỘ TRẠNG THÁI (STATE SYNC) ---
    logging.info("🔄 Đang đồng bộ trạng thái lệnh với Binance...")
    try:
        if _has_exchange_credentials(exchange_future):
            try:
                positions = exchange_future.fetch_positions()
                open_futures = {pos['symbol'] for pos in positions if float(pos['info']['positionAmt']) != 0}
            except Exception as e:
                logging.warning(f"⚠️ Lỗi fetch_positions future: {e}")
                open_futures = None
        else:
            open_futures = None
            
        if _has_exchange_credentials(exchange_spot):
            try:
                spot_balance = exchange_spot.fetch_balance()
            except Exception as exc:
                logging.warning(f"Could not fetch Spot balance for state sync: {exc}")
                spot_balance = None
        else:
            spot_balance = None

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
                    
        for pos_key, pos_data in list(active_positions.items()):
            symbol, market = pos_key.rsplit('_', 1)
            if market == 'SPOT' and spot_balance is not None:
                base_currency = symbol.split('/')[0]
                available = spot_balance.get(base_currency, {}).get('total', 0) or 0
                if float(available) <= 0:
                    keys_to_remove.append(pos_key)

        with positions_lock:
            for k in keys_to_remove:
                del active_positions[k]
                logging.debug("Removed reconciled stale position %s.", k)
            
            _save_positions_unlocked(active_positions)
    except Exception as e:
        logging.error(f"⚠️ Lỗi đồng bộ trạng thái: {e}")

    # Keep the first market scan responsive; optimization remains hourly and
    # advisory-only after startup.
    last_optimization_time = time.time()
    optimization_symbol_index = 0
    current_atr_sl_mult = ATR_SL_MULTIPLIER
    current_atr_tp_mult = ATR_TP_MULTIPLIER
    current_rsi_thresh = 70
    adaptive_risk_factor = 1.0  # Hệ số rủi ro thích ứng
    
    last_futures_leverages = {}
    configured_futures_leverages = {}
    last_futures_leverage_sync = 0.0
    last_unverified_futures_leverage_symbols = set()
    loop_count = 0
    last_skynet_time = time.time()
    risk_guard_state = _load_risk_guard_state()
    today_key = datetime.now().strftime('%Y-%m-%d')
    if risk_guard_state['date'] != today_key:
        risk_guard_state = {
            'date': today_key,
            'peak_equity': PAPER_STARTING_BALANCE if PAPER_TRADING else 0.0,
            'halt_reason': '',
            'updated_at': 0.0,
        }
    historical_peak_equity = max(
        (_finite_number(snapshot.get('equity'), 0.0) for snapshot in perf_tracker.equity_curve),
        default=0.0,
    )
    max_peak_equity = max(
        risk_guard_state.get('peak_equity', 0.0),
        PAPER_STARTING_BALANCE if PAPER_TRADING else 0.0,
        historical_peak_equity,
    )
    risk_guard_state['peak_equity'] = max_peak_equity
    last_risk_halt_reason = ''
    risk_guard_last_save = 0.0
    last_perf_snapshot_time = 0
    
    last_settings_time = 0
    settings = DEFAULT_SETTINGS.copy()
    
    # COOLDOWN: Ghi nhớ thời điểm bị stoploss cho từng symbol
    cooldown_until = {}  # {symbol: timestamp khi hết cooldown}
    COOLDOWN_SECONDS = 900  # 15 phút hồi chiêu sau khi thua
    
    last_strategy_mtime = 0
    if os.path.exists('strategy.py'):
        last_strategy_mtime = os.path.getmtime('strategy.py')

    pending_entries = {}
    heartbeat_last_write = 0.0
    last_training_candles = {}
    last_training_candles_lock = threading.RLock()

    def reserve_entry(entry_key, symbol, signal):
        """Reserve a slot before submitting an order so parallel workers share limits."""
        with positions_lock:
            if entry_key in active_positions or entry_key in pending_entries:
                return False, "Position already exists or is being opened."
            limit_positions = dict(active_positions)
            limit_positions.update(pending_entries)
            limit_reason = risk_manager.entry_limit_reason(symbol, signal, limit_positions)
            if limit_reason:
                decision_funnel.record('entry_slot_rejected', symbol, signal)
                return False, limit_reason
            pending_entries[entry_key] = {'type': 'LONG' if signal == 'BUY' else 'SHORT'}
            return True, None

    def release_entry(entry_key, position=None):
        """Commit a confirmed position or release its in-memory reservation."""
        with positions_lock:
            pending_entries.pop(entry_key, None)
            if position is not None:
                active_positions[entry_key] = position
                _save_positions_unlocked(active_positions)
                decision_funnel.record('entry_opened', entry_key, position.get('type'))
    
    while True:
        try:
            scan_started = time.perf_counter()
            if time.time() - heartbeat_last_write >= 30:
                write_heartbeat(
                    HEARTBEAT_FILE,
                    {
                        'pid': os.getpid(),
                        'status': 'running',
                        'mode': 'paper' if PAPER_TRADING else 'live',
                    },
                )
                heartbeat_last_write = time.time()
            if os.path.exists('strategy.py'):
                current_mtime = os.path.getmtime('strategy.py')
                if current_mtime > last_strategy_mtime:
                    import importlib
                    importlib.reload(sys.modules['strategy'])
                    last_strategy_mtime = current_mtime
                    with last_training_candles_lock:
                        last_training_candles.clear()
                    logging.info("♻️ [SKYNET] Đã tải lại mã gen chiến lược mới (Hot Reload) thành công!")
                    
            # Tối ưu I/O: Chỉ đọc settings từ file mỗi 10 giây thay vì mỗi vòng lặp
            now_settings = time.time()
            if now_settings - last_settings_time >= 10:
                loaded_settings = load_json(SETTINGS_FILE)
                if isinstance(loaded_settings, dict):
                    settings = loaded_settings
                elif loaded_settings:
                    logging.warning("Ignoring malformed settings.json; retaining the last valid settings.")
                last_settings_time = now_settings

            if (
                not PAPER_TRADING
                and _has_exchange_credentials(exchange_future)
                and now_settings - last_futures_leverage_sync >= FUTURES_LEVERAGE_REFRESH_SECONDS
            ):
                _refresh_binance_futures_leverage_limits(exchange_future)
                last_futures_leverage_sync = now_settings
                
            trade_spot = _setting_bool(settings.get("trade_spot"), True)
            trade_futures = _setting_bool(settings.get("trade_futures"), False)
            if trade_spot and trade_futures:
                logging.warning("Both markets were enabled; using Spot only to avoid duplicate exposure.")
                trade_futures = False
            try:
                requested_leverage = max(1, min(EFFECTIVE_MAX_LEVERAGE, int(settings.get("leverage", 10))))
            except (TypeError, ValueError):
                requested_leverage = min(10, EFFECTIVE_MAX_LEVERAGE)
            futures_leverage_details = get_futures_leverage_overview(SYMBOLS)
            futures_leverages = {
                symbol: min(requested_leverage, futures_leverage_details[symbol]["max_leverage"])
                for symbol in SYMBOLS
            }
            unverified_futures_leverage_symbols = {
                symbol
                for symbol, details in futures_leverage_details.items()
                if not details.get("verified")
            }
            if not PAPER_TRADING and unverified_futures_leverage_symbols != last_unverified_futures_leverage_symbols:
                if unverified_futures_leverage_symbols:
                    logging.warning(
                        "Futures entries stay blocked until Binance leverage brackets are verified for: %s",
                        ", ".join(sorted(unverified_futures_leverage_symbols)),
                    )
                last_unverified_futures_leverage_symbols = unverified_futures_leverage_symbols
            
            leverage_configuration_incomplete = any(
                futures_leverage_details[symbol].get("verified")
                and configured_futures_leverages.get(symbol) != leverage
                for symbol, leverage in futures_leverages.items()
            )
            if futures_leverages != last_futures_leverages or leverage_configuration_incomplete:
                if PAPER_TRADING:
                    configured_futures_leverages = futures_leverages.copy()
                    logging.info(
                        "[PAPER] Futures leverage configured per coin "
                        "(requested x%s; BTC x%s, ETH x%s, PEPE x%s).",
                        requested_leverage,
                        futures_leverages.get("BTC/USDT", 1),
                        futures_leverages.get("ETH/USDT", 1),
                        futures_leverages.get("PEPE/USDT", 1),
                    )
                else:
                    logging.info("Updating per-coin Futures leverage (requested x%s).", requested_leverage)
                    next_configured_leverages = {}
                    for sym, symbol_leverage in futures_leverages.items():
                        if not futures_leverage_details[sym].get("verified"):
                            continue
                        if configured_futures_leverages.get(sym) == symbol_leverage:
                            next_configured_leverages[sym] = symbol_leverage
                            continue
                        try:
                            exchange_symbol = resolve_exchange_symbol(exchange_future, sym)
                            if not exchange_symbol:
                                logging.warning("Skipping leverage setup for unavailable Futures symbol %s", sym)
                                continue
                            exchange_future.set_leverage(symbol_leverage, exchange_symbol)
                            next_configured_leverages[sym] = symbol_leverage
                        except Exception as exc:
                            logging.warning("Could not set Futures leverage for %s: %s", sym, exc)
                    configured_futures_leverages = next_configured_leverages
                last_futures_leverages = futures_leverages.copy()

            # 1. AUTO-OPTIMIZATION (Học hỏi liên tục mỗi 1 giờ)
            now = time.time()
            if now - last_optimization_time >= 3600:
                logging.info("⏳ Đang tạo đề xuất tối ưu hóa để kiểm chứng trên paper data...")
                champion_params = {
                    'atr_sl_mult': current_atr_sl_mult,
                    'atr_tp_mult': current_atr_tp_mult,
                    'rsi_thresh': current_rsi_thresh,
                }
                optimization_symbol = SYMBOLS[optimization_symbol_index % len(SYMBOLS)]
                optimization_symbol_index += 1
                optimization_market = 'future' if trade_futures else 'spot'
                optimization_exchange = exchange_future if trade_futures else exchange_spot
                optimization_result = run_walk_forward_optimization(
                    optimization_exchange,
                    optimization_symbol,
                    TIMEFRAME,
                    champion_params=champion_params,
                    market_type=optimization_market,
                )
                save_json(
                    {
                        'status': optimization_result.get('status', 'error'),
                        'generated_at': now,
                        'symbol': optimization_symbol,
                        'market_type': optimization_market,
                        'champion_params': optimization_result.get('champion_params', champion_params),
                        'challenger_params': optimization_result.get('challenger_params'),
                        'candidate_count': optimization_result.get('candidate_count', 0),
                        'selection_counts': optimization_result.get('selection_counts', {}),
                        'regime': optimization_result.get('regime', 'UNKNOWN'),
                        'cost_model': optimization_result.get('cost_model', {}),
                        'champion_metrics': optimization_result.get('champion', {}),
                        'challenger_metrics': optimization_result.get('challenger', {}),
                        'decision': optimization_result.get('decision', {}),
                        'folds': optimization_result.get('folds', []),
                        'note': 'Walk-forward proposal only; active parameters remain unchanged until manual review.',
                    },
                    'optimization_candidates.json',
                )
                last_optimization_time = now
                logging.info(
                    "[OPTIMIZATION] Stored walk-forward candidate status=%s; active rules unchanged.",
                    optimization_result.get('status', 'error'),
                )
                
            # 1.5 ADAPTIVE TUNING (Thông minh hơn mỗi 5 phút)
            if adaptive_tuner.should_tune(
                perf_tracker.get_performance_summary().get('total_trades', 0)
            ):
                tuning_exchange = exchange_future if trade_futures else exchange_spot
                regime_for_tune = detect_market_regime(
                    fetch_data(tuning_exchange, SYMBOLS[0], TIMEFRAME, limit=200)
                )
                adaptive_params = adaptive_tuner.tune(regime_for_tune)
                current_atr_sl_mult = adaptive_params.get('atr_sl_mult', current_atr_sl_mult)
                current_atr_tp_mult = adaptive_params.get('atr_tp_mult', ATR_TP_MULTIPLIER)
                current_rsi_thresh = int(adaptive_params.get('rsi_thresh', current_rsi_thresh))
                adaptive_risk_factor = adaptive_params.get('risk_factor', 1.0)
                
            # 2. AUTO-MUTATION (Skynet tự viết lại code mỗi 24h)
            if now - last_skynet_time >= 86400:
                logging.info("Skipping automatic Skynet evolution; use the reviewed dashboard action instead.")
                last_skynet_time = now
            
            today_pnl = get_daily_pnl()
            paper_risk = get_paper_risk_snapshot() if PAPER_TRADING else None
            risk_halt_entries = bool(
                paper_risk and paper_risk['daily_marked_pnl'] <= -MAX_DAILY_LOSS
            ) or (not PAPER_TRADING and today_pnl <= -MAX_DAILY_LOSS)
            if risk_halt_entries:
                logging.warning(
                    "🛑 Entry/DCA halt: marked daily PnL %.2f$ reached the %.2f$ loss limit; "
                    "existing positions remain managed for exits.",
                    paper_risk['daily_marked_pnl'] if paper_risk else today_pnl,
                    -MAX_DAILY_LOSS,
                )
                
            balance_spot = get_balance(exchange_spot, 'spot')
            balance_future = get_balance(exchange_future, 'future')
            
            total_equity = balance_spot if trade_spot else balance_future if trade_futures else 0.0
            risk_state_before = (
                risk_guard_state.get('date'),
                risk_guard_state.get('peak_equity'),
                risk_guard_state.get('halt_reason'),
            )
            risk_reasons = []
            current_day = datetime.now().strftime('%Y-%m-%d')
            risk_manager.reset_streak_if_new_day(current_day)
            if risk_guard_state.get('date') != current_day:
                risk_guard_state.update({
                    'date': current_day,
                    'peak_equity': total_equity,
                    'halt_reason': '',
                })
                max_peak_equity = total_equity
            if total_equity > max_peak_equity:
                max_peak_equity = total_equity
            risk_guard_state['peak_equity'] = max_peak_equity
            if max_peak_equity > 0:
                drawdown = max(0.0, (max_peak_equity - total_equity) / max_peak_equity)
                if drawdown >= MAX_EQUITY_DRAWDOWN_PCT:
                    risk_reasons.append(
                        f"drawdown {drawdown:.1%} >= {MAX_EQUITY_DRAWDOWN_PCT:.1%}"
                    )
            if risk_manager.consecutive_losses >= MAX_CONSECUTIVE_LOSSES:
                risk_reasons.append(
                    f"losing streak {risk_manager.consecutive_losses} >= {MAX_CONSECUTIVE_LOSSES}"
                )
            if risk_reasons:
                risk_halt_entries = True
                risk_guard_state['halt_reason'] = '; '.join(risk_reasons)
                if risk_guard_state['halt_reason'] != last_risk_halt_reason:
                    logging.warning(
                        "🛑 [RISK GUARD] Entry/DCA halted: %s; existing positions remain managed.",
                        risk_guard_state['halt_reason'],
                    )
                    last_risk_halt_reason = risk_guard_state['halt_reason']
            elif risk_guard_state.get('halt_reason'):
                risk_guard_state['halt_reason'] = ''
                last_risk_halt_reason = ''
            risk_state_after = (
                risk_guard_state.get('date'),
                risk_guard_state.get('peak_equity'),
                risk_guard_state.get('halt_reason'),
            )
            if risk_state_after != risk_state_before or time.time() - risk_guard_last_save >= 30:
                _save_risk_guard_state(risk_guard_state)
                risk_guard_last_save = time.time()
            
            sentiment_score, sentiment_status, is_extreme_fud = get_fear_and_greed_index()
            active_exchange = exchange_future if trade_futures else exchange_spot
            active_symbols = get_supported_symbols(active_exchange, SYMBOLS)
            current_prices = fetch_current_prices(active_exchange, active_symbols)
            # Settle hypothetical candidates using the same fresh batched prices
            # as the Paper loop. This never touches positions or Paper PnL.
            shadow_ledger.mark_prices(current_prices)

            def bounded_trade_margin(balance, kelly_factor):
                """Keep combined new-entry margin within the portfolio risk budget."""
                raw_margin = max(
                    0.0,
                    _finite_number(balance) * RISK_PER_TRADE_PCT
                    * max(0.0, _finite_number(kelly_factor))
                    * max(0.0, _finite_number(adaptive_risk_factor, 1.0)),
                )
                portfolio_cap = max(0.0, total_equity * MAX_PORTFOLIO_RISK_PCT)
                return min(raw_margin, portfolio_cap)
                
            def process_symbol(symbol):
                    futures_leverage = futures_leverages.get(symbol, 1)
                    df = fetch_data(active_exchange, symbol, TIMEFRAME, limit=200)
                    if not isinstance(df, pd.DataFrame) or len(df) < 3:
                        logging.warning(
                            "Skipping %s because market data is empty or too short (%s rows).",
                            symbol,
                            len(df) if isinstance(df, pd.DataFrame) else 0,
                        )
                        return
                    liquidity_ok, quote_volume, liquidity_reason = _assess_liquidity(df)
                    runtime_metrics.record_market(
                        symbol,
                        'accepted' if liquidity_ok else 'filtered',
                        quote_volume,
                        liquidity_reason,
                    )
                    liquidity_blocked = not liquidity_ok
                    has_existing_position = False
                    if not liquidity_ok:
                        with positions_lock:
                            has_existing_position = any(
                                key.startswith(f'{symbol}_')
                                for key in active_positions
                            )
                        if has_existing_position:
                            decision_funnel.record(
                                'liquidity_filter', symbol, 'HOLD',
                                regime='NOT_ANALYZED',
                                details=f'{liquidity_reason}; avg quote volume={quote_volume:.0f}',
                            )
                            logging.warning(
                                "Managing existing %s position despite liquidity filter; new entries stay blocked.",
                                symbol,
                            )
                        else:
                            logging.debug(
                                "Analyzing %s in shadow-only mode despite liquidity filter; no entry is allowed.",
                                symbol,
                            )
                    with positions_lock:
                        incompatible_positions = [
                            key for key, position in active_positions.items()
                            if key.startswith(f"{symbol}_")
                            and not _position_symbol_is_compatible(symbol, position, active_exchange)
                        ]
                    if incompatible_positions:
                        decision_funnel.record(
                            'symbol_reconciliation_required', symbol, 'HOLD',
                            regime='NOT_ANALYZED',
                            details='Persisted position symbol no longer matches the active exchange market.',
                        )
                        logging.error(
                            "Quarantining legacy position(s) %s: %s no longer matches the active exchange symbol. "
                            "No mark, close, DCA, or new entry will be attempted until reconciliation.",
                            ', '.join(incompatible_positions),
                            symbol,
                        )
                        return
                    current_price = _finite_number(current_prices.get(symbol), math.nan)
                    if not math.isfinite(current_price):
                        current_price = _finite_number(df.iloc[-1]['close'], math.nan)
                    if not math.isfinite(current_price) or current_price <= 0:
                        logging.warning("Skipping %s because the latest market price is invalid.", symbol)
                        return
                    # If the batched ticker endpoint was temporarily unavailable,
                    # reuse the already validated OHLCV close only to settle this
                    # symbol's Shadow observations.  This never changes positions,
                    # Paper PnL, or entry decisions.
                    _settle_shadow_with_ohlcv_fallback(
                        shadow_ledger, symbol, current_price, current_prices
                    )
                    if PAPER_TRADING:
                        with paper_mark_lock:
                            paper_mark_prices[symbol] = current_price
                
                    # TIẾN HÓA TOÁN HỌC (Online Machine Learning)
                    # Huấn luyện mô hình ngay lập tức với dữ liệu nến mới nhất
                    closed_candle = _closed_candle_key(df)
                    with last_training_candles_lock:
                        should_train = last_training_candles.get(symbol) != closed_candle
                        if should_train:
                            last_training_candles[symbol] = closed_candle
                    if should_train and not liquidity_blocked:
                        train_online_model(df, symbol=symbol)
                
                    # Phân tích Regime
                    regime_snapshot = get_market_regime_snapshot(df)
                    regime = regime_snapshot.get('regime', 'UNKNOWN')
                
                    # MULTI-TIMEFRAME: Tải thêm nến 1H để làm la bàn định hướng
                    try:
                        df_htf = fetch_data(active_exchange, symbol, '1h', limit=250)
                        if not isinstance(df_htf, pd.DataFrame) or len(df_htf) < 50:
                            df_htf = None
                    except Exception as e:
                        logging.warning(f"⚠️ Không lấy được dữ liệu 1H cho {symbol}, dùng tạm LTF. Lỗi: {e}")
                        df_htf = None
                
                    # Phân tích biểu đồ bằng Analyst Agent (thêm cột RSI, MACD vào df)
                    analysis = analyst.analyze(
                        symbol,
                        df,
                        df_htf,
                        current_rsi_thresh,
                        market_regime=regime_snapshot,
                    )
                    signal = analysis['signal']
                    raw_signal = str(analysis.get('raw_signal') or signal or 'HOLD').upper()

                    def record_shadow_candidate(reason, expected_value=None):
                        """Measure a blocked directional signal without opening it."""
                        if raw_signal not in {'BUY', 'SELL'}:
                            return
                        expected_pct = None
                        if isinstance(expected_value, dict):
                            expected_pct = expected_value.get('net_ev_pct')
                        shadow_ledger.record_candidate(
                            symbol,
                            raw_signal,
                            current_price,
                            closed_candle,
                            regime=regime,
                            expected_value_pct=expected_pct,
                            decision_reason=reason,
                            evidence={
                                'ml_prob': analysis.get('ml_prob'),
                                'ml_confidence': analysis.get('ml_confidence'),
                                'ml_is_reliable': analysis.get('ml_is_reliable'),
                                'ml_regime_reliable': analysis.get('ml_regime_reliable'),
                                'signal_quality': analysis.get('signal_quality'),
                                'vol_ratio': analysis.get('vol_ratio'),
                                'macro_trend': analysis.get('macro_trend'),
                                'atr': analysis.get('atr'),
                                'atr_sl_mult': current_atr_sl_mult,
                                'atr_tp_mult': current_atr_tp_mult,
                                'adaptive_risk_factor': adaptive_risk_factor,
                            },
                        )

                    if liquidity_blocked and not has_existing_position:
                        decision_funnel.record(
                            'liquidity_filter',
                            symbol,
                            raw_signal,
                            regime,
                            (analysis.get('expected_value') or {}).get('net_ev_pct'),
                            f'{liquidity_reason}; shadow-only analysis, entry remains blocked.',
                        )
                        record_shadow_candidate('liquidity_filter', analysis.get('expected_value'))
                        return

                    if signal == 'HOLD':
                        decision_funnel.record(
                            analysis.get('rejection_reason', 'no_signal'),
                            symbol,
                            analysis.get('raw_signal', 'HOLD'),
                            regime,
                            (analysis.get('expected_value') or {}).get('net_ev_pct'),
                            analysis.get('approval_reason'),
                        )
                        record_shadow_candidate(
                            analysis.get('rejection_reason') or 'filtered_before_entry',
                            analysis.get('expected_value'),
                        )
                    atr = _finite_number(analysis['atr'], 0.0)
                    ml_prob = analysis['ml_prob']
                    if atr <= 0:
                        signal = 'HOLD'
                        decision_funnel.record(
                            'atr_unavailable',
                            symbol,
                            analysis.get('raw_signal', 'HOLD'),
                            regime,
                            None,
                            'ATR chưa hợp lệ nên không mở lệnh mới.',
                        )
                        record_shadow_candidate('atr_unavailable')
                        logging.warning("Skipping new %s entries because ATR is unavailable.", symbol)
                    if signal in {'BUY', 'SELL'}:
                        analysis['expected_value'] = calculate_expected_value(
                            signal,
                            current_price,
                            atr,
                            current_atr_sl_mult,
                            current_atr_tp_mult,
                            ml_prob,
                        )
                
                    # ĐỌC RSI sau khi analyze() đã tính — tránh BUG-03 (RSI luôn = 50)
                    rsi_value = df.iloc[-2].get('RSI', 50) if 'RSI' in df.columns else 50
                    with positions_lock:
                        hold_active_count = len(active_positions) + len(pending_entries)
                    hold_state = risk_manager.get_dqn_state(
                        sentiment_score,
                        analysis['macro_trend'],
                        rsi_value,
                        hold_active_count,
                        ml_prob,
                        analysis.get('ml_confidence', 0.0),
                        regime,
                            analysis.get('memory_penalty', 0.0),
                    )
                    risk_manager.process_deferred_holds(symbol, df, hold_state)
                    if signal == 'HOLD' and analysis.get('raw_signal') in {'BUY', 'SELL'}:
                        risk_manager.record_deferred_hold(
                            symbol,
                            df,
                            analysis['raw_signal'],
                            hold_state,
                            analysis.get('approval_reason', 'filtered by local analysis'),
                        )
                
                    # Read the daily PnL before taking positions_lock.  The PnL
                    # file has its own lock; acquiring it while holding the
                    # position lock can deadlock a concurrent state reader.
                    daily_pnl_for_management = get_daily_pnl()
                    deferred_daily_pnl = 0.0

                    # CRIT-03 FIX: Bảo vệ toàn bộ logic đọc/ghi active_positions bằng lock
                    # list() để tránh RuntimeError khi iterate + delete đồng thời
                    with positions_lock:
                        # --- QUẢN LÝ LỆNH ĐANG GỒNG ---
                        keys_to_remove = []
                        for pos_key, pos in list(active_positions.items()):
                            if not pos_key.startswith(f"{symbol}_"): continue

                            if not _normalize_position_for_management(pos):
                                logging.error(
                                    "Position %s has invalid persisted data; it remains blocked from new entries until reconciled.",
                                    pos_key,
                                )
                                continue
                            pos_market = pos_key.rsplit('_', 1)[1]  # 'SPOT' or 'FUTURE'
                            pos_type = pos.get('type', 'LONG')
                            avg_price = pos['average_price']
                            if pos_market == 'FUTURE':
                                position_leverage = _position_leverage(
                                    pos,
                                    futures_leverage,
                                    EFFECTIVE_MAX_LEVERAGE if PAPER_TRADING else MAX_LEVERAGE,
                                )
                            else:
                                position_leverage = 1

                            if pos_type == 'LONG':
                                if current_price > pos.get('highest_price', avg_price):
                                    pos['highest_price'] = current_price
                                    _save_positions_unlocked(active_positions)  # BUG-5 FIX: inside positions_lock

                                highest_price = pos.get('highest_price', avg_price)

                                profit_usdt, profit_pct = _position_pnl(
                                    pos, current_price, pos_market
                                )

                                # SMART DCA LONG
                                if (
                                    DCA_ENABLED
                                    and not risk_halt_entries
                                    and _can_dca_position(pos, current_price, 'LONG')
                                    and atr > 0
                                    and daily_pnl_for_management > -MAX_DAILY_LOSS
                                ):
                                    dca_step = pos['dca_steps'] + 1
                                    kelly_f = pos.get('kelly_factor', 1.0)
                                    adapt_f = pos.get('adaptive_risk_factor', 1.0)
                                    base_usdt = (balance_spot if pos_market == 'SPOT' else balance_future) * RISK_PER_TRADE_PCT * kelly_f * adapt_f
                                    dca_amount_usdt = base_usdt * (DCA_MULTIPLIER ** dca_step)
                                    requested_dca_coin = dca_amount_usdt / current_price if pos_market == 'SPOT' else (dca_amount_usdt * position_leverage) / current_price

                                    ex = exchange_spot if pos_market == 'SPOT' else exchange_future
                                    order_result = _place_order_while_managing_position(
                                        ex, symbol, 'buy', requested_dca_coin, pos_market.lower()
                                    )
                                    dca_amount_coin = _filled_amount(order_result, requested_dca_coin)
                                    if dca_amount_coin <= 0:
                                        logging.error(
                                            f"❌ [DCA LONG] Thất bại cho {pos_key}, thử lại vòng sau: "
                                            f"{getattr(order_result, 'error', '')}"
                                        )
                                        continue  # CRIT-02 FIX

                                    dca_fill_price = _execution_price(order_result, current_price)
                                    if dca_fill_price <= 0:
                                        logging.error("Could not determine the DCA fill price for %s", pos_key)
                                        continue
                                    dca_amount_usdt = dca_amount_coin * dca_fill_price
                                    if pos_market == 'FUTURE':
                                        dca_amount_usdt /= position_leverage
                                    if not order_result.complete:
                                        logging.warning(
                                            f"⚠️ [DCA LONG] {pos_key} khớp một phần "
                                            f"{dca_amount_coin:.8f}/{requested_dca_coin:.8f}."
                                        )

                                    new_total_usdt = pos['total_amount_usdt'] + dca_amount_usdt
                                    new_total_coin = pos['total_amount_coin'] + dca_amount_coin
                                    old_notional = pos['total_amount_coin'] * pos['average_price']
                                    new_notional = dca_amount_coin * dca_fill_price
                                    new_avg_price = (old_notional + new_notional) / new_total_coin
                                    new_sl_price = _dca_stop_price(
                                        pos, new_avg_price, atr, 'LONG', current_atr_sl_mult
                                    )
                                    new_tp_price = new_avg_price + (current_atr_tp_mult * atr)

                                    logging.info(f"🔄 [DCA LONG {dca_step}] {pos_key} tại {current_price}$. Giá TB: {new_avg_price:.2f}$")
                                    pos['average_price'] = new_avg_price
                                    pos['last_price'] = dca_fill_price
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
                                    order_result = _place_order_while_managing_position(
                                        ex, symbol, 'sell', scale_amount, pos_market.lower(), reduce_only=True
                                    )
                                    filled_scale_amount = _filled_amount(order_result, scale_amount)
                                    if filled_scale_amount > 0:
                                        scale_exit_price = _execution_price(order_result, current_price)
                                        scale_profit_usdt, scale_profit_pct = _position_pnl(
                                            pos, scale_exit_price, pos_market, filled_scale_amount
                                        )
                                        perf_tracker.record_trade(
                                            symbol, 'LONG', avg_price, scale_exit_price,
                                            scale_profit_usdt, scale_profit_pct,
                                            mode='paper' if PAPER_TRADING else 'live',
                                            event='scale_out',
                                            regime=regime,
                                        )
                                        
                                        # HFT FIX: Cập nhật PNL, Kelly và DQN cho lệnh Scale-out
                                        deferred_daily_pnl += scale_profit_usdt
                                        
                                        _reduce_local_position(pos, filled_scale_amount)
                                        tolerance = max(1e-12, scale_amount * 1e-8)
                                        pos['scaled_out'] = filled_scale_amount >= scale_amount - tolerance
                                        pos['sl_price'] = avg_price  # Dịch SL về Hòa Vốn
                                        _save_positions_unlocked(active_positions)  # BUG-5 FIX: inside positions_lock
                                        if order_result.complete:
                                            logging.info(f"💎 [CHỐT TỪNG PHẦN] Đã chốt 50% lệnh {pos_key} tại {current_price}$ (+{scale_profit_usdt:.2f}$). Dịch SL về hòa vốn!")
                                        else:
                                            logging.warning(
                                                f"⚠️ [SCALE OUT LONG] {pos_key} khớp một phần "
                                                f"{filled_scale_amount:.8f}/{scale_amount:.8f}; giữ trạng thái còn lại."
                                            )
                                    else:
                                        logging.error(
                                            f"❌ [SCALE OUT LONG] Thất bại cho {pos_key}, thử lại vòng sau: "
                                            f"{getattr(order_result, 'error', '')}"
                                        )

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
                                    requested_close_amount = pos['total_amount_coin']
                                    order_result = _place_order_while_managing_position(
                                        ex, symbol, 'sell', requested_close_amount,
                                        pos_market.lower(), reduce_only=True
                                    )
                                    filled_close_amount = _filled_amount(order_result, requested_close_amount)
                                    if filled_close_amount > 0:
                                        close_exit_price = _execution_price(order_result, current_price)
                                        realized_profit_usdt, realized_profit_pct = _position_pnl(
                                            pos, close_exit_price, pos_market, filled_close_amount
                                        )
                                        fully_closed = _reduce_local_position(pos, filled_close_amount)
                                        msg = (
                                            f"🛡️ [{'ĐÓNG' if fully_closed else 'ĐÓNG MỘT PHẦN'} {pos_key}] "
                                            f"tại {current_price}$ (Lợi nhuận: {realized_profit_usdt:.2f}$ | "
                                            f"{realized_profit_pct*100:.2f}%)"
                                        )
                                        logging.info(msg)
                                        is_win = realized_profit_usdt > 0
                                        if fully_closed:
                                            risk_manager.record_trade_result(is_win)
                                        perf_tracker.record_trade(
                                            symbol, 'LONG', avg_price, close_exit_price,
                                            realized_profit_usdt, realized_profit_pct,
                                            mode='paper' if PAPER_TRADING else 'live',
                                            event='close' if fully_closed else 'scale_out',
                                            regime=regime,
                                        )
                                        if fully_closed:
                                            state_array = _position_dqn_state(pos, risk_manager, sentiment_score, analysis['macro_trend'], rsi_value, len(active_positions))
                                            q_reward = realized_profit_pct * 100
                                            risk_manager.update_dqn_reward(state_array, 'BUY', q_reward)
                                        if fully_closed and realized_profit_usdt < 0:
                                            rsi = df.iloc[-1].get('RSI', 50)
                                            macd_line = df.iloc[-1].get('MACD_line', 0)
                                            macd_signal = df.iloc[-1].get('MACD_signal', 0)
                                            _reflect_on_loss_async(
                                                symbol, 'LONG', avg_price, close_exit_price,
                                                realized_profit_usdt, rsi, macd_line, macd_signal,
                                            )
                                            cooldown_until[symbol] = time.time() + COOLDOWN_SECONDS
                                            logging.info(f"⏸️ [COOLDOWN] {symbol} nghỉ ngơi {COOLDOWN_SECONDS//60} phút sau khi bị stoploss.")
                                        deferred_daily_pnl += realized_profit_usdt
                                        if fully_closed:
                                            keys_to_remove.append(pos_key)
                                        else:
                                            _save_positions_unlocked(active_positions)
                                            logging.warning(
                                                f"⚠️ [CLOSE LONG] {pos_key} khớp một phần "
                                                f"{filled_close_amount:.8f}/{requested_close_amount:.8f}; sẽ xử lý phần còn lại."
                                            )
                                    else:
                                        logging.error(
                                            f"❌ [CLOSE LONG] Thất bại cho {pos_key}, thử lại vòng sau: "
                                            f"{getattr(order_result, 'error', '')}"
                                        )

                            elif pos_type == 'SHORT':
                                if current_price < pos.get('lowest_price', avg_price):
                                    pos['lowest_price'] = current_price
                                    _save_positions_unlocked(active_positions)  # BUG-5 FIX: inside positions_lock

                                lowest_price = pos.get('lowest_price', avg_price)
                                profit_usdt, profit_pct = _position_pnl(
                                    pos, current_price, pos_market
                                )

                                # SMART DCA SHORT
                                if (
                                    DCA_ENABLED
                                    and not risk_halt_entries
                                    and _can_dca_position(pos, current_price, 'SHORT')
                                    and atr > 0
                                    and daily_pnl_for_management > -MAX_DAILY_LOSS
                                ):
                                    dca_step = pos['dca_steps'] + 1
                                    kelly_f = pos.get('kelly_factor', 1.0)
                                    adapt_f = pos.get('adaptive_risk_factor', 1.0)
                                    base_usdt = balance_future * RISK_PER_TRADE_PCT * kelly_f * adapt_f
                                    dca_amount_usdt = base_usdt * (DCA_MULTIPLIER ** dca_step)
                                    requested_dca_coin = (dca_amount_usdt * position_leverage) / current_price

                                    order_result = _place_order_while_managing_position(
                                        exchange_future, symbol, 'sell', requested_dca_coin, 'future'
                                    )
                                    dca_amount_coin = _filled_amount(order_result, requested_dca_coin)
                                    if dca_amount_coin <= 0:
                                        logging.error(
                                            f"❌ [DCA SHORT] Thất bại cho {pos_key}, thử lại vòng sau: "
                                            f"{getattr(order_result, 'error', '')}"
                                        )
                                        continue  # CRIT-02 FIX

                                    dca_fill_price = _execution_price(order_result, current_price)
                                    if dca_fill_price <= 0:
                                        logging.error("Could not determine the DCA fill price for %s", pos_key)
                                        continue
                                    dca_amount_usdt = dca_amount_coin * dca_fill_price / position_leverage
                                    if not order_result.complete:
                                        logging.warning(
                                            f"⚠️ [DCA SHORT] {pos_key} khớp một phần "
                                            f"{dca_amount_coin:.8f}/{requested_dca_coin:.8f}."
                                        )

                                    new_total_usdt = pos['total_amount_usdt'] + dca_amount_usdt
                                    new_total_coin = pos['total_amount_coin'] + dca_amount_coin
                                    old_notional = pos['total_amount_coin'] * pos['average_price']
                                    new_notional = dca_amount_coin * dca_fill_price
                                    new_avg_price = (old_notional + new_notional) / new_total_coin
                                    new_sl_price = _dca_stop_price(
                                        pos, new_avg_price, atr, 'SHORT', current_atr_sl_mult
                                    )
                                    new_tp_price = new_avg_price - (current_atr_tp_mult * atr)

                                    logging.info(f"🔄 [DCA SHORT {dca_step}] {pos_key} tại {current_price}$. Giá TB: {new_avg_price:.2f}$")
                                    pos['average_price'] = new_avg_price
                                    pos['last_price'] = dca_fill_price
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
                                    order_result = _place_order_while_managing_position(
                                        exchange_future, symbol, 'buy', scale_amount,
                                        'future', reduce_only=True
                                    )
                                    filled_scale_amount = _filled_amount(order_result, scale_amount)
                                    if filled_scale_amount > 0:
                                        scale_exit_price = _execution_price(order_result, current_price)
                                        scale_profit_usdt, scale_profit_pct = _position_pnl(
                                            pos, scale_exit_price, pos_market, filled_scale_amount
                                        )
                                        perf_tracker.record_trade(
                                            symbol, 'SHORT', avg_price, scale_exit_price,
                                            scale_profit_usdt, scale_profit_pct,
                                            mode='paper' if PAPER_TRADING else 'live',
                                            event='scale_out',
                                            regime=regime,
                                        )
                                        
                                        # HFT FIX: Cập nhật PNL, Kelly và DQN cho lệnh Scale-out
                                        deferred_daily_pnl += scale_profit_usdt
                                        
                                        _reduce_local_position(pos, filled_scale_amount)
                                        tolerance = max(1e-12, scale_amount * 1e-8)
                                        pos['scaled_out'] = filled_scale_amount >= scale_amount - tolerance
                                        pos['sl_price'] = avg_price  # Dịch SL về Hòa Vốn
                                        _save_positions_unlocked(active_positions)  # BUG-5 FIX: inside positions_lock
                                        if order_result.complete:
                                            logging.info(f"💎 [CHỐT TỪNG PHẦN] Đã chốt 50% lệnh SHORT {pos_key} tại {current_price}$ (+{scale_profit_usdt:.2f}$)!")
                                        else:
                                            logging.warning(
                                                f"⚠️ [SCALE OUT SHORT] {pos_key} khớp một phần "
                                                f"{filled_scale_amount:.8f}/{scale_amount:.8f}; giữ trạng thái còn lại."
                                            )
                                    else:
                                        logging.error(
                                            f"❌ [SCALE OUT SHORT] Thất bại cho {pos_key}, thử lại vòng sau: "
                                            f"{getattr(order_result, 'error', '')}"
                                        )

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
                                    requested_close_amount = pos['total_amount_coin']
                                    order_result = _place_order_while_managing_position(
                                        exchange_future, symbol, 'buy', requested_close_amount,
                                        'future', reduce_only=True
                                    )
                                    filled_close_amount = _filled_amount(order_result, requested_close_amount)
                                    if filled_close_amount > 0:
                                        close_exit_price = _execution_price(order_result, current_price)
                                        realized_profit_usdt, realized_profit_pct = _position_pnl(
                                            pos, close_exit_price, pos_market, filled_close_amount
                                        )
                                        fully_closed = _reduce_local_position(pos, filled_close_amount)
                                        msg = (
                                            f"🛡️ [{'ĐÓNG' if fully_closed else 'ĐÓNG MỘT PHẦN'} {pos_key}] "
                                            f"tại {current_price}$ (Lợi nhuận: {realized_profit_usdt:.2f}$ | "
                                            f"{realized_profit_pct*100:.2f}%)"
                                        )
                                        logging.info(msg)
                                        is_win = realized_profit_usdt > 0
                                        if fully_closed:
                                            risk_manager.record_trade_result(is_win)
                                        perf_tracker.record_trade(
                                            symbol, 'SHORT', avg_price, close_exit_price,
                                            realized_profit_usdt, realized_profit_pct,
                                            mode='paper' if PAPER_TRADING else 'live',
                                            event='close' if fully_closed else 'scale_out',
                                            regime=regime,
                                        )
                                        if fully_closed:
                                            state_array = _position_dqn_state(pos, risk_manager, sentiment_score, analysis['macro_trend'], rsi_value, len(active_positions))
                                            q_reward = realized_profit_pct * 100
                                            risk_manager.update_dqn_reward(state_array, 'SELL', q_reward)
                                        if fully_closed and realized_profit_usdt < 0:
                                            rsi = df.iloc[-1].get('RSI', 50)
                                            macd_line = df.iloc[-1].get('MACD_line', 0)
                                            macd_signal = df.iloc[-1].get('MACD_signal', 0)
                                            _reflect_on_loss_async(
                                                symbol, 'SHORT', avg_price, close_exit_price,
                                                realized_profit_usdt, rsi, macd_line, macd_signal,
                                            )
                                            cooldown_until[symbol] = time.time() + COOLDOWN_SECONDS
                                            logging.info(f"⏸️ [COOLDOWN] {symbol} nghỉ ngơi {COOLDOWN_SECONDS//60} phút sau khi bị stoploss.")
                                        deferred_daily_pnl += realized_profit_usdt
                                        if fully_closed:
                                            keys_to_remove.append(pos_key)
                                        else:
                                            _save_positions_unlocked(active_positions)
                                            logging.warning(
                                                f"⚠️ [CLOSE SHORT] {pos_key} khớp một phần "
                                                f"{filled_close_amount:.8f}/{requested_close_amount:.8f}; sẽ xử lý phần còn lại."
                                            )
                                    else:
                                        logging.error(
                                            f"❌ [CLOSE SHORT] Thất bại cho {pos_key}, thử lại vòng sau: "
                                            f"{getattr(order_result, 'error', '')}"
                                        )



                    # PnL persistence is deliberately outside positions_lock.
                    if deferred_daily_pnl:
                        update_daily_pnl(deferred_daily_pnl)

                    with positions_lock:
                        if keys_to_remove:
                            for k in keys_to_remove:
                                active_positions.pop(k, None)
                            _save_positions_unlocked(active_positions)

                        spot_key = f"{symbol}_SPOT"
                        future_key = f"{symbol}_FUTURE"
                        can_open_spot = trade_spot and spot_key not in active_positions
                        can_open_future = (
                            trade_futures
                            and future_key not in active_positions
                            and (PAPER_TRADING or futures_leverage_details[symbol].get("verified"))
                            and configured_futures_leverages.get(symbol) == futures_leverage
                        )
                        risk_positions = {
                            key: dict(value)
                            for key, value in active_positions.items()
                            if isinstance(value, dict)
                        }
                        risk_positions.update(
                            {key: dict(value) for key, value in pending_entries.items()}
                        )
                
                    # COOLDOWN CHECK: Bỏ qua symbol đang trong thời gian hồi chiêu
                    if symbol in cooldown_until and time.time() < cooldown_until[symbol]:
                        remaining = int(cooldown_until[symbol] - time.time())
                        if loop_count % 30 == 0:  # Log mỗi 10 phút
                            logging.info(f"⏸️ {symbol} đang cooldown, còn {remaining//60} phút.")
                        return
                    elif symbol in cooldown_until:
                        del cooldown_until[symbol]  # Hết cooldown, xóa để cho vào lệnh mới
                
                    if risk_halt_entries and signal in {'BUY', 'SELL'}:
                        decision_funnel.record(
                            'risk_halt_entries',
                            symbol,
                            signal,
                            regime,
                            (analysis.get('expected_value') or {}).get('net_ev_pct'),
                            'Đã chạm giới hạn lỗ/ drawdown; chỉ quản lý vị thế cũ.',
                        )
                        record_shadow_candidate('risk_halt_entries', analysis.get('expected_value'))

                    if signal in {'BUY', 'SELL'} and not (can_open_spot or can_open_future):
                        record_shadow_candidate('position_slot_unavailable', analysis.get('expected_value'))
                    elif signal in {'BUY', 'SELL'} and not liquidity_ok:
                        record_shadow_candidate('liquidity_filter', analysis.get('expected_value'))

                    if (can_open_spot or can_open_future) and liquidity_ok and not risk_halt_entries:
                    
                        if signal == 'BUY':
                            ex_check = exchange_future if can_open_future else exchange_spot
                            is_safe, kelly_factor, risk_reason = risk_manager.assess_risk(
                                ex_check,
                                symbol,
                                signal,
                                ml_prob,
                                sentiment_score,
                                is_extreme_fud,
                                risk_positions,
                                analysis['macro_trend'],
                                rsi_value,
                                regime,
                                analysis.get('memory_penalty', 0.0),
                                analysis.get('ml_confidence', 0.0),
                                analysis.get('expected_value'),
                            )
                        
                            if not is_safe:
                                risk_gate = _risk_gate_reason(risk_reason)
                                decision_funnel.record(
                                    risk_gate,
                                    symbol,
                                    signal,
                                    regime,
                                    (analysis.get('expected_value') or {}).get('net_ev_pct'),
                                    risk_reason,
                                )
                                risk_manager.record_deferred_hold(
                                    symbol, df, signal, hold_state, risk_reason
                                )
                                record_shadow_candidate(risk_gate, analysis.get('expected_value'))
                                logging.info(f"🛡️ Hủy lệnh BUY {symbol}: {risk_reason}")
                                return  # return là đúng ở đây: thoát process_symbol để tiết kiệm tài nguyên (không có positions nào cần quản lý cho symbol này)
                            
                            if not analysis.get('is_local_approved', False):
                                record_shadow_candidate('local_approval_gate', analysis.get('expected_value'))
                                logging.info(f"🧭 [CỔNG CỤC BỘ TỪ CHỐI BUY] {symbol}: {analysis.get('approval_reason', 'Không đạt điều kiện nội bộ')}")
                                return  # return đúng ở đây (positions đã được xử lý, chỉ bỏ qua mở mới)

                            entry_dqn_state = risk_manager.get_dqn_state(
                                sentiment_score,
                                analysis['macro_trend'],
                                rsi_value,
                                len(risk_positions),
                                ml_prob,
                                analysis.get('ml_confidence', 0.0),
                                regime,
                                analysis.get('memory_penalty', 0.0),
                            )
                            
                            # MỞ LỆNH SPOT
                            if can_open_spot:
                                reserved, reserve_reason = reserve_entry(spot_key, symbol, 'BUY')
                                if not reserved:
                                    logging.info(f"🛡️ Hủy lệnh BUY {symbol}: {reserve_reason}")
                                    return
                                dynamic_trade_amount = bounded_trade_margin(balance_spot, kelly_factor)
                                amount_coin = dynamic_trade_amount / current_price
                                try:
                                    success = executioner.execute_twap_order(exchange_spot, symbol, 'buy', amount_coin, 'spot', chunks=1)
                                    if success.submitted_amount > 0:
                                        amount_coin = success.submitted_amount
                                        entry_price = _execution_price(success, current_price)
                                        dynamic_trade_amount = amount_coin * entry_price
                                        sl_price = entry_price - (current_atr_sl_mult * atr)
                                        tp_price = entry_price + (current_atr_tp_mult * atr)
                                        if not success.complete:
                                            logging.warning(f"Partial Spot entry for {symbol}; tracking submitted amount.")
                                        logging.info(f"🚀 [MỞ SPOT LONG] {symbol} | Vốn: {dynamic_trade_amount:.2f}$ | Quality: {analysis.get('signal_quality', 'N/A')} | Vol: {analysis.get('vol_ratio', 1.0):.1f}x | Lý do: {analysis.get('approval_reason', '')}")
                                        release_entry(spot_key, {
                                            'type': 'LONG',
                                            'average_price': entry_price, 'last_price': entry_price, 'highest_price': entry_price,
                                            'sl_price': sl_price, 'tp_price': tp_price,
                                            'total_amount_usdt': dynamic_trade_amount, 'total_amount_coin': amount_coin,
                                            'dca_steps': 0, 'scaled_out': False,
                                            'exchange_symbol': resolve_exchange_symbol(exchange_spot, symbol) or symbol,
                                            'real_order': not PAPER_TRADING and _has_exchange_credentials(exchange_spot),
                                            'mode': 'paper' if PAPER_TRADING else 'live',
                                            'kelly_factor': kelly_factor, 'adaptive_risk_factor': adaptive_risk_factor,
                                            'dqn_state': entry_dqn_state,
                                        })
                                finally:
                                    release_entry(spot_key)
                            
                            # MỞ LỆNH FUTURES LONG
                            if can_open_future:
                                reserved, reserve_reason = reserve_entry(future_key, symbol, 'BUY')
                                if not reserved:
                                    logging.info(f"🛡️ Hủy lệnh BUY {symbol}: {reserve_reason}")
                                    return
                                dynamic_trade_amount = bounded_trade_margin(balance_future, kelly_factor)
                                amount_coin = (dynamic_trade_amount * futures_leverage) / current_price
                                try:
                                    success = executioner.execute_twap_order(exchange_future, symbol, 'buy', amount_coin, 'future', chunks=1)
                                    if success.submitted_amount > 0:
                                        amount_coin = success.submitted_amount
                                        entry_price = _execution_price(success, current_price)
                                        dynamic_trade_amount = amount_coin * entry_price / futures_leverage
                                        sl_price = entry_price - (current_atr_sl_mult * atr)
                                        tp_price = entry_price + (current_atr_tp_mult * atr)
                                        if not success.complete:
                                            logging.warning(f"Partial Futures long entry for {symbol}; tracking submitted amount.")
                                        logging.info(f"🚀 [MỞ FUTURE LONG] {symbol} (x{futures_leverage}) | Vốn: {dynamic_trade_amount:.2f}$ | Lý do: {analysis.get('approval_reason', '')}")
                                        release_entry(future_key, {
                                            'type': 'LONG',
                                            'average_price': entry_price, 'last_price': entry_price, 'highest_price': entry_price,
                                            'sl_price': sl_price, 'tp_price': tp_price,
                                            'total_amount_usdt': dynamic_trade_amount, 'total_amount_coin': amount_coin,
                                            'dca_steps': 0, 'scaled_out': False,
                                            'exchange_symbol': resolve_exchange_symbol(exchange_future, symbol) or symbol,
                                            'real_order': not PAPER_TRADING and _has_exchange_credentials(exchange_future),
                                            'mode': 'paper' if PAPER_TRADING else 'live',
                                            'kelly_factor': kelly_factor, 'adaptive_risk_factor': adaptive_risk_factor,
                                            'dqn_state': entry_dqn_state,
                                            'leverage': futures_leverage,
                                        })
                                finally:
                                    release_entry(future_key)
                        elif signal == 'SELL' and can_open_future:
                            is_safe, kelly_factor, risk_reason = risk_manager.assess_risk(
                                exchange_future,
                                symbol,
                                signal,
                                ml_prob,
                                sentiment_score,
                                is_extreme_fud,
                                risk_positions,
                                analysis['macro_trend'],
                                rsi_value,
                                regime,
                                analysis.get('memory_penalty', 0.0),
                                analysis.get('ml_confidence', 0.0),
                                analysis.get('expected_value'),
                            )
                            if not is_safe:
                                risk_gate = _risk_gate_reason(risk_reason)
                                decision_funnel.record(
                                    risk_gate,
                                    symbol,
                                    signal,
                                    regime,
                                    (analysis.get('expected_value') or {}).get('net_ev_pct'),
                                    risk_reason,
                                )
                                risk_manager.record_deferred_hold(
                                    symbol, df, signal, hold_state, risk_reason
                                )
                                record_shadow_candidate(risk_gate, analysis.get('expected_value'))
                                logging.info(f"🛡️ Hủy lệnh SHORT {symbol}: {risk_reason}")
                                return
                            
                            if not analysis.get('is_local_approved', False):
                                record_shadow_candidate('local_approval_gate', analysis.get('expected_value'))
                                logging.info(f"🧭 [CỔNG CỤC BỘ TỪ CHỐI SHORT] {symbol}: {analysis.get('approval_reason', 'Không đạt điều kiện nội bộ')}")
                                return  # return đúng ở đây (positions đã được xử lý)

                            entry_dqn_state = risk_manager.get_dqn_state(
                                sentiment_score,
                                analysis['macro_trend'],
                                rsi_value,
                                len(risk_positions),
                                ml_prob,
                                analysis.get('ml_confidence', 0.0),
                                regime,
                                analysis.get('memory_penalty', 0.0),
                            )
                            
                            reserved, reserve_reason = reserve_entry(future_key, symbol, 'SELL')
                            if not reserved:
                                logging.info(f"🛡️ Hủy lệnh SHORT {symbol}: {reserve_reason}")
                                return
                            dynamic_trade_amount = bounded_trade_margin(balance_future, kelly_factor)
                            amount_coin = (dynamic_trade_amount * futures_leverage) / current_price
                            try:
                                success = executioner.execute_twap_order(exchange_future, symbol, 'sell', amount_coin, 'future', chunks=1)
                                if success.submitted_amount > 0:
                                    amount_coin = success.submitted_amount
                                    entry_price = _execution_price(success, current_price)
                                    dynamic_trade_amount = amount_coin * entry_price / futures_leverage
                                    sl_price = entry_price + (current_atr_sl_mult * atr)
                                    tp_price = entry_price - (current_atr_tp_mult * atr)
                                    if not success.complete:
                                        logging.warning(f"Partial Futures short entry for {symbol}; tracking submitted amount.")
                                    logging.info(f"📉 [MỞ FUTURE SHORT] {symbol} (x{futures_leverage}) | Vốn: {dynamic_trade_amount:.2f}$ | Lý do: {analysis.get('approval_reason', '')}")
                                    release_entry(future_key, {
                                        'type': 'SHORT',
                                        'average_price': entry_price, 'last_price': entry_price, 'lowest_price': entry_price,
                                        'sl_price': sl_price, 'tp_price': tp_price,
                                        'total_amount_usdt': dynamic_trade_amount, 'total_amount_coin': amount_coin,
                                        'dca_steps': 0, 'scaled_out': False,
                                        'exchange_symbol': resolve_exchange_symbol(exchange_future, symbol) or symbol,
                                        'real_order': not PAPER_TRADING and _has_exchange_credentials(exchange_future),
                                        'mode': 'paper' if PAPER_TRADING else 'live',
                                        'kelly_factor': kelly_factor, 'adaptive_risk_factor': adaptive_risk_factor,
                                        'dqn_state': entry_dqn_state,
                                        'leverage': futures_leverage,
                                    })
                            finally:
                                release_entry(future_key)
                    

            # Chạy đa luồng cho các symbol
            if active_symbols:
                with ThreadPoolExecutor(max_workers=min(4, len(active_symbols))) as executor:
                    futures = []
                    for sym in active_symbols:
                        futures.append(executor.submit(process_symbol, sym))
                        time.sleep(SYMBOL_SUBMISSION_JITTER_SECONDS)
                    for future in as_completed(futures):
                        try:
                            future.result()
                        except Exception as e:
                            logging.error(f"⚠️ Lỗi khi xử lý 1 cặp coin: {e}")
                            logging.error(traceback.format_exc())
            else:
                logging.warning("No supported symbols are available for the active market.")
            
            scan_duration = time.perf_counter() - scan_started
            runtime_metrics.record_latency(
                'scan', scan_duration * 1000, symbol=f'{len(active_symbols)} symbols'
            )
            if (loop_count + 1) % 10 == 0:
                logging.info(
                    "[LATENCY] Scan %s symbols finished in %.2fs; next scan interval %.1fs.",
                    len(SYMBOLS),
                    scan_duration,
                    SCAN_INTERVAL_SECONDS,
                )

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
            time.sleep(SCAN_INTERVAL_SECONDS)
            
        except Exception as e:
            logging.error(f"⚠️ [LOI] Bot gặp sự cố: {e}")
            logging.error(traceback.format_exc())
            time.sleep(10)

if __name__ == "__main__":
    instance_lock = ProcessInstanceLock(INSTANCE_LOCK_FILE)
    if not instance_lock.acquire():
        logging.error("Another main.py instance is already running; refusing duplicate startup.")
        raise SystemExit(2)
    try:
        write_heartbeat(
            HEARTBEAT_FILE,
            {
                'pid': os.getpid(),
                'status': 'starting',
                'mode': 'paper' if PAPER_TRADING else 'live',
            },
        )
        run_bot()
    finally:
        remove_heartbeat(HEARTBEAT_FILE)
        instance_lock.close()

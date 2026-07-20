import hashlib
import json
import logging
import math
import os
import tempfile
import threading
import time
from dotenv import load_dotenv
from groq import Groq
from openai import OpenAI

# The project-specific .env must win over an empty/stale user environment
# variable when the dashboard starts a child bot process.
load_dotenv(override=True)

API_KEY = os.getenv('BINANCE_API_KEY')
SECRET_KEY = os.getenv('BINANCE_SECRET_KEY')
PAPER_TRADING = os.getenv('PAPER_TRADING', 'true').strip().lower() in {'1', 'true', 'yes', 'on'}
LIVE_TRADING_ACKNOWLEDGED = (
    os.getenv('LIVE_TRADING_ACK', '').strip() == 'I_ACCEPT_LIVE_TRADING_RISK'
)


def _env_flag(name, default=False):
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {'1', 'true', 'yes', 'on'}


def _env_float(name, default):
    try:
        value = float(os.getenv(name, default))
    except (TypeError, ValueError):
        return float(default)
    return value if math.isfinite(value) else float(default)


# Bound exchange calls so one unavailable endpoint cannot stall the scan loop.
EXCHANGE_TIMEOUT_MS = max(
    3_000,
    min(30_000, int(_env_float('EXCHANGE_TIMEOUT_MS', 10_000))),
)


# External LLM providers must never be on the critical trading path.  The bot
# can still learn locally through its ML and DQN components while this remains
# disabled.
EXTERNAL_AI_ENABLED = _env_flag('EXTERNAL_AI_ENABLED', False)
DQN_DECISION_MODE = 'advisory'
SKYNET_EVOLUTION_ENABLED = _env_flag('SKYNET_EVOLUTION_ENABLED', False)
DCA_ENABLED = _env_flag('DCA_ENABLED', False)

# Trí Tuệ Nhân Tạo Sinh Tạo (Groq Llama 3) - Băng chuyền xoay vòng API Key
raw_keys = os.getenv('GROQ_API_KEYS', os.getenv('GROQ_API_KEY', ''))
GROQ_API_KEYS = [{"type": "groq", "key": k.strip()} for k in raw_keys.split(',') if k.strip()]

openrouter_key = os.getenv('OPENROUTER_API_KEY')
if openrouter_key:
    GROQ_API_KEYS.append({"type": "openrouter", "key": openrouter_key})


sambanova_key = os.getenv('SAMBANOVA_API_KEY')
if sambanova_key:
    GROQ_API_KEYS.append({"type": "sambanova", "key": sambanova_key})

AI_PROVIDER_STATUS_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "ai_provider_status.json"
)
FUTURES_LEVERAGE_STATUS_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "futures_leverage_status.json"
)
_current_groq_key_idx = 0
_groq_lock = threading.Lock()
_provider_status_lock = threading.Lock()
_futures_leverage_lock = threading.Lock()


def _safe_epoch(value, default=0.0):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if result >= 0 else default


def _provider_id(key_info):
    key = str(key_info.get("key", ""))
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return f"{key_info.get('type', 'unknown')}:{digest}"


def _provider_name(provider_type):
    return {
        "groq": "Groq",
        "openrouter": "OpenRouter",
        "sambanova": "SambaNova",
    }.get(str(provider_type), "AI provider")


def _provider_key_hint(key):
    suffix = str(key)[-4:]
    return f"***{suffix}" if suffix else "***"


def _read_ai_provider_status():
    try:
        with open(AI_PROVIDER_STATUS_FILE, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict) and isinstance(payload.get("providers", {}), dict):
            return payload
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError) as exc:
        logging.warning("Could not read AI provider status: %s", exc)
    return {"schema_version": 1, "providers": {}}


def _write_ai_provider_status(payload):
    temp_path = None
    try:
        directory = os.path.dirname(os.path.abspath(AI_PROVIDER_STATUS_FILE))
        fd, temp_path = tempfile.mkstemp(
            dir=directory,
            prefix=".ai-provider-",
            suffix=".json.tmp",
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(temp_path, AI_PROVIDER_STATUS_FILE)
    except (OSError, TypeError, ValueError) as exc:
        logging.warning("Could not persist AI provider status: %s", exc)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _configured_provider_snapshot():
    with _groq_lock:
        return [
            {
                "id": _provider_id(key_info),
                "name": _provider_name(key_info.get("type")),
                "key_hint": _provider_key_hint(key_info.get("key", "")),
                "local_cooldown_until": _safe_epoch(key_info.get("cooldown_until")),
            }
            for key_info in GROQ_API_KEYS
        ]


def _record_ai_provider_event(client, state, *, cooldown_until=0.0, failure_code=""):
    api_key = getattr(client, "api_key", None)
    if not api_key:
        return
    with _groq_lock:
        key_info = next(
            (item for item in GROQ_API_KEYS if item.get("key") == api_key),
            None,
        )
        if key_info is None:
            return
        provider_id = _provider_id(key_info)

    now = time.time()
    with _provider_status_lock:
        payload = _read_ai_provider_status()
        providers = payload.setdefault("providers", {})
        record = providers.get(provider_id, {})
        if not isinstance(record, dict):
            record = {}
        if state == "ready":
            record.update(
                {
                    "last_success_at": now,
                    "cooldown_until": 0.0,
                    "failure_code": "",
                }
            )
        elif state == "cooldown":
            record.update(
                {
                    "last_failure_at": now,
                    "cooldown_until": max(now, _safe_epoch(cooldown_until)),
                    "failure_code": "rate_limited",
                }
            )
        else:
            record.update(
                {
                    "last_failure_at": now,
                    "failure_code": failure_code or "request_failed",
                }
            )
        providers[provider_id] = record
        payload["schema_version"] = 1
        payload["updated_at"] = now
        _write_ai_provider_status(payload)


def record_ai_provider_success(client):
    """Persist only a redacted success marker after a real provider response."""
    _record_ai_provider_event(client, "ready")


def record_ai_provider_failure(client, error):
    """Persist a safe failure category without leaking provider errors or keys."""
    text = str(error).lower()
    if "401" in text or "unauthorized" in text or "invalid api key" in text:
        failure_code = "unauthorized"
    elif "403" in text or "forbidden" in text:
        failure_code = "forbidden"
    elif "timeout" in text or "timed out" in text:
        failure_code = "timeout"
    elif "connection" in text or "network" in text:
        failure_code = "network"
    else:
        failure_code = "request_failed"
    _record_ai_provider_event(client, "error", failure_code=failure_code)


def get_ai_provider_status():
    """Return redacted per-provider health for the dashboard without testing keys."""
    configured_providers = _configured_provider_snapshot()
    if not EXTERNAL_AI_ENABLED:
        providers = [
            {
                **provider,
                "state": "disabled",
                "message": "Đã tắt theo chính sách; bot không gọi AI API bên ngoài.",
                "last_success_at": 0.0,
                "last_failure_at": 0.0,
                "cooldown_until": 0.0,
            }
            for provider in configured_providers
        ]
        return {
            "external_ai_enabled": False,
            "configured_count": len(providers),
            "ready_count": 0,
            "cooldown_count": 0,
            "error_count": 0,
            "unknown_count": 0,
            "disabled_count": len(providers),
            "updated_at": 0.0,
            "providers": providers,
        }

    now = time.time()
    stored = _read_ai_provider_status()
    stored_providers = stored.get("providers", {}) if isinstance(stored, dict) else {}
    providers = []
    failure_messages = {
        "unauthorized": "Key bị nhà cung cấp từ chối.",
        "forbidden": "Nhà cung cấp không cho phép yêu cầu này.",
        "timeout": "Lần gọi gần nhất bị quá thời gian chờ.",
        "network": "Lần gọi gần nhất không kết nối được tới nhà cung cấp.",
        "request_failed": "Lần gọi gần nhất chưa thành công.",
    }
    for provider in configured_providers:
        record = stored_providers.get(provider["id"], {})
        record = record if isinstance(record, dict) else {}
        last_success = _safe_epoch(record.get("last_success_at"))
        last_failure = _safe_epoch(record.get("last_failure_at"))
        cooldown_until = max(
            provider.pop("local_cooldown_until"),
            _safe_epoch(record.get("cooldown_until")),
        )
        if cooldown_until > now:
            state = "cooldown"
            message = "Tạm nghỉ do chạm giới hạn yêu cầu."
        elif last_failure > last_success:
            state = "error"
            message = failure_messages.get(record.get("failure_code"), failure_messages["request_failed"])
        elif last_success:
            state = "ready"
            message = "Lần gọi gần nhất thành công."
        else:
            state = "unknown"
            message = "Chưa có lần gọi thật để xác minh."
        providers.append(
            {
                **provider,
                "state": state,
                "message": message,
                "last_success_at": last_success,
                "last_failure_at": last_failure,
                "cooldown_until": cooldown_until,
            }
        )
    return {
        "external_ai_enabled": True,
        "configured_count": len(providers),
        "ready_count": sum(item["state"] == "ready" for item in providers),
        "cooldown_count": sum(item["state"] == "cooldown" for item in providers),
        "error_count": sum(item["state"] == "error" for item in providers),
        "unknown_count": sum(item["state"] == "unknown" for item in providers),
        "disabled_count": 0,
        "updated_at": _safe_epoch(stored.get("updated_at")) if isinstance(stored, dict) else 0.0,
        "providers": providers,
    }


def set_groq_client_cooldown(client, seconds=60):
    if not client:
        return
    try:
        cooldown_until = time.time() + max(0.0, float(seconds))
    except (TypeError, ValueError):
        cooldown_until = time.time() + 60
    matched = False
    with _groq_lock:
        for key_info in GROQ_API_KEYS:
            if key_info["key"] == getattr(client, "api_key", None):
                key_info["cooldown_until"] = cooldown_until
                matched = True
                break
    if matched:
        _record_ai_provider_event(client, "cooldown", cooldown_until=cooldown_until)

def get_next_groq_client(symbol=None, attempt=0):
    global _current_groq_key_idx
    if not EXTERNAL_AI_ENABLED or not GROQ_API_KEYS:
        return None, None
        
    num_keys = len(GROQ_API_KEYS)
    now = time.time()
    
    with _groq_lock:
        for step in range(num_keys):
            if symbol:
                try:
                    sym_idx = SYMBOLS.index(symbol)
                except ValueError:
                    sym_idx = sum(ord(c) for c in symbol)
                key_idx = (sym_idx % num_keys + attempt + step) % num_keys
            else:
                key_idx = _current_groq_key_idx
                _current_groq_key_idx = (_current_groq_key_idx + 1) % num_keys
                
            key_info = GROQ_API_KEYS[key_idx]
            if "cooldown_until" not in key_info:
                key_info["cooldown_until"] = 0
                
            if now >= key_info["cooldown_until"]:
                break
        else:
            return None, None
            
    if key_info["type"] == "openrouter":
        return OpenAI(
            api_key=key_info["key"], 
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "http://127.0.0.1:5000",
                "X-Title": "BotChungKhoan"
            },
            max_retries=0
        ), "meta-llama/llama-3.3-70b-instruct:free"

    elif key_info["type"] == "sambanova":
        return OpenAI(
            api_key=key_info["key"], 
            base_url="https://api.sambanova.ai/v1",
            max_retries=0
        ), "Meta-Llama-3.3-70B-Instruct"
    else:
        return Groq(
            api_key=key_info["key"],
            max_retries=0
        ), "llama-3.3-70b-versatile"

def get_groq_keys_count():
    return len(GROQ_API_KEYS) if EXTERNAL_AI_ENABLED else 0


def get_learning_policy_status():
    """Expose the decision boundary without exposing any secret configuration."""
    return {
        "external_ai_enabled": EXTERNAL_AI_ENABLED,
        "local_ml_enabled": True,
        "dqn_mode": DQN_DECISION_MODE,
        "dqn_hold_learning": "deferred_closed_candle",
        "adaptive_learning_enabled": True,
        "optimizer_mode": "walk_forward_manual_review",
        "optimizer_fold_gate": "positive_out_of_sample_folds>=50%",
        "portfolio_correlation_mode": "size_reduction_only",
        "risk_guard": {
            "max_daily_loss": MAX_DAILY_LOSS,
            "max_equity_drawdown_pct": MAX_EQUITY_DRAWDOWN_PCT,
            "max_consecutive_losses": MAX_CONSECUTIVE_LOSSES,
            "max_portfolio_risk_pct": MAX_PORTFOLIO_RISK_PCT,
        },
        "liquidity_filter": {
            "min_avg_quote_volume_usdt": MIN_AVG_QUOTE_VOLUME_USDT,
            "lookback_candles": LIQUIDITY_LOOKBACK_CANDLES,
        },
        "strategy_evolution_mode": (
            "manual_external_review" if SKYNET_EVOLUTION_ENABLED else "disabled"
        ),
        "entry_policy": "local_rules_ml_risk",
    }

# Cấu hình bot (Đã chuyển sang Futures)
MARKET_TYPE = 'future'      # 'spot' hoặc 'future'
SYMBOLS = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'DOGE/USDT', 'BNB/USDT', 'XRP/USDT', 'ADA/USDT', 'AVAX/USDT', 'LINK/USDT', 'ORDI/USDT', 'WIF/USDT', 'OP/USDT', 'ARB/USDT', 'APT/USDT', 'SUI/USDT', 'SEI/USDT', 'TIA/USDT', 'NEAR/USDT', 'FET/USDT', 'INJ/USDT', 'PEPE/USDT', 'SHIB/USDT', 'BONK/USDT', 'GALA/USDT', 'SAND/USDT', 'RNDR/USDT', 'ATOM/USDT', 'DOT/USDT', 'LDO/USDT', 'FTM/USDT']
TIMEFRAME = '5m'
MACRO_TIMEFRAME = '1h' 

# Quản lý vốn động — HIGH-05 FIX: Giảm risk xuống để tránh over-leverage
# RISK_PER_TRADE_PCT × leverage = risk thực tế/lệnh
# VD: 1% × 20x = 20% account exposure/lệnh trước adaptive sizing.
RISK_PER_TRADE_PCT = 0.01   # 1% margin per trade before adaptive sizing
MAX_DAILY_LOSS = 50.0   
MAX_EQUITY_DRAWDOWN_PCT = max(0.01, min(0.50, _env_float('MAX_EQUITY_DRAWDOWN_PCT', 0.08)))
MAX_CONSECUTIVE_LOSSES = max(2, min(20, int(_env_float('MAX_CONSECUTIVE_LOSSES', 5))))
MAX_PORTFOLIO_RISK_PCT = max(0.01, min(0.25, _env_float('MAX_PORTFOLIO_RISK_PCT', 0.04)))
# A coin must show enough recent quote turnover before it can generate a new
# entry.  This protects the strategy from thin books while leaving existing
# positions free to be managed and closed.
MIN_AVG_QUOTE_VOLUME_USDT = max(
    0.0, _env_float('MIN_AVG_QUOTE_VOLUME_USDT', 250_000.0)
)
LIQUIDITY_LOOKBACK_CANDLES = max(
    4, min(48, int(_env_float('LIQUIDITY_LOOKBACK_CANDLES', 12)))
)
BINANCE_FUTURES_MAX_LEVERAGE = 125
MAX_LEVERAGE = BINANCE_FUTURES_MAX_LEVERAGE
# Entry quality is measured after conservative fees and slippage.
ENTRY_ROUND_TRIP_COST_PCT = max(0.0, _env_float('ENTRY_ROUND_TRIP_COST_PCT', 0.004))
ENTRY_SLIPPAGE_PCT = max(0.0, _env_float('ENTRY_SLIPPAGE_PCT', 0.001))
ENTRY_MIN_EXPECTED_VALUE_PCT = max(0.0, _env_float('ENTRY_MIN_EXPECTED_VALUE_PCT', 0.001))
# Paper mode must remain useful for learning without turning a small price move
# into a near-liquidation event. Live mode remains separately gated by the
# explicit acknowledgement and exchange/account checks.
PAPER_MAX_LEVERAGE = 5
EFFECTIVE_MAX_LEVERAGE = PAPER_MAX_LEVERAGE if PAPER_TRADING else MAX_LEVERAGE

# Binance accepts an initial leverage request from 1x to 125x. The actual cap
# for a contract comes from the signed leverage-bracket endpoint and can change
# with the account and position notional. Until that endpoint has been synced,
# use the documented request range only as a Paper-mode preview, never as proof
# of an account's contract-specific cap.
FUTURES_LEVERAGE_CAPS = {symbol: MAX_LEVERAGE for symbol in SYMBOLS}


def to_binance_usdm_symbol(symbol):
    """Return the CCXT symbol form for a Binance USD-M perpetual contract."""
    normalized = str(symbol or "").strip().upper()
    if not normalized or ":" in normalized:
        return normalized
    base, separator, quote = normalized.partition("/")
    if not separator or not base or not quote:
        return normalized
    return f"{base}/{quote}:{quote}"


# A few legacy project symbols no longer use the same Binance Futures base
# asset.  Only include 1:1 aliases here.  Contracts such as 1000PEPE,
# 1000SHIB, and 1000BONK require quantity/price scaling and must not be
# silently substituted until that conversion is implemented end-to-end.
FUTURES_SYMBOL_ALIASES = {
    "RNDR/USDT": ("RENDER/USDT",),
}


def resolve_exchange_symbol(exchange, symbol):
    """Resolve a project symbol against the loaded CCXT market catalogue.

    Returns ``None`` when a Futures contract is unavailable so callers can
    fail closed without repeatedly raising ``BadSymbol`` from CCXT.
    """
    raw_symbol = str(symbol or "").strip().upper()
    if not raw_symbol:
        return None
    options = getattr(exchange, "options", {})
    default_type = str(options.get("defaultType", "")).lower() if isinstance(options, dict) else ""
    markets = getattr(exchange, "markets", None)
    has_usdm_market = isinstance(markets, dict) and any(
        isinstance(market_symbol, str) and ":USDT" in market_symbol
        for market_symbol in markets
    )
    is_futures = default_type in {"future", "futures", "swap"} or has_usdm_market
    if is_futures:
        candidates = [to_binance_usdm_symbol(raw_symbol)]
        candidates.extend(
            to_binance_usdm_symbol(alias)
            for alias in FUTURES_SYMBOL_ALIASES.get(raw_symbol, ())
        )
    else:
        candidates = [raw_symbol, *FUTURES_SYMBOL_ALIASES.get(raw_symbol, ())]
    if not isinstance(markets, dict) or not markets:
        return candidates[0]
    for candidate in candidates:
        market = markets.get(candidate)
        if isinstance(market, dict) and market.get("active", True) is not False:
            return candidate
    return None


def get_supported_symbols(exchange, symbols=None):
    """Return configured symbols that are present and active on this exchange.

    If CCXT has not loaded a market catalogue yet, retain the configured list
    and let the individual data call fail closed.  This avoids turning a
    temporary public API/catalogue outage into an empty strategy universe.
    """
    configured = list(SYMBOLS if symbols is None else symbols)
    markets = getattr(exchange, 'markets', None)
    if not isinstance(markets, dict) or not markets:
        return configured
    return [symbol for symbol in configured if resolve_exchange_symbol(exchange, symbol)]


def _project_symbol(symbol):
    normalized = str(symbol or "").strip().upper()
    return normalized.split(":", 1)[0]


def _positive_int(value, default=0):
    try:
        result = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default
    return result if result > 0 else default


def _non_negative_float(value, default=None):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) and result >= 0 else default


def _read_futures_leverage_status():
    try:
        with open(FUTURES_LEVERAGE_STATUS_FILE, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict) and isinstance(payload.get("symbols"), dict):
            return payload
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError) as exc:
        logging.warning("Could not read Futures leverage status: %s", exc)
    return {"schema_version": 1, "symbols": {}}


def _write_futures_leverage_status(payload):
    temp_path = None
    try:
        directory = os.path.dirname(os.path.abspath(FUTURES_LEVERAGE_STATUS_FILE))
        fd, temp_path = tempfile.mkstemp(
            dir=directory,
            prefix=".futures-leverage-",
            suffix=".json.tmp",
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(temp_path, FUTURES_LEVERAGE_STATUS_FILE)
    except (OSError, TypeError, ValueError) as exc:
        logging.warning("Could not persist Futures leverage status: %s", exc)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _normalize_leverage_tier(tier):
    if not isinstance(tier, dict):
        return None
    max_leverage = _positive_int(tier.get("maxLeverage", tier.get("initialLeverage")))
    if not max_leverage:
        return None
    min_notional = _non_negative_float(
        tier.get("minNotional", tier.get("notionalFloor", tier.get("qtyFloor"))),
        0.0,
    )
    max_notional = _non_negative_float(
        tier.get("maxNotional", tier.get("notionalCap", tier.get("qtyCap"))),
        None,
    )
    if max_notional == 0:
        max_notional = None
    return {
        "max_leverage": min(MAX_LEVERAGE, max_leverage),
        "min_notional": min_notional,
        "max_notional": max_notional,
    }


def record_binance_futures_leverage_tiers(tiers_by_symbol):
    """Persist redacted Binance account leverage brackets returned through CCXT."""
    if not isinstance(tiers_by_symbol, dict):
        return 0

    now = time.time()
    records = {}
    for raw_symbol, raw_tiers in tiers_by_symbol.items():
        symbol = _project_symbol(raw_symbol)
        if symbol not in FUTURES_LEVERAGE_CAPS or not isinstance(raw_tiers, (list, tuple)):
            continue
        tiers = [
            normalized
            for normalized in (_normalize_leverage_tier(tier) for tier in raw_tiers)
            if normalized is not None
        ]
        if not tiers:
            continue
        tiers.sort(key=lambda item: (item["min_notional"], item["max_notional"] is None, item["max_notional"] or 0))
        records[symbol] = {"verified_at": now, "tiers": tiers}

    if not records:
        return 0

    with _futures_leverage_lock:
        payload = _read_futures_leverage_status()
        payload_symbols = payload.setdefault("symbols", {})
        payload_symbols.update(records)
        payload["schema_version"] = 1
        payload["updated_at"] = now
        payload["source"] = "binance_account_brackets"
        _write_futures_leverage_status(payload)
    return len(records)


def _select_leverage_tier(tiers, notional=None):
    if not tiers:
        return None
    requested_notional = _non_negative_float(notional, None)
    if requested_notional is None or requested_notional <= 0:
        return tiers[0]
    for tier in tiers:
        maximum = tier.get("max_notional")
        if requested_notional >= tier.get("min_notional", 0) and (
            maximum is None or requested_notional <= maximum
        ):
            return tier
    return tiers[-1]


def _futures_leverage_info(symbol, snapshot, notional=None):
    project_symbol = _project_symbol(symbol)
    if project_symbol not in FUTURES_LEVERAGE_CAPS:
        return {
            "symbol": project_symbol,
            "max_leverage": 1,
            "verified": False,
            "source": "unsupported_symbol",
            "verified_at": 0.0,
            "max_notional": None,
        }

    record = (snapshot.get("symbols") or {}).get(project_symbol, {})
    tiers = record.get("tiers") if isinstance(record, dict) else None
    tier = _select_leverage_tier(tiers, notional) if isinstance(tiers, list) else None
    if tier:
        return {
            "symbol": project_symbol,
            "max_leverage": _positive_int(tier.get("max_leverage"), 1),
            "verified": True,
            "source": "binance_account_brackets",
            "verified_at": _non_negative_float(record.get("verified_at"), 0.0),
            "max_notional": tier.get("max_notional"),
        }

    return {
        "symbol": project_symbol,
        "max_leverage": FUTURES_LEVERAGE_CAPS[project_symbol],
        "verified": False,
        "source": "binance_api_request_range",
        "verified_at": 0.0,
        "max_notional": None,
    }


def get_futures_leverage_info(symbol, notional=None):
    """Return the account-verified Binance limit when it has been synced."""
    with _futures_leverage_lock:
        snapshot = _read_futures_leverage_status()
    return _futures_leverage_info(symbol, snapshot, notional)


def get_futures_leverage_overview(symbols=None):
    """Return a consistent leverage snapshot for dashboard rendering."""
    with _futures_leverage_lock:
        snapshot = _read_futures_leverage_status()
    symbols = SYMBOLS if symbols is None else symbols
    return {
        symbol: _futures_leverage_info(symbol, snapshot)
        for symbol in symbols
    }


def get_futures_leverage_cap(symbol, notional=None):
    """Return the appropriate Binance cap, failing closed for unknown contracts."""
    return get_futures_leverage_info(symbol, notional)["max_leverage"]


def get_effective_futures_leverage(symbol, requested_leverage, notional=None):
    """Use the lower of the requested leverage and Binance's known cap."""
    requested = _positive_int(requested_leverage, 1)
    return min(min(MAX_LEVERAGE, requested), get_futures_leverage_cap(symbol, notional))

# Quản lý rủi ro nâng cao (ATR Based)
ATR_SL_MULTIPLIER = 1.5   
ATR_TP_MULTIPLIER = 3.0   
TRAILING_STOP_PCT = 0.015 

# Chế độ Smart DCA (Nhồi lệnh bắt đáy)
MAX_DCA_STEPS = 3           
DCA_PRICE_DROP_PCT = 0.02   
DCA_MULTIPLIER = 1.5        

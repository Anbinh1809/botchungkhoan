"""Sentiment and AI approval with bounded, fail-closed provider usage."""

import json
import logging
import os
import tempfile
import threading
import time

import requests

from config import (
    EXTERNAL_AI_ENABLED,
    GROQ_API_KEYS,
    get_groq_keys_count,
    get_next_groq_client,
    record_ai_provider_failure,
    record_ai_provider_success,
    set_groq_client_cooldown,
)
from memory import get_recent_lessons


AI_STATUS_FILE = "ai_status.json"
SENTIMENT_CACHE_TTL = 3600
CHART_APPROVAL_CACHE_TTL = 300
CHART_DENIAL_CACHE_TTL = 60
CHART_CACHE_LIMIT = 500
AI_REQUEST_MIN_INTERVAL = 1.5
AI_PROVIDER_COOLDOWN_SECONDS = 300
AI_GLOBAL_COOLDOWN_SECONDS = 180
AI_APPROVAL_MAX_ATTEMPTS = 2

_last_sentiment_score = 50
_last_sentiment_status = "Neutral"
_last_sentiment_time = 0.0
_global_cooldown_until = 0.0
_chart_cache = {}
_request_gate = threading.BoundedSemaphore(1)
_ai_decision_lock = threading.RLock()
_request_schedule_lock = threading.Lock()
_status_lock = threading.Lock()
_next_request_at = 0.0
_ai_status = {
    "state": "idle",
    "message": "No AI approval request yet.",
    "updated_at": 0.0,
    "cooldown_until": 0.0,
    "rate_limit_events": 0,
}


def _write_status():
    temp_path = None
    try:
        fd, temp_path = tempfile.mkstemp(
            dir=os.path.dirname(os.path.abspath(AI_STATUS_FILE)),
            prefix=".ai-status-",
            suffix=".json.tmp",
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(_ai_status, handle, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(temp_path, AI_STATUS_FILE)
    except (OSError, TypeError, ValueError) as exc:
        logging.error("Could not persist AI status: %s", exc)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _set_ai_status(state, message, *, cooldown_until=0.0, rate_limited=False):
    with _status_lock:
        _ai_status["state"] = state
        _ai_status["message"] = message
        _ai_status["updated_at"] = time.time()
        _ai_status["cooldown_until"] = cooldown_until
        if rate_limited:
            _ai_status["rate_limit_events"] += 1
        _write_status()


def _is_rate_limit_error(exc):
    message = str(exc).lower()
    return "429" in message or "rate limit" in message or "quota" in message


def _json_bool(value, default=False):
    """Parse an LLM JSON boolean without treating the string ``"false"`` as true."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
    return default


def _request_completion(client, model_name, prompt):
    """Serialize chart requests and reserve the next request slot before calling a provider."""
    global _next_request_at
    with _request_gate:
        with _request_schedule_lock:
            now = time.monotonic()
            delay = max(0.0, _next_request_at - now)
            _next_request_at = max(now, _next_request_at) + AI_REQUEST_MIN_INTERVAL
        if delay:
            time.sleep(delay)
        return client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )


def _cache_chart_result(cache_key, result, ttl):
    now = time.time()
    _chart_cache[cache_key] = (now + ttl, result)
    expired_keys = [key for key, (expires_at, _value) in _chart_cache.items() if expires_at <= now]
    for key in expired_keys:
        _chart_cache.pop(key, None)
    if len(_chart_cache) > CHART_CACHE_LIMIT:
        for key, _value in sorted(_chart_cache.items(), key=lambda item: item[1][0])[:len(_chart_cache) - CHART_CACHE_LIMIT]:
            _chart_cache.pop(key, None)


def _cached_chart_result(cache_key):
    cached = _chart_cache.get(cache_key)
    if not cached:
        return None
    expires_at, result = cached
    if time.time() < expires_at:
        return result
    _chart_cache.pop(cache_key, None)
    return None


def get_multi_source_market_data():
    """Fetch a compact public-news context for the hourly sentiment request."""
    parts = []
    try:
        news_response = requests.get(
            "https://min-api.cryptocompare.com/data/v2/news/?lang=EN", timeout=5
        ).json()
        news = news_response.get("Data", [])
        if news:
            titles = [str(item.get("title", "")).strip() for item in news[:7] if isinstance(item, dict)]
            titles = [title for title in titles if title]
            if titles:
                parts.append("LATEST NEWS:\n- " + "\n- ".join(titles))

        trending_response = requests.get(
            "https://api.coingecko.com/api/v3/search/trending", timeout=5
        ).json()
        coins = trending_response.get("coins", [])
        if coins:
            names = [coin.get("item", {}).get("name", "") for coin in coins[:5]]
            parts.append("TRENDING COINS: " + ", ".join(name for name in names if name))
    except (requests.RequestException, ValueError, KeyError) as exc:
        logging.warning("Could not fetch market-news context: %s", exc)
    return "\n\n".join(parts)


def _is_hard_sentiment_veto(score, status):
    """Keep a hard veto for crisis signals, not ordinary extreme fear alone."""
    try:
        score = int(score)
    except (TypeError, ValueError, OverflowError):
        score = 50
    status_text = str(status or '').lower()
    crisis_terms = ('hack', 'crash', 'liquidation', 'exploit', 'bankruptcy')
    return score <= 10 or any(term in status_text for term in crisis_terms)


def _fallback_fear_and_greed():
    global _last_sentiment_score, _last_sentiment_status, _last_sentiment_time
    try:
        response = requests.get("https://api.alternative.me/fng/?limit=1", timeout=5)
        payload = response.json().get("data", [])
        if payload:
            value = max(0, min(100, int(payload[0]["value"])))
            classification = payload[0].get("value_classification", "Neutral")
            _last_sentiment_score = value
            _last_sentiment_status = f"{classification} (Alternative.me)"
            _last_sentiment_time = time.time()
            return value, _last_sentiment_status, _is_hard_sentiment_veto(
                value, _last_sentiment_status
            )
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        logging.warning("Fear & Greed fallback unavailable: %s", exc)
    is_fud = _is_hard_sentiment_veto(_last_sentiment_score, _last_sentiment_status)
    return _last_sentiment_score, _last_sentiment_status, is_fud


def get_fear_and_greed_index():
    """Serialize AI decisions so one provider cooldown protects all callers."""
    with _ai_decision_lock:
        return _get_fear_and_greed_index_locked()


def _get_fear_and_greed_index_locked():
    """Return a cached hourly sentiment signal with a public fallback."""
    global _last_sentiment_score, _last_sentiment_status, _last_sentiment_time, _global_cooldown_until
    now = time.time()
    if _last_sentiment_time and now - _last_sentiment_time < SENTIMENT_CACHE_TTL:
        is_fud = _is_hard_sentiment_veto(_last_sentiment_score, _last_sentiment_status)
        return _last_sentiment_score, _last_sentiment_status, is_fud

    if not EXTERNAL_AI_ENABLED:
        result = _fallback_fear_and_greed()
        _set_ai_status(
            "disabled",
            "External AI is disabled; using public Fear & Greed data as risk context.",
        )
        return result

    if now < _global_cooldown_until or not GROQ_API_KEYS:
        return _fallback_fear_and_greed()

    news_text = get_multi_source_market_data()
    if not news_text:
        return _fallback_fear_and_greed()

    prompt = f"""
Return only JSON with score (0-100), status, and is_veto for the crypto market.
News context:
{news_text}
Format: {{"score": 50, "status": "Neutral", "is_veto": false}}
"""
    max_attempts = min(AI_APPROVAL_MAX_ATTEMPTS, get_groq_keys_count())
    for attempt in range(max_attempts):
        client, model_name = get_next_groq_client(attempt=attempt)
        if not client:
            break
        try:
            response = _request_completion(client, model_name, prompt)
            record_ai_provider_success(client)
            payload = json.loads(response.choices[0].message.content.replace("```json", "").replace("```", "").strip())
            score = max(0, min(100, int(payload.get("score", 50))))
            status = str(payload.get("status", "Neutral"))
            is_veto = _json_bool(payload.get("is_veto", False))
            _last_sentiment_score = score
            _last_sentiment_status = f"{status} (AI)"
            _last_sentiment_time = time.time()
            _set_ai_status("ready", "AI sentiment updated.")
            return score, _last_sentiment_status, is_veto
        except Exception as exc:
            if not _is_rate_limit_error(exc):
                record_ai_provider_failure(client, exc)
                logging.warning("AI sentiment provider failed: %s", exc)
                break
            set_groq_client_cooldown(client, AI_PROVIDER_COOLDOWN_SECONDS)
            logging.warning("AI sentiment provider rate-limited (%d/%d).", attempt + 1, max_attempts)

    _global_cooldown_until = time.time() + AI_GLOBAL_COOLDOWN_SECONDS
    _set_ai_status(
        "cooldown",
        "AI providers are rate-limited; public sentiment fallback is active.",
        cooldown_until=_global_cooldown_until,
        rate_limited=True,
    )
    return _fallback_fear_and_greed()


def analyze_chart_with_groq(symbol, df, ml_prob, signal_type="BUY"):
    """Queue chart approvals so rate-limit cooldowns cannot race each other."""
    with _ai_decision_lock:
        return _analyze_chart_with_groq_locked(symbol, df, ml_prob, signal_type)


def _analyze_chart_with_groq_locked(symbol, df, ml_prob, signal_type="BUY"):
    """Ask AI for a final approval without allowing provider errors to approve a trade."""
    global _global_cooldown_until
    if not EXTERNAL_AI_ENABLED:
        result = (False, "External AI approval is disabled by local policy.")
        _set_ai_status("disabled", result[1])
        return result

    cache_key = f"{symbol}_{signal_type}"
    try:
        if df is not None and len(df) >= 2:
            closed_candle = df.iloc[-2]
            cache_key = f"{cache_key}_{closed_candle.get('timestamp', df.index[-2])}"
    except (AttributeError, IndexError, TypeError):
        pass
    cached = _cached_chart_result(cache_key)
    if cached is not None:
        return cached

    now = time.time()
    if not GROQ_API_KEYS:
        result = (False, "AI approval is unavailable without a configured provider.")
        _cache_chart_result(cache_key, result, CHART_DENIAL_CACHE_TTL)
        _set_ai_status("unavailable", result[1])
        return result
    if now < _global_cooldown_until:
        result = (False, "AI approval is in rate-limit cooldown.")
        _cache_chart_result(cache_key, result, CHART_DENIAL_CACHE_TTL)
        return result

    recent_df = df.tail(20)
    try:
        chart_rows = []
        for index, row in recent_df.iterrows():
            timestamp = row.get("timestamp", index)
            chart_rows.append(
                "[{time}] close={close:.6f} rsi={rsi:.2f} macd={macd:.6f} signal={signal:.6f}".format(
                    time=str(timestamp),
                    close=float(row["close"]),
                    rsi=float(row.get("RSI", 50)),
                    macd=float(row.get("MACD_line", 0)),
                    signal=float(row.get("MACD_signal", 0)),
                )
            )
        last_row = recent_df.iloc[-1]
        lessons = get_recent_lessons(
            last_row.get("RSI", 50), last_row.get("MACD_line", 0), last_row.get("MACD_signal", 0)
        )
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        result = (False, f"AI approval could not prepare chart data: {exc}")
        _cache_chart_result(cache_key, result, CHART_DENIAL_CACHE_TTL)
        return result

    chart_text = "\n".join(chart_rows)
    prompt = f"""
Approve or reject this {signal_type} proposal for {symbol}.
ML probability: {ml_prob * 100:.1f}%.
Recent candles:
{chart_text}
Recent lessons:
{lessons}
Reject a counter-trend or unsafe setup. Return only:
{{"approved": true, "reason": "short reason"}}
"""

    max_attempts = min(AI_APPROVAL_MAX_ATTEMPTS, get_groq_keys_count())
    for attempt in range(max_attempts):
        client, model_name = get_next_groq_client(symbol, attempt)
        if not client:
            break
        try:
            response = _request_completion(client, model_name, prompt)
            record_ai_provider_success(client)
            payload = json.loads(response.choices[0].message.content.replace("```json", "").replace("```", "").strip())
            approved = _json_bool(payload.get("approved", False))
            reason = str(payload.get("reason", "No reason supplied."))[:300]
            result = (approved, reason)
            _cache_chart_result(cache_key, result, CHART_APPROVAL_CACHE_TTL)
            _set_ai_status("ready", "AI chart approval updated.")
            return result
        except Exception as exc:
            if not _is_rate_limit_error(exc):
                record_ai_provider_failure(client, exc)
                logging.warning("AI chart approval failed for %s: %s", symbol, exc)
                result = (False, f"AI approval failed: {exc}")
                _cache_chart_result(cache_key, result, CHART_DENIAL_CACHE_TTL)
                return result
            set_groq_client_cooldown(client, AI_PROVIDER_COOLDOWN_SECONDS)
            logging.warning("AI chart provider rate-limited for %s (%d/%d).", symbol, attempt + 1, max_attempts)

    _global_cooldown_until = time.time() + AI_GLOBAL_COOLDOWN_SECONDS
    result = (False, "AI approval attempts exhausted; fail-closed cooldown enabled.")
    _cache_chart_result(cache_key, result, CHART_DENIAL_CACHE_TTL)
    _set_ai_status(
        "cooldown",
        result[1],
        cooldown_until=_global_cooldown_until,
        rate_limited=True,
    )
    return result

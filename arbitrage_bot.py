import ccxt
import time
import sys
import logging
import json
import os
import math
import tempfile
from logging.handlers import RotatingFileHandler
from config import (
    API_KEY,
    LIVE_TRADING_ACKNOWLEDGED,
    PAPER_TRADING,
    SECRET_KEY,
    SYMBOLS,
    to_binance_usdm_symbol,
)
from agents import ExecutionerAgent

ARBITRAGE_STATE_FILE = 'arbitrage_positions.json'
PAPER_STARTING_BALANCE = 1000.0


def _has_live_credentials():
    return bool(
        API_KEY
        and SECRET_KEY
        and 'your_api_key' not in API_KEY.lower()
        and 'your_secret' not in SECRET_KEY.lower()
    )


def load_arbitrage_state():
    try:
        with open(ARBITRAGE_STATE_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        return {
            symbol: position
            for symbol, position in data.items()
            if isinstance(symbol, str) and isinstance(position, dict)
        }
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        logging.error(f"Could not load arbitrage state: {exc}")
        return {}


def save_arbitrage_state(active_arbitrage):
    temp_path = None
    try:
        fd, temp_path = tempfile.mkstemp(
            dir=os.path.dirname(os.path.abspath(ARBITRAGE_STATE_FILE)),
            prefix='.arbitrage-',
            suffix='.json.tmp',
        )
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(active_arbitrage, f, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(temp_path, ARBITRAGE_STATE_FILE)
    except (OSError, TypeError, ValueError) as exc:
        logging.error(f"Could not save arbitrage state: {exc}")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    datefmt='%H:%M:%S',
    handlers=[
        RotatingFileHandler("bot.log", maxBytes=5_000_000, backupCount=3, encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

def init_exchange(market_type):
    try:
        options = {
            'enableRateLimit': True,
            'options': {'defaultType': market_type},
        }
        if not PAPER_TRADING and LIVE_TRADING_ACKNOWLEDGED and _has_live_credentials():
            options['apiKey'] = API_KEY
            options['secret'] = SECRET_KEY
        elif not PAPER_TRADING and not LIVE_TRADING_ACKNOWLEDGED:
            logging.error("Arbitrage live mode requires explicit LIVE_TRADING_ACK acknowledgement.")
        elif not PAPER_TRADING:
            logging.error("Arbitrage live mode requires both Binance API credentials.")
        ex = ccxt.binance(options)
        try:
            ex.load_markets()
        except Exception as e:
            logging.warning(f"⚠️ Lỗi load_markets ({market_type}): {e}")
            
        return ex
    except Exception as e:
        logging.error(f"Lỗi khởi tạo sàn {market_type}: {e}")
        return None


def _available_usdt(exchange):
    """Avoid private balance calls while simulating funding-rate arbitrage."""
    if PAPER_TRADING:
        return PAPER_STARTING_BALANCE
    try:
        balance = exchange.fetch_balance()
        return max(0.0, float((balance.get('USDT') or {}).get('free', 0) or 0))
    except Exception as exc:
        logging.warning("Could not read Arbitrage Spot balance: %s", exc)
        return 0.0

def run_arbitrage():
    return run_arbitrage_safe()

def _amounts_from_state(data):
    if not isinstance(data, dict):
        return 0.0, 0.0
    try:
        legacy_amount = max(0.0, float(data.get('amount_coin', 0) or 0))
        spot_amount = max(0.0, float(data.get('spot_amount', legacy_amount) or 0))
        future_amount = max(0.0, float(data.get('future_amount', legacy_amount) or 0))
    except (TypeError, ValueError):
        return 0.0, 0.0
    if not all(math.isfinite(amount) for amount in (spot_amount, future_amount)):
        return 0.0, 0.0
    return (
        spot_amount,
        future_amount,
    )


def _record_arbitrage(active_arbitrage, symbol, funding_rate, spot_amount, future_amount):
    if spot_amount <= 0 and future_amount <= 0:
        active_arbitrage.pop(symbol, None)
    else:
        active_arbitrage[symbol] = {
            'entry_funding': funding_rate,
            'spot_amount': spot_amount,
            'future_amount': future_amount,
            'time': time.time(),
        }
    save_arbitrage_state(active_arbitrage)


def _ticker_price(all_tickers, symbol):
    try:
        price = float((all_tickers.get(symbol) or {}).get('last', 0) or 0)
    except (AttributeError, TypeError, ValueError):
        return 0.0
    return price if math.isfinite(price) and price > 0 else 0.0


def _reserved_spot_usdt(active_arbitrage, all_tickers):
    """Keep new hedges within the cash that has not already bought spot legs."""
    reserved = 0.0
    for symbol, data in active_arbitrage.items():
        spot_amount, _future_amount = _amounts_from_state(data)
        reserved += spot_amount * _ticker_price(all_tickers, symbol)
    return max(0.0, reserved)


def _reconcile_arbitrage_pair(executioner, ex_spot, ex_future, symbol, data, active_arbitrage):
    """Retry the missing leg of a persisted hedge before opening anything new."""
    spot_amount, future_amount = _amounts_from_state(data)
    tolerance = max(1e-12, max(spot_amount, future_amount) * 1e-8)
    if abs(spot_amount - future_amount) <= tolerance:
        return True

    if spot_amount > future_amount:
        difference = spot_amount - future_amount
        result = executioner.execute_twap_order(
            ex_future, symbol, 'sell', difference, 'future', chunks=1
        )
        future_amount += min(difference, max(0.0, result.submitted_amount))
    else:
        difference = future_amount - spot_amount
        result = executioner.execute_twap_order(
            ex_spot, symbol, 'buy', difference, 'spot', chunks=1
        )
        spot_amount += min(difference, max(0.0, result.submitted_amount))

    _record_arbitrage(active_arbitrage, symbol, data.get('entry_funding', 0), spot_amount, future_amount)
    return abs(spot_amount - future_amount) <= tolerance


def _open_arbitrage_pair(executioner, ex_spot, ex_future, symbol, amount, funding_rate, active_arbitrage):
    spot_result = executioner.execute_twap_order(ex_spot, symbol, 'buy', amount, 'spot', chunks=1)
    if spot_result.submitted_amount <= 0:
        logging.error(f"Arbitrage Spot leg failed for {symbol}: {spot_result.error}")
        return

    future_result = executioner.execute_twap_order(
        ex_future, symbol, 'sell', spot_result.submitted_amount, 'future', chunks=1
    )
    spot_amount = spot_result.submitted_amount
    future_amount = future_result.submitted_amount

    # Try to flatten any unmatched amount immediately. If this also fails, persist it for recovery.
    if spot_amount > future_amount:
        difference = spot_amount - future_amount
        unwind = executioner.execute_twap_order(ex_spot, symbol, 'sell', difference, 'spot', chunks=1)
        spot_amount -= unwind.submitted_amount
    elif future_amount > spot_amount:
        difference = future_amount - spot_amount
        unwind = executioner.execute_twap_order(
            ex_future, symbol, 'buy', difference, 'future', chunks=1, reduce_only=True
        )
        future_amount -= unwind.submitted_amount

    _record_arbitrage(active_arbitrage, symbol, funding_rate, spot_amount, future_amount)
    if abs(spot_amount - future_amount) > 1e-12:
        logging.error(f"Arbitrage hedge mismatch for {symbol}; recovery state was saved.")


def _close_arbitrage_pair(executioner, ex_spot, ex_future, symbol, data, active_arbitrage):
    spot_amount, future_amount = _amounts_from_state(data)
    if spot_amount > 0:
        spot_result = executioner.execute_twap_order(ex_spot, symbol, 'sell', spot_amount, 'spot', chunks=1)
        spot_amount = max(0.0, spot_amount - spot_result.submitted_amount)
    if future_amount > 0:
        future_result = executioner.execute_twap_order(
            ex_future, symbol, 'buy', future_amount, 'future', chunks=1, reduce_only=True
        )
        future_amount = max(0.0, future_amount - future_result.submitted_amount)

    _record_arbitrage(active_arbitrage, symbol, data.get('entry_funding', 0), spot_amount, future_amount)
    return spot_amount <= 1e-12 and future_amount <= 1e-12


def run_arbitrage_safe():
    logging.info("Starting funding-rate arbitrage bot with persistent hedge state.")
    ex_spot = init_exchange('spot')
    ex_future = init_exchange('future')
    if not ex_spot or not ex_future:
        logging.error("Could not initialize arbitrage exchanges.")
        return
    if not PAPER_TRADING and not LIVE_TRADING_ACKNOWLEDGED:
        logging.error("Arbitrage live mode is locked until LIVE_TRADING_ACK is explicitly configured.")
        return
    if not PAPER_TRADING and not _has_live_credentials():
        logging.error("Arbitrage live mode is disabled until complete Binance credentials are configured.")
        return

    executioner = ExecutionerAgent()
    active_arbitrage = load_arbitrage_state()
    min_funding_rate = 0.0005
    futures_symbol_map = {symbol: to_binance_usdm_symbol(symbol) for symbol in SYMBOLS}

    while True:
        try:
            exchange_symbols = list(futures_symbol_map.values())
            raw_funding = ex_future.fetch_funding_rates(exchange_symbols)
            raw_tickers = ex_future.fetch_tickers(exchange_symbols)
            all_funding = {
                symbol: raw_funding.get(exchange_symbol, raw_funding.get(symbol, {}))
                for symbol, exchange_symbol in futures_symbol_map.items()
            }
            all_tickers = {
                symbol: raw_tickers.get(exchange_symbol, raw_tickers.get(symbol, {}))
                for symbol, exchange_symbol in futures_symbol_map.items()
            }
            usdt_free = _available_usdt(ex_spot)

            unresolved_hedge = False
            for symbol, data in list(active_arbitrage.items()):
                try:
                    funding_rate = float((all_funding.get(symbol) or {}).get('fundingRate', 0) or 0)
                except (TypeError, ValueError):
                    continue
                if funding_rate < 0.0001:
                    _close_arbitrage_pair(executioner, ex_spot, ex_future, symbol, data, active_arbitrage)
                elif not _reconcile_arbitrage_pair(
                    executioner, ex_spot, ex_future, symbol, data, active_arbitrage
                ):
                    unresolved_hedge = True
                    logging.error("Arbitrage hedge remains unmatched for %s; new pairs are paused.", symbol)

            if unresolved_hedge:
                time.sleep(300)
                continue

            remaining_usdt = max(0.0, usdt_free - _reserved_spot_usdt(active_arbitrage, all_tickers))
            for symbol in SYMBOLS:
                if symbol in active_arbitrage:
                    continue
                try:
                    funding_rate = float((all_funding.get(symbol) or {}).get('fundingRate', 0) or 0)
                except (TypeError, ValueError):
                    continue
                price = _ticker_price(all_tickers, symbol)
                if funding_rate <= min_funding_rate or price <= 0 or remaining_usdt < 10:
                    continue
                allocation = min(500, remaining_usdt * 0.05)
                if allocation < 10:
                    break
                _open_arbitrage_pair(
                    executioner, ex_spot, ex_future, symbol, allocation / price,
                    funding_rate, active_arbitrage,
                )
                spot_amount, _future_amount = _amounts_from_state(active_arbitrage.get(symbol, {}))
                remaining_usdt = max(0.0, remaining_usdt - spot_amount * price)

            time.sleep(300)
        except Exception as exc:
            logging.error(f"Arbitrage loop error: {exc}")
            time.sleep(60)


if __name__ == "__main__":
    run_arbitrage()

import os
import tempfile
import unittest

import app as dashboard_app
import agents
import config
import main
from config import (
    FUTURES_LEVERAGE_CAPS,
    MAX_LEVERAGE,
    SYMBOLS,
    get_effective_futures_leverage,
    get_futures_leverage_cap,
)


class FuturesLeveragePolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_leverage_status_file = config.FUTURES_LEVERAGE_STATUS_FILE
        config.FUTURES_LEVERAGE_STATUS_FILE = os.path.join(
            self.temp_dir.name,
            "futures_leverage_status.json",
        )

    def tearDown(self):
        config.FUTURES_LEVERAGE_STATUS_FILE = self.original_leverage_status_file
        self.temp_dir.cleanup()

    def test_every_configured_symbol_has_a_safe_cap(self):
        self.assertEqual(set(SYMBOLS), set(FUTURES_LEVERAGE_CAPS))
        for symbol in SYMBOLS:
            cap = get_futures_leverage_cap(symbol)
            self.assertGreaterEqual(cap, 1)
            self.assertLessEqual(cap, MAX_LEVERAGE)

    def test_unverified_fallback_uses_binance_request_range(self):
        self.assertEqual(MAX_LEVERAGE, 125)
        self.assertEqual(get_effective_futures_leverage("BTC/USDT", 125), 125)
        self.assertEqual(get_effective_futures_leverage("PEPE/USDT", 125), 125)
        self.assertEqual(get_effective_futures_leverage("PEPE/USDT", 3), 3)
        self.assertEqual(get_effective_futures_leverage("UNKNOWN/USDT", 125), 1)

        details = config.get_futures_leverage_info("PEPE/USDT")
        self.assertFalse(details["verified"])
        self.assertEqual(details["source"], "binance_api_request_range")

    def test_account_brackets_override_the_fallback_by_notional(self):
        saved = config.record_binance_futures_leverage_tiers(
            {
                "BTC/USDT:USDT": [
                    {"minNotional": 0, "maxNotional": 50_000, "maxLeverage": 125},
                    {"minNotional": 50_000, "maxNotional": 250_000, "maxLeverage": 50},
                ],
                "PEPE/USDT:USDT": [
                    {"minNotional": 0, "maxNotional": 20_000, "maxLeverage": 50},
                ],
            }
        )

        self.assertEqual(saved, 2)
        self.assertEqual(get_futures_leverage_cap("BTC/USDT", 1_000), 125)
        self.assertEqual(get_futures_leverage_cap("BTC/USDT", 60_000), 50)
        self.assertEqual(get_effective_futures_leverage("PEPE/USDT", 125), 50)
        details = config.get_futures_leverage_info("BTC/USDT", 60_000)
        self.assertTrue(details["verified"])
        self.assertEqual(details["source"], "binance_account_brackets")
        self.assertEqual(details["max_notional"], 250_000)

    def test_refresh_uses_explicit_usdm_symbols(self):
        class BracketExchange:
            apiKey = "live-key"
            secret = "live-secret"

            def __init__(self):
                self.symbols = None

            def fetch_leverage_tiers(self, symbols):
                self.symbols = symbols
                return {
                    "BTC/USDT:USDT": [
                        {"minNotional": 0, "maxNotional": 50_000, "maxLeverage": 125},
                    ]
                }

        exchange = BracketExchange()
        self.assertEqual(main._refresh_binance_futures_leverage_limits(exchange), 1)
        self.assertIn("BTC/USDT:USDT", exchange.symbols)
        self.assertEqual(get_futures_leverage_cap("BTC/USDT"), 125)

    def test_executioner_uses_explicit_usdm_symbol_for_live_future_order(self):
        class FuturesOrderExchange:
            apiKey = "live-key"
            secret = "live-secret"
            markets = {"PEPE/USDT:USDT": {}}

            def __init__(self):
                self.symbol = None

            def amount_to_precision(self, symbol, amount):
                self.symbol = symbol
                return str(amount)

            def create_market_order(self, symbol, _side, amount, params=None):
                self.symbol = symbol
                return {"status": "closed", "filled": amount, "params": params}

        exchange = FuturesOrderExchange()
        result = agents.ExecutionerAgent().execute_twap_order(
            exchange,
            "PEPE/USDT",
            "buy",
            10,
            "future",
            chunks=1,
        )

        self.assertTrue(result.complete)
        self.assertEqual(exchange.symbol, "PEPE/USDT:USDT")

    def test_legacy_futures_position_keeps_its_inferred_leverage(self):
        legacy_position = {
            "average_price": 100,
            "total_amount_usdt": 10,
            "total_amount_coin": 2,
        }
        self.assertEqual(main._position_leverage(legacy_position, 5), 20)

    def test_paper_management_caps_legacy_leverage_metadata(self):
        legacy_position = {
            "leverage": 20,
            "average_price": 100,
            "total_amount_usdt": 10,
            "total_amount_coin": 2,
        }
        self.assertEqual(
            main._position_leverage(legacy_position, 5, config.EFFECTIVE_MAX_LEVERAGE),
            config.EFFECTIVE_MAX_LEVERAGE,
        )

    def test_settings_api_exposes_effective_per_coin_leverage(self):
        original_settings_file = dashboard_app.SETTINGS_FILE
        with tempfile.TemporaryDirectory() as temp_dir:
            dashboard_app.SETTINGS_FILE = os.path.join(temp_dir, "settings.json")
            try:
                response = dashboard_app.app.test_client().post(
                    "/api/settings",
                    json={"trade_spot": False, "trade_futures": True, "leverage": 125},
                )
                self.assertEqual(response.status_code, 200)
                settings = response.get_json()["settings"]
                self.assertEqual(settings["max_leverage"], config.EFFECTIVE_MAX_LEVERAGE)
                self.assertEqual(settings["futures_leverage_caps"]["BTC/USDT"], 125)
                self.assertEqual(settings["futures_effective_leverages"]["BTC/USDT"], config.EFFECTIVE_MAX_LEVERAGE)
                self.assertEqual(settings["futures_effective_leverages"]["PEPE/USDT"], config.EFFECTIVE_MAX_LEVERAGE)
                self.assertFalse(settings["futures_leverage_details"]["BTC/USDT"]["verified"])
            finally:
                dashboard_app.SETTINGS_FILE = original_settings_file

    def test_settings_api_parses_false_string_without_enabling_spot(self):
        original_settings_file = dashboard_app.SETTINGS_FILE
        with tempfile.TemporaryDirectory() as temp_dir:
            dashboard_app.SETTINGS_FILE = os.path.join(temp_dir, "settings.json")
            try:
                response = dashboard_app.app.test_client().post(
                    "/api/settings",
                    json={"trade_spot": "false", "trade_futures": "true", "leverage": 8},
                )
                self.assertEqual(response.status_code, 200)
                settings = response.get_json()["settings"]
                self.assertFalse(settings["trade_spot"])
                self.assertTrue(settings["trade_futures"])
            finally:
                dashboard_app.SETTINGS_FILE = original_settings_file


if __name__ == "__main__":
    unittest.main()

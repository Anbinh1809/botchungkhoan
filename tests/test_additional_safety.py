import hashlib
import ast
import json
import math
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import pandas as pd

import app as dashboard
import adaptive_learning
import agents
import backtest
import config
import evolution
import main
import memory
import ml_model
import skynet
import sentiment
import regime
import runtime_metrics
import paper_ledger
import whale_tracker
from dqn_agent import DQNAgent
from instance_lock import ProcessInstanceLock


class AdditionalSafetyTests(unittest.TestCase):
    def test_dashboard_runtime_health_is_healthy_when_heartbeat_and_metrics_are_fresh(self):
        health = dashboard._dashboard_runtime_health(
            {
                "updated_at": 990.0,
                "errors": [{"timestamp": 995.0, "stage": "scan", "status": "ok"}],
            },
            {"status": "running", "updated_at": 999.0},
            now=1000.0,
        )
        self.assertEqual(health["status"], "healthy")
        self.assertEqual(health["recent_error_count"], 0)

    def test_dashboard_runtime_health_detects_stale_bot_and_recent_errors(self):
        health = dashboard._dashboard_runtime_health(
            {
                "updated_at": 700.0,
                "errors": [
                    {"timestamp": 990.0, "stage": "ohlcv_fetch", "status": "error"},
                ],
            },
            {"status": "running", "updated_at": 800.0},
            now=1000.0,
        )
        self.assertEqual(health["status"], "critical")
        self.assertEqual(health["recent_error_count"], 1)
        self.assertTrue(any("Heartbeat" in reason for reason in health["reasons"]))

    def test_dashboard_runtime_health_detects_dead_bot_even_with_fresh_heartbeat(self):
        health = dashboard._dashboard_runtime_health(
            {"updated_at": 999.0, "errors": []},
            {"status": "running", "updated_at": 999.0},
            now=1000.0,
            bot_running=False,
        )
        self.assertEqual(health["status"], "critical")
        self.assertTrue(any("main.py" in reason for reason in health["reasons"]))

    def test_position_lock_does_not_nest_daily_pnl_file_io(self):
        with open("main.py", encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        nested_calls = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.With):
                continue
            has_position_lock = any(
                isinstance(item.context_expr, ast.Name)
                and item.context_expr.id == "positions_lock"
                for item in node.items
            )
            if not has_position_lock:
                continue
            for child in ast.walk(node):
                if not isinstance(child, ast.Call) or not isinstance(child.func, ast.Name):
                    continue
                if child.func.id in {"get_daily_pnl", "update_daily_pnl"}:
                    nested_calls.append(child.func.id)
        self.assertEqual(nested_calls, [])

    def test_runtime_metrics_throttles_persistence_retries_after_io_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = runtime_metrics.RuntimeMetrics(
                os.path.join(temp_dir, "runtime_metrics.json")
            )
            with (
                mock.patch.object(runtime_metrics.time, "time", return_value=100.0),
                mock.patch.object(runtime_metrics.os, "replace", side_effect=OSError("disk unavailable")) as replace,
            ):
                for _index in range(25):
                    metrics.record_latency("scan", 10)

            self.assertEqual(replace.call_count, 1)
            self.assertEqual(metrics.events_since_persist, 25)

    def test_runtime_metrics_persists_the_current_update_timestamp(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "runtime_metrics.json")
            metrics = runtime_metrics.RuntimeMetrics(path)
            metrics.last_persist = 100.0

            with mock.patch.object(runtime_metrics.time, "time", return_value=200.0):
                metrics._persist_unlocked()

            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertEqual(payload["updated_at"], 200.0)
            self.assertEqual(metrics.last_persist, 200.0)

    def test_runtime_latency_window_survives_reload_for_percentiles(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "runtime_metrics.json")
            metrics = runtime_metrics.RuntimeMetrics(path)
            metrics.record_latency("scan", 10)
            metrics.record_latency("scan", 30)
            metrics._persist_unlocked()

            reloaded = runtime_metrics.RuntimeMetrics(path)
            snapshot = reloaded.snapshot()
            self.assertEqual(snapshot["latencies"]["scan"]["count"], 2)
            self.assertEqual(snapshot["latencies"]["scan"]["p95_ms"], 29.0)

    def test_single_instance_lock_rejects_a_second_owner(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "bot.lock")
            first = ProcessInstanceLock(path)
            second = ProcessInstanceLock(path)
            try:
                self.assertTrue(first.acquire())
                self.assertFalse(second.acquire())
            finally:
                second.close()
                first.close()
            self.assertTrue(second.acquire())
            second.close()

    def test_decision_funnel_persists_reason_counts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "decision_stats.json")
            from adaptive_learning import DecisionFunnel

            funnel = DecisionFunnel(path)
            funnel.record("fud_veto", "BTC/USDT", "SELL", "HIGH_VOLATILITY", -0.01, "market shock")
            funnel.record("ml_gate", "ETH/USDT", "BUY", "TRENDING", 0.002, "ML below threshold")
            funnel.persist()
            restored = DecisionFunnel(path)
            snapshot = restored.snapshot()
            self.assertEqual(snapshot["total_events"], 2)
            self.assertEqual(snapshot["reason_counts"]["fud_veto"], 1)
            self.assertEqual(snapshot["symbols_tracked"], 2)
            self.assertEqual(snapshot["regime_counts"]["high_volatility"], 1)
            self.assertEqual(snapshot["recent_events"][-1]["expected_value_pct"], 0.002)

            recent = snapshot["recent_summary"]
            self.assertEqual(recent["window_events"], 2)
            self.assertEqual(recent["directional_signals"], 2)
            self.assertEqual(recent["entry_opened"], 0)
            self.assertEqual(recent["top_reason"], "fud_veto")

    def test_decision_funnel_bounds_dynamic_dimensions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "decision_stats.json")
            from adaptive_learning import DecisionFunnel

            funnel = DecisionFunnel(path)
            for index in range(300):
                funnel.record(
                    f"reason-{index}",
                    f"coin-{index}",
                    f"signal-{index}",
                    f"regime-{index}",
                )
            snapshot = funnel.snapshot()
            self.assertEqual(snapshot["total_events"], 300)
            self.assertLessEqual(
                len(snapshot["reason_counts"]), adaptive_learning.MAX_DECISION_REASONS
            )
            self.assertLessEqual(
                snapshot["symbols_tracked"], adaptive_learning.MAX_DECISION_SYMBOLS
            )
            self.assertLessEqual(
                len(snapshot["signal_counts"]), adaptive_learning.MAX_DECISION_SIGNALS
            )
            self.assertLessEqual(
                len(snapshot["regime_counts"]), adaptive_learning.MAX_DECISION_REGIMES
            )

    def test_risk_gate_reason_prioritizes_expected_value_veto(self):
        self.assertEqual(
            main._risk_gate_reason("EXPECTED_VALUE_VETO: edge too small"),
            "expected_value_veto",
        )
        self.assertEqual(main._risk_gate_reason("VETO: market shock"), "fud_veto")
        self.assertEqual(main._risk_gate_reason("Kelly too small"), "risk_rejected")

    def test_regime_snapshot_uses_closed_candles_and_exposes_metrics(self):
        close = pd.Series([100 + index * 0.5 for index in range(240)])
        frame = pd.DataFrame({
            "open": close - 0.1,
            "high": close + 0.6,
            "low": close - 0.6,
            "close": close,
            "volume": [1000 + (index % 5) * 10 for index in range(240)],
        })
        snapshot = regime.get_market_regime_snapshot(frame)
        self.assertEqual(snapshot["regime"], "TRENDING")
        self.assertEqual(snapshot["direction"], "UPTREND")
        self.assertGreater(snapshot["confidence"], 0)
        self.assertEqual(regime.detect_market_regime(frame), "TRENDING")

    def test_market_data_cache_reuses_candles_and_batches_prices(self):
        class FakeExchange:
            has = {"fetchTickers": True}

            def __init__(self):
                self.ohlcv_calls = 0
                self.ticker_calls = 0

            def fetch_ohlcv(self, symbol, timeframe, limit=50):
                self.ohlcv_calls += 1
                return [[1000, 1, 2, 0.5, 1.5, 10], [2000, 1.5, 2.5, 1, 2, 11]]

            def fetch_tickers(self, symbols):
                self.ticker_calls += 1
                return {symbol: {"last": 123.4} for symbol in symbols}

        exchange = FakeExchange()
        main._ohlcv_cache.clear()
        first = main.fetch_data(exchange, "BTC/USDT", "1h", limit=2, cache_ttl=60)
        second = main.fetch_data(exchange, "BTC/USDT", "1h", limit=2, cache_ttl=60)
        prices = main.fetch_current_prices(exchange, ["BTC/USDT", "ETH/USDT"])
        self.assertEqual(exchange.ohlcv_calls, 1)
        self.assertEqual(len(first), len(second))
        self.assertEqual(exchange.ticker_calls, 1)
        self.assertEqual(prices["BTC/USDT"], 123.4)
        main._ohlcv_cache.clear()

    def test_market_data_retries_only_transient_exchange_failures(self):
        class FlakyExchange:
            options = {"defaultType": "spot"}
            has = {"fetchTickers": True}
            markets = {"BTC/USDT": {"active": True}}

            def __init__(self):
                self.ohlcv_calls = 0
                self.ticker_calls = 0

            def fetch_ohlcv(self, _symbol, _timeframe, limit=50):
                self.ohlcv_calls += 1
                if self.ohlcv_calls == 1:
                    raise RuntimeError("temporary timeout")
                return [[1000, 1, 2, 0.5, 1.5, 10], [2000, 1.5, 2.5, 1, 2, 11]][-limit:]

            def fetch_tickers(self, _symbols):
                self.ticker_calls += 1
                if self.ticker_calls == 1:
                    raise RuntimeError("429 rate limit")
                return {"BTC/USDT": {"last": 123.4}}

        exchange = FlakyExchange()
        with mock.patch.object(main.time, "sleep") as sleep:
            frame = main.fetch_data(exchange, "BTC/USDT", "5m", limit=2, cache_ttl=0)
            prices = main.fetch_current_prices(exchange, ["BTC/USDT"])
        self.assertEqual(len(frame), 2)
        self.assertEqual(prices["BTC/USDT"], 123.4)
        self.assertEqual(exchange.ohlcv_calls, 2)
        self.assertEqual(exchange.ticker_calls, 2)
        self.assertEqual(sleep.call_count, 2)

    def test_market_data_sanitizes_invalid_and_duplicate_candles_before_cache(self):
        class MalformedExchange:
            options = {"defaultType": "spot"}
            has = {"fetchTickers": False}
            markets = {"BTC/USDT": {"active": True}}

            def fetch_ohlcv(self, _symbol, _timeframe, limit=50):
                return [
                    [3000, 3, 4, 2, 3.5, 10],
                    [1000, 1, 2, 0.5, 1.5, 10],
                    [1000, 1, 2, 0.5, 1.8, 11],
                    [4000, 1, 2, 0.5, float("nan"), 10],
                    [5000, 0, 2, 0.5, 1.2, 10],
                ][-limit:]

        frame = main.fetch_data(
            MalformedExchange(), "BTC/USDT", "5m", limit=5, cache_ttl=60
        )
        self.assertEqual(len(frame), 2)
        self.assertTrue(frame["timestamp"].is_unique)
        self.assertTrue(frame["timestamp"].is_monotonic_increasing)
        self.assertAlmostEqual(float(frame.iloc[0]["close"]), 1.8)
        self.assertTrue(frame[["open", "high", "low", "close", "volume"]].notna().all().all())
        main._ohlcv_cache.clear()

    def test_shadow_uses_ohlcv_fallback_only_when_ticker_is_missing(self):
        class ShadowStub:
            def __init__(self):
                self.calls = []

            def mark_prices(self, prices):
                self.calls.append(prices)
                return 1

        shadow = ShadowStub()
        self.assertEqual(
            main._settle_shadow_with_ohlcv_fallback(
                shadow, "BTC/USDT", 123.0, {"ETH/USDT": 456.0}
            ),
            1,
        )
        self.assertEqual(shadow.calls, [{"BTC/USDT": 123.0}])
        self.assertEqual(
            main._settle_shadow_with_ohlcv_fallback(
                shadow, "BTC/USDT", 124.0, {"BTC/USDT": 124.0}
            ),
            0,
        )
        self.assertEqual(len(shadow.calls), 1)

    def test_futures_symbol_resolution_uses_legacy_aliases_and_fails_closed(self):
        class FakeFuturesExchange:
            options = {"defaultType": "future"}
            markets = {
                "BTC/USDT:USDT": {"active": True},
                "RENDER/USDT:USDT": {"active": True},
                "FTM/USDT:USDT": {"active": True},
            }
            has = {"fetchTickers": True}

            def __init__(self):
                self.ohlcv_symbols = []
                self.ticker_symbols = []

            def fetch_ohlcv(self, symbol, timeframe, limit=50):
                self.ohlcv_symbols.append(symbol)
                return [[1000, 1, 2, 0.5, 1.5, 10], [2000, 1.5, 2.5, 1, 2, 11]]

            def fetch_tickers(self, symbols):
                self.ticker_symbols.append(list(symbols))
                return {symbol: {"last": 123.4} for symbol in symbols}

        exchange = FakeFuturesExchange()
        self.assertEqual(
            config.resolve_exchange_symbol(exchange, "RNDR/USDT"),
            "RENDER/USDT:USDT",
        )
        self.assertEqual(
            config.resolve_exchange_symbol(exchange, "FTM/USDT"),
            "FTM/USDT:USDT",
        )
        self.assertIsNone(config.resolve_exchange_symbol(exchange, "PEPE/USDT"))

        frame = main.fetch_data(exchange, "RNDR/USDT", "5m", limit=2, cache_ttl=0)
        prices = main.fetch_current_prices(exchange, ["RNDR/USDT", "PEPE/USDT"])
        self.assertEqual(exchange.ohlcv_symbols, ["RENDER/USDT:USDT"])
        self.assertEqual(exchange.ticker_symbols, [["RENDER/USDT:USDT"]])
        self.assertEqual(prices["RNDR/USDT"], 123.4)
        self.assertEqual(len(frame), 2)
        main._ohlcv_cache.clear()

    def test_ohlcv_cache_evicts_old_entries_at_a_bounded_limit(self):
        class CacheExchange:
            options = {"defaultType": "spot"}
            has = {"fetchTickers": False}
            markets = {
                f"COIN{index}/USDT": {"active": True}
                for index in range(main.MAX_OHLCV_CACHE_ENTRIES + 4)
            }

            def fetch_ohlcv(self, symbol, timeframe, limit=50):
                return [[1000, 1, 2, 0.5, 1.5, 10], [2000, 1.5, 2.5, 1, 2, 11]]

        main._ohlcv_cache.clear()
        exchange = CacheExchange()
        try:
            for index in range(main.MAX_OHLCV_CACHE_ENTRIES + 4):
                main.fetch_data(exchange, f"COIN{index}/USDT", "5m", limit=2, cache_ttl=60)
            self.assertLessEqual(len(main._ohlcv_cache), main.MAX_OHLCV_CACHE_ENTRIES)
            self.assertIn(
                (id(exchange), f"COIN{main.MAX_OHLCV_CACHE_ENTRIES + 3}/USDT", "5m", 2),
                main._ohlcv_cache,
            )
        finally:
            main._ohlcv_cache.clear()

    def test_liquidity_filter_uses_closed_quote_volume_and_runtime_metrics(self):
        timestamps = pd.date_range("2026-01-01", periods=20, freq="5min")
        liquid = pd.DataFrame({
            "timestamp": timestamps,
            "open": [100.0] * 20,
            "high": [101.0] * 20,
            "low": [99.0] * 20,
            "close": [100.0] * 20,
            "volume": [3000.0] * 20,
        })
        illiquid = liquid.copy()
        illiquid["volume"] = 1.0
        accepted, quote_volume, reason = main._assess_liquidity(liquid)
        self.assertTrue(accepted)
        self.assertGreaterEqual(quote_volume, config.MIN_AVG_QUOTE_VOLUME_USDT)
        self.assertEqual(reason, "ok")
        rejected, quote_volume, reason = main._assess_liquidity(illiquid)
        self.assertFalse(rejected)
        self.assertLess(quote_volume, config.MIN_AVG_QUOTE_VOLUME_USDT)
        self.assertEqual(reason, "below_minimum_quote_volume")

        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = runtime_metrics.RuntimeMetrics(
                os.path.join(temp_dir, "runtime.json"), max_events=50
            )
            metrics.record_latency("scan", 10)
            metrics.record_latency("scan", 30)
            metrics.record_market("BTC/USDT", "accepted", 1_000_000, "ok")
            metrics.record_cache("ohlcv", "hit")
            metrics.record_cache("ohlcv", "miss")
            metrics.record_cache("ohlcv", "write")
            metrics.record_execution("complete", "spot")
            metrics.record_execution("partial", "future", reduce_only=True)
            snapshot = metrics.snapshot()
            self.assertEqual(snapshot["latencies"]["scan"]["count"], 2)
            self.assertEqual(snapshot["latencies"]["scan"]["p95_ms"], 29.0)
            self.assertEqual(snapshot["market"]["accepted"], 1)
            self.assertEqual(snapshot["cache"]["ohlcv"]["hits"], 1)
            self.assertEqual(snapshot["cache"]["ohlcv"]["misses"], 1)
            self.assertEqual(snapshot["cache"]["ohlcv"]["writes"], 1)
            self.assertEqual(snapshot["execution"]["complete"], 1)
            self.assertEqual(snapshot["execution"]["partial"], 1)
            self.assertEqual(snapshot["execution"]["reduce_only"], 1)

    def test_runtime_metrics_bound_dynamic_buckets(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics = runtime_metrics.RuntimeMetrics(
                os.path.join(temp_dir, "runtime.json"), max_events=50
            )
            for index in range(runtime_metrics.MAX_CACHE_BUCKETS + 5):
                metrics.record_cache(f"cache-{index}", "hit")
            for index in range(runtime_metrics.MAX_MARKET_SYMBOLS + 5):
                metrics.record_market(f"COIN{index}/USDT", "filtered")
            for index in range(runtime_metrics.MAX_MARKET_TYPES + 5):
                metrics.record_execution("complete", f"market-{index}")
            for index in range(runtime_metrics.MAX_LATENCY_STAGES + 5):
                metrics.record_latency(f"stage-{index}", index)
            snapshot = metrics.snapshot()
            self.assertLessEqual(
                len(snapshot["cache"]), runtime_metrics.MAX_CACHE_BUCKETS
            )
            self.assertLessEqual(
                len(snapshot["market"]["last_symbols"]),
                runtime_metrics.MAX_MARKET_SYMBOLS,
            )
            self.assertLessEqual(
                len(snapshot["execution"]["by_market"]),
                runtime_metrics.MAX_MARKET_TYPES,
            )
            self.assertLessEqual(
                len(snapshot["latencies"]), runtime_metrics.MAX_LATENCY_STAGES
            )
            self.assertEqual(snapshot["execution"]["complete"], runtime_metrics.MAX_MARKET_TYPES + 5)

    def test_walk_forward_rejects_unstable_fold_results(self):
        champion = {
            "trades": 10, "net_return": 0.01, "profit_factor": 1.1,
            "max_drawdown": 0.03, "folds": 4, "positive_fold_ratio": 0.5,
        }
        challenger = {
            "trades": 10, "net_return": 0.03, "profit_factor": 1.2,
            "max_drawdown": 0.03, "folds": 4, "positive_fold_ratio": 0.25,
        }
        decision = backtest.select_challenger(champion, challenger)
        self.assertFalse(decision["approved"])
        self.assertTrue(any("half" in reason for reason in decision["reasons"]))

    def test_whale_refresh_does_not_block_signal_path(self):
        original_network = whale_tracker.get_network_activity
        original_btc = whale_tracker.get_btc_large_transactions
        original_eth = whale_tracker.get_eth_large_transactions
        original_last = whale_tracker._last_whale_check
        original_in_progress = whale_tracker._refresh_in_progress
        started = threading.Event()
        release = threading.Event()

        def slow_network():
            started.set()
            release.wait(2)
            return "NORMAL_ACTIVITY"

        try:
            whale_tracker.get_network_activity = slow_network
            whale_tracker.get_btc_large_transactions = lambda: "NORMAL"
            whale_tracker.get_eth_large_transactions = lambda: "NORMAL"
            whale_tracker._last_whale_check = 0
            whale_tracker._refresh_in_progress = False
            started_at = time.perf_counter()
            result = whale_tracker.get_whale_movements()
            elapsed = time.perf_counter() - started_at
            self.assertLess(elapsed, 0.5)
            self.assertEqual(result[0], "NORMAL")
            self.assertTrue(started.wait(1))
            release.set()
            deadline = time.time() + 2
            while whale_tracker._refresh_in_progress and time.time() < deadline:
                time.sleep(0.01)
            self.assertFalse(whale_tracker._refresh_in_progress)
        finally:
            release.set()
            whale_tracker.get_network_activity = original_network
            whale_tracker.get_btc_large_transactions = original_btc
            whale_tracker.get_eth_large_transactions = original_eth
            whale_tracker._last_whale_check = original_last
            whale_tracker._refresh_in_progress = original_in_progress

    def test_expected_value_gate_includes_costs_and_rejects_negative_edge(self):
        favorable = agents.calculate_expected_value("BUY", 100, 1, 1.5, 3.0, 0.60)
        unfavorable = agents.calculate_expected_value("BUY", 100, 1, 1.5, 3.0, 0.40)
        self.assertTrue(favorable["valid"])
        self.assertGreater(favorable["net_ev_pct"], config.ENTRY_MIN_EXPECTED_VALUE_PCT)
        self.assertLess(unfavorable["net_ev_pct"], 0)

        manager = object.__new__(agents.RiskManagerAgent)
        safe, factor, reason = manager.assess_risk(
            None, "BTC/USDT", "BUY", 0.40, 50, False, {},
            expected_value=unfavorable,
        )
        self.assertFalse(safe)
        self.assertEqual(factor, 0)
        self.assertIn("EXPECTED_VALUE_VETO", reason)

    def test_live_risk_fails_closed_when_public_risk_endpoint_is_missing(self):
        class MissingRiskEndpoints:
            options = {"defaultType": "spot"}
            markets = {"BTC/USDT": {"active": True}}
            has = {}

        manager = object.__new__(agents.RiskManagerAgent)
        manager.api_cache = {}
        manager.CACHE_TTL = 60
        manager.MAX_SAME_SIDE = 2
        manager.MAX_PER_CORR_GROUP = 2
        manager.correlation_groups = {}
        with mock.patch.object(agents, "PAPER_TRADING", False):
            safe, factor, reason = manager.assess_risk(
                MissingRiskEndpoints(),
                "BTC/USDT",
                "BUY",
                0.7,
                50,
                False,
                {},
            )
        self.assertFalse(safe)
        self.assertEqual(factor, 0)
        self.assertIn("LIVE_RISK_DATA_UNAVAILABLE", reason)

    def test_sentiment_extreme_fear_is_not_alone_a_crisis_veto(self):
        self.assertFalse(sentiment._is_hard_sentiment_veto(15, "Extreme Fear"))
        self.assertTrue(sentiment._is_hard_sentiment_veto(10, "Extreme Fear"))
        self.assertTrue(sentiment._is_hard_sentiment_veto(50, "Exchange Hack"))

    def test_memory_keeps_only_the_recent_configured_limit(self):
        original_file = memory.MEMORY_FILE
        original_save = memory.save_memory_async
        snapshots = []
        with tempfile.TemporaryDirectory() as temp_dir:
            memory.MEMORY_FILE = os.path.join(temp_dir, "memory.json")
            memory.save_memory_async = lambda snapshot: snapshots.append(snapshot)
            try:
                rag = memory.RAGMemory()
                for index in range(memory.MEMORY_LIMIT + 7):
                    lesson = f"rule-{index}-{hashlib.sha256(str(index).encode()).hexdigest()}"
                    rag.add_lesson("BTC/USDT", "LONG", 50, 0.1, 0.05, lesson)

                self.assertEqual(len(rag.memories), memory.MEMORY_LIMIT)
                self.assertEqual(len(snapshots[-1]), memory.MEMORY_LIMIT)
            finally:
                memory.MEMORY_FILE = original_file
                memory.save_memory_async = original_save

    def test_risk_streak_resets_when_legacy_history_is_from_previous_day(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            history_path = os.path.join(temp_dir, "trade_history.json")
            with open(history_path, "w", encoding="utf-8") as handle:
                json.dump({"consecutive_wins": 1, "consecutive_losses": 5}, handle)
            yesterday = time.time() - 86400
            os.utime(history_path, (yesterday, yesterday))

            manager = object.__new__(agents.RiskManagerAgent)
            manager._history_lock = threading.Lock()
            manager.trade_history_file = history_path
            manager.consecutive_wins = 0
            manager.consecutive_losses = 0
            manager.streak_date = None
            manager._load_trade_history()

            self.assertEqual(manager.consecutive_wins, 0)
            self.assertEqual(manager.consecutive_losses, 0)
            self.assertEqual(manager.streak_date, time.strftime("%Y-%m-%d"))
            with open(history_path, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["streak_date"], manager.streak_date)

    def test_dashboard_ignores_stale_bot_heartbeat(self):
        original_heartbeat_file = dashboard.HEARTBEAT_FILE
        with tempfile.TemporaryDirectory() as temp_dir:
            dashboard.HEARTBEAT_FILE = os.path.join(temp_dir, "bot_heartbeat.json")
            try:
                dashboard.save_json(
                    {"pid": os.getpid(), "status": "running", "updated_at": time.time()},
                    dashboard.HEARTBEAT_FILE,
                )
                with mock.patch.object(dashboard, "_pid_is_running", return_value=True):
                    self.assertTrue(dashboard._heartbeat_process_running())
                dashboard.save_json(
                    {"pid": os.getpid(), "status": "running", "updated_at": time.time() - 120},
                    dashboard.HEARTBEAT_FILE,
                )
                with mock.patch.object(dashboard, "_pid_is_running", return_value=True):
                    self.assertFalse(dashboard._heartbeat_process_running())
            finally:
                dashboard.HEARTBEAT_FILE = original_heartbeat_file

    def test_dashboard_runtime_metrics_omits_persisted_raw_latency_samples(self):
        payload = {
            "latencies": {"scan": {"count": 3, "p95_ms": 12.0, "samples": [1.0, 2.0, 3.0]}},
            "cache": {"ohlcv": {"hits": 3}},
        }
        sanitized = dashboard._dashboard_runtime_metrics(payload)
        self.assertNotIn("samples", sanitized["latencies"]["scan"])
        self.assertEqual(sanitized["latencies"]["scan"]["p95_ms"], 12.0)
        self.assertEqual(sanitized["cache"], payload["cache"])

    def test_dashboard_ml_health_omits_persisted_sample_history(self):
        payload = {
            "model_schema_version": 4,
            "symbols": {
                "BTC/USDT": {
                    "samples": 2,
                    "brier_score": 0.01,
                    "history": [{"probability": 0.9, "actual_class": 1}],
                }
            },
        }
        sanitized = dashboard._dashboard_ml_health(payload)
        self.assertNotIn("history", sanitized["symbols"]["BTC/USDT"])
        self.assertEqual(sanitized["symbols"]["BTC/USDT"]["samples"], 2)

    def test_dqn_does_not_become_a_risk_signal_before_training(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            agent = DQNAgent(
                state_dim=2,
                action_dim=3,
                model_path=os.path.join(temp_dir, "dqn_model.pth"),
            )
            self.assertFalse(agent.is_ready_for_inference())
            self.assertFalse(agent.remember([math.nan, 0], 1, 1, [0, 0], True))
            with self.assertRaises(ValueError):
                agent.get_action_q_values([0])

            agent.train_step = agent.min_train_steps
            self.assertTrue(agent.is_ready_for_inference())

    def test_dqn_health_replaces_non_finite_metrics_with_json_safe_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, "dqn_model.pth")
            agent = DQNAgent(state_dim=2, action_dim=3, model_path=model_path)
            agent.last_loss = math.nan
            agent.reward_sum = math.inf
            agent._persist_health()

            with open(agent.health_path, "r", encoding="utf-8") as handle:
                health = json.load(handle)
            self.assertTrue(all(math.isfinite(float(health[key])) for key in (
                "epsilon", "last_loss", "mean_reward", "updated_at"
            )))

    def test_dqn_replay_memory_survives_a_restart(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = os.path.join(temp_dir, "dqn_model.pth")
            agent = DQNAgent(state_dim=2, action_dim=3, model_path=model_path)
            self.assertTrue(agent.remember([0.1, 0.2], 1, 0.4, [0.1, 0.2], True))
            self.assertEqual(agent.get_health()["replay_samples"], 1)

            reloaded = DQNAgent(state_dim=2, action_dim=3, model_path=model_path)
            self.assertEqual(reloaded.get_health()["replay_samples"], 1)
            self.assertEqual(reloaded.get_health()["observed_actions"][1], 1)

    def test_deferred_hold_outcome_survives_restart_and_uses_closed_horizon(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "pending_holds.json")
            timestamps = pd.date_range("2026-01-01", periods=10, freq="5min")
            frame = pd.DataFrame({
                "timestamp": timestamps,
                "open": [100.0] * 10,
                "high": [101.0] * 10,
                "low": [99.0] * 10,
                "close": [100.0, 100.0, 100.0, 100.0, 100.0, 101.0, 102.0, 103.0, 103.0, 103.0],
                "volume": [1000.0] * 10,
            })
            tracker = agents.DeferredHoldTracker(path=path, horizon=3, cost_pct=0.004)
            self.assertTrue(tracker.record("BTC/USDT", frame.iloc[:6], "BUY", [0.1, 0.2]))
            self.assertFalse(tracker.record("BTC/USDT", frame.iloc[:6], "BUY", [0.1, 0.2]))

            reloaded = agents.DeferredHoldTracker(path=path, horizon=3, cost_pct=0.004)
            resolved = reloaded.evaluate("BTC/USDT", frame, [0.2, 0.3])
            self.assertEqual(len(resolved), 1)
            self.assertLess(resolved[0]["reward"], 0)
            self.assertEqual(reloaded.pending, {})

    def test_deferred_hold_feeds_hold_and_counterfactual_action_rewards(self):
        manager = agents.RiskManagerAgent()
        manager.dqn = object()
        manager.hold_tracker = mock.Mock()
        manager.hold_tracker.evaluate.return_value = [{
            "state": [0.1, 0.2],
            "next_state": [0.2, 0.3],
            "reward": -1.25,
            "proposed_action": "BUY",
        }]
        manager.update_dqn_reward = mock.Mock()

        self.assertEqual(manager.process_deferred_holds("BTC/USDT", object(), [0.2, 0.3]), 1)
        self.assertEqual(manager.update_dqn_reward.call_count, 2)
        manager.update_dqn_reward.assert_any_call(
            [0.1, 0.2], "HOLD", -1.25, [0.2, 0.3]
        )
        manager.update_dqn_reward.assert_any_call(
            [0.1, 0.2], "BUY", 1.25, [0.2, 0.3]
        )

    def test_memory_context_penalty_is_symbol_specific_and_bounded(self):
        original_file = memory.MEMORY_FILE
        original_save = memory.save_memory_async
        with tempfile.TemporaryDirectory() as temp_dir:
            memory.MEMORY_FILE = os.path.join(temp_dir, "memory.json")
            memory.save_memory_async = lambda _snapshot: None
            try:
                rag = memory.RAGMemory()
                for index in range(6):
                    rag.add_lesson("BTC/USDT", "LONG", 70 + index, 1.0, 0.5, f"loss-{index}")
                context = rag.get_context_penalty("BTC/USDT", 72, 1.1, 0.4)
                self.assertGreater(context["penalty"], 0)
                self.assertLessEqual(context["penalty"], 0.25)
                self.assertEqual(rag.get_context_penalty("ETH/USDT", 72, 1.1, 0.4)["penalty"], 0)
            finally:
                memory.MEMORY_FILE = original_file
                memory.save_memory_async = original_save

    def test_pid_matching_rejects_similarly_named_unrelated_scripts(self):
        class CompletedProcess:
            returncode = 0

            def __init__(self, stdout):
                self.stdout = stdout

        original_running = dashboard._pid_is_running
        original_run = dashboard.subprocess.run
        try:
            dashboard._pid_is_running = lambda _pid: True
            dashboard.subprocess.run = lambda *_args, **_kwargs: CompletedProcess(
                'python.exe C:\\bots\\not_main.py'
            )
            self.assertFalse(dashboard._pid_matches_script(321, "main.py"))

            dashboard.subprocess.run = lambda *_args, **_kwargs: CompletedProcess(
                'python.exe C:\\AllDuAn\\botchungkhoan\\main.py'
            )
            self.assertTrue(dashboard._pid_matches_script(321, "main.py"))

            dashboard.subprocess.run = lambda *_args, **_kwargs: CompletedProcess(
                'python.exe C:\\other-project\\main.py'
            )
            self.assertFalse(dashboard._pid_matches_script(321, "main.py"))
        finally:
            dashboard._pid_is_running = original_running
            dashboard.subprocess.run = original_run

    def test_disabled_strategy_evolution_exits_without_starting_exchange_work(self):
        self.assertFalse(main.SKYNET_EVOLUTION_ENABLED)
        original_init_exchange = main.init_exchange
        try:
            main.init_exchange = lambda *_args, **_kwargs: self.fail(
                "disabled strategy evolution must not initialize an exchange"
            )
            self.assertIsNone(main.background_evolution_thread())
        finally:
            main.init_exchange = original_init_exchange

    def test_dashboard_refuses_non_finite_json(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "state.json")
            with self.assertRaises(ValueError):
                dashboard.save_json({"bad": math.nan}, path)
            self.assertFalse(os.path.exists(path))

    def test_paper_settings_cap_futures_leverage(self):
        settings = dashboard._normalized_settings(
            {"trade_spot": False, "trade_futures": True, "leverage": 92}
        )
        self.assertEqual(settings["leverage"], 5)

    def test_paper_risk_snapshot_includes_open_position_loss(self):
        original_positions_file = main.POSITIONS_FILE
        original_pnl_file = main.PNL_FILE
        original_marks = dict(main.paper_mark_prices)
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                main.POSITIONS_FILE = os.path.join(temp_dir, "positions.json")
                main.PNL_FILE = os.path.join(temp_dir, "pnl.json")
                with open(main.POSITIONS_FILE, "w", encoding="utf-8") as handle:
                    json.dump({
                        "BTC/USDT_SPOT": {
                            "type": "LONG",
                            "average_price": 100,
                            "last_price": 100,
                            "sl_price": 90,
                            "tp_price": 120,
                            "total_amount_usdt": 100,
                            "total_amount_coin": 1,
                            "dca_steps": 0,
                        }
                    }, handle)
                with open(main.PNL_FILE, "w", encoding="utf-8") as handle:
                    json.dump({}, handle)
                main.paper_mark_prices.clear()
                main.paper_mark_prices["BTC/USDT"] = 90
                main._pnl_cache = None
                snapshot = main.get_paper_risk_snapshot()
                self.assertLess(snapshot["unrealized_pnl"], -10)
                self.assertLess(snapshot["equity"], 990)
            finally:
                main.POSITIONS_FILE = original_positions_file
                main.PNL_FILE = original_pnl_file
                main.paper_mark_prices.clear()
                main.paper_mark_prices.update(original_marks)
                main._pnl_cache = None

    def test_ml_requires_directional_evidence_before_reliable(self):
        tracker = ml_model.OnlineAccuracyTracker()
        self.assertFalse(tracker.is_performing_well())
        tracker.record_prediction(0.5, "source", "target")
        self.assertFalse(tracker.record_actual(0.001, "target", "source"))
        self.assertEqual(tracker.total_count, 0)

    def test_ml_flat_outcome_clears_pending_prediction_evidence(self):
        tracker = ml_model.OnlineAccuracyTracker()
        tracker.record_prediction(0.7, "source", "target", "TRENDING")
        self.assertFalse(tracker.record_actual(0.001, "target", "source"))
        self.assertNotIn("source", tracker.pending_predictions)
        self.assertNotIn("source", tracker.pending_probabilities)
        self.assertNotIn("source", tracker.pending_regimes)
        self.assertNotIn("source", tracker.pending_target_timestamps)

    def test_ml_probability_calibration_shrinks_unknown_and_learns_regime(self):
        tracker = ml_model.OnlineAccuracyTracker()
        cold_probability = tracker.calibrate_probability(0.95, "TRENDING")
        self.assertLess(cold_probability, 0.95)
        self.assertGreater(cold_probability, 0.5)
        self.assertEqual(tracker.regime_reliability("TRENDING"), (False, 0))
        for index in range(12):
            tracker.record_prediction(0.8, f"source-{index}", f"target-{index}", "TRENDING")
            tracker.record_actual(0.02, f"target-{index}", f"source-{index}")
        stats = tracker.get_regime_stats()["TRENDING"]
        self.assertEqual(stats["samples"], 12)
        self.assertTrue(stats["reliable"])
        self.assertEqual(tracker.regime_reliability("TRENDING")[1], 12)
        self.assertGreater(tracker.calibrate_probability(0.8, "TRENDING"), 0.5)

    def test_config_redacts_provider_ids_without_name_error(self):
        provider_id = config._provider_id({"type": "groq", "key": "test-key"})
        self.assertEqual(provider_id, "groq:62af8704764f")

    def test_order_book_probe_skips_symbols_missing_from_loaded_markets(self):
        class Exchange:
            markets = {"BTC/USDT": {}}

            def fetch_order_book(self, *_args, **_kwargs):
                self.fail("order book must not be fetched for an unavailable symbol")

        self.assertEqual(agents.strategy.check_whale_walls(Exchange(), "SHIB/USDT:USDT"), "NEUTRAL")

    def test_optimizer_and_evolution_score_round_trip_fees(self):
        self.assertAlmostEqual(backtest._net_trade_return(100, 110, "LONG"), 0.096)
        self.assertAlmostEqual(backtest._net_trade_return(100, 90, "SHORT"), 0.096)
        self.assertAlmostEqual(evolution._net_trade_return(100, 110), 0.096)
        self.assertAlmostEqual(
            backtest._net_trade_return(100, 110, "LONG", total_cost_pct=0.006),
            0.094,
        )

    def test_walk_forward_grid_is_bounded_and_regime_aware(self):
        champion = {"atr_sl_mult": 1.5, "atr_tp_mult": 3.0, "rsi_thresh": 70}
        trending = backtest.generate_candidate_grid(champion, "TRENDING")
        volatile = backtest.generate_candidate_grid(champion, "HIGH_VOLATILITY")
        self.assertGreaterEqual(len(trending), 20)
        self.assertLessEqual(len(trending), 27)
        self.assertNotEqual(trending, volatile)
        self.assertTrue(all(0.5 <= item["atr_sl_mult"] <= 4.0 for item in volatile))

    def test_dynamic_correlation_only_returns_a_size_penalty(self):
        class CorrelationExchange:
            options = {}

            def fetch_ohlcv(self, _symbol, _timeframe, limit=96):
                return [
                    [index, 100 + index, 101 + index, 99 + index, 100 + index, 1000]
                    for index in range(limit)
                ]

        manager = agents.RiskManagerAgent()
        penalty, correlation, matched_symbol = manager.get_dynamic_correlation_penalty(
            CorrelationExchange(),
            "BTC/USDT",
            "BUY",
            {"ETH/USDT_FUTURE": {"type": "LONG"}},
        )
        self.assertGreaterEqual(correlation, manager.CORRELATION_THRESHOLD)
        self.assertGreater(penalty, 0)
        self.assertLessEqual(penalty, 0.25)
        self.assertEqual(matched_symbol, "ETH/USDT")

    def test_challenger_requires_out_of_sample_improvement(self):
        champion = {
            "net_return": 0.10,
            "profit_factor": 1.20,
            "max_drawdown": 0.08,
            "trades": 20,
        }
        weak = {
            "net_return": 0.102,
            "profit_factor": 1.30,
            "max_drawdown": 0.08,
            "trades": 20,
        }
        self.assertFalse(backtest.select_challenger(champion, weak)["approved"])

        strong = {
            "net_return": 0.13,
            "profit_factor": 1.30,
            "max_drawdown": 0.09,
            "trades": 20,
        }
        self.assertTrue(backtest.select_challenger(champion, strong)["approved"])

    def test_walk_forward_refuses_insufficient_history(self):
        frame = pd.DataFrame(
            {
                "open": [100.0] * 100,
                "high": [101.0] * 100,
                "low": [99.0] * 100,
                "close": [100.0] * 100,
                "volume": [1000.0] * 100,
            }
        )
        result = backtest.walk_forward_compare(
            frame,
            {"atr_sl_mult": 1.5, "atr_tp_mult": 3.0, "rsi_thresh": 70},
            {"atr_sl_mult": 1.3, "atr_tp_mult": 3.2, "rsi_thresh": 70},
        )
        self.assertEqual(result["status"], "insufficient_data")

    def test_skynet_rejects_file_capable_numpy_calls(self):
        valid, reason = skynet.validate_python_code(
            "import numpy as np\n\ndef candidate():\n    np.save('unsafe.npy', [1])\n"
        )
        self.assertFalse(valid)
        self.assertIn("save", reason.lower())

    def test_failed_ml_bundle_write_preserves_the_previous_snapshot(self):
        original_path = ml_model.MODEL_BUNDLE_PATH
        original_models = ml_model.global_models
        original_scaler = ml_model.global_scaler
        original_trained = ml_model.is_model_trained
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "model_bundle.pkl")
            with open(path, "wb") as handle:
                handle.write(b"previous-snapshot")
            try:
                ml_model.MODEL_BUNDLE_PATH = path
                ml_model.global_models = [lambda: None]
                ml_model.is_model_trained = True
                with self.assertLogs(level="ERROR"):
                    ml_model.save_model_to_disk()
                with open(path, "rb") as handle:
                    self.assertEqual(handle.read(), b"previous-snapshot")
            finally:
                ml_model.MODEL_BUNDLE_PATH = original_path
                ml_model.global_models = original_models
                ml_model.global_scaler = original_scaler
                ml_model.is_model_trained = original_trained

    def test_dqn_reward_uses_the_state_saved_with_the_position(self):
        class FallbackRiskManager:
            def get_dqn_state(self, *_args):
                raise AssertionError("stored DQN state should be used")

        state = main._position_dqn_state(
            {"dqn_state": [0.1, -1.0, 0.5, 0.2, 0.4]},
            FallbackRiskManager(),
            50,
            "UPTREND",
            50,
            1,
        )
        self.assertEqual(state, [0.1, -1.0, 0.5, 0.2, 0.4])

    def test_position_order_releases_the_state_lock_during_exchange_io(self):
        original_order = main.place_real_order
        worker_acquired = []

        def fake_order(*_args, **_kwargs):
            def probe_lock():
                acquired = main.positions_lock.acquire(timeout=1)
                worker_acquired.append(acquired)
                if acquired:
                    main.positions_lock.release()

            worker = threading.Thread(target=probe_lock)
            worker.start()
            worker.join()
            return "order-result"

        try:
            main.place_real_order = fake_order
            with main.positions_lock:
                self.assertEqual(main._place_order_while_managing_position("BTC"), "order-result")
            self.assertEqual(worker_acquired, [True])
        finally:
            main.place_real_order = original_order

    def test_legacy_paper_equity_is_migrated_once_to_one_wallet(self):
        original_file = main.PERFORMANCE_FILE
        original_adaptive_file = main.ADAPTIVE_HISTORY_FILE
        original_paper_mode = main.PAPER_TRADING
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "performance.json")
            adaptive_path = os.path.join(temp_dir, "adaptive.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "schema_version": 2,
                        "equity_curve": [
                            {"equity": 2000.0, "timestamp": 1},
                            {"equity": 2011.0, "timestamp": 2},
                        ],
                    },
                    handle,
                )
            with open(adaptive_path, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "history": [
                            {
                                "performance": {
                                    "equity_start": 2000.0,
                                    "equity_current": 2011.0,
                                    "equity_return_pct": 0.0055,
                                    "max_drawdown": 0.01,
                                }
                            }
                        ]
                    },
                    handle,
                )
            try:
                main.PERFORMANCE_FILE = path
                main.ADAPTIVE_HISTORY_FILE = adaptive_path
                main.PAPER_TRADING = True
                self.assertTrue(main._migrate_legacy_paper_equity_history())
                self.assertFalse(main._migrate_legacy_paper_equity_history())
                with open(path, encoding="utf-8") as handle:
                    payload = json.load(handle)
                self.assertEqual(payload["paper_equity_model"], "single_wallet")
                self.assertEqual([item["equity"] for item in payload["equity_curve"]], [1000.0, 1011.0])
                with open(adaptive_path, encoding="utf-8") as handle:
                    adaptive_payload = json.load(handle)
                adaptive_summary = adaptive_payload["history"][0]["performance"]
                self.assertEqual(adaptive_payload["paper_equity_model"], "single_wallet")
                self.assertEqual(adaptive_summary["equity_start"], 1000.0)
                self.assertEqual(adaptive_summary["equity_current"], 1011.0)
                self.assertAlmostEqual(adaptive_summary["equity_return_pct"], 0.011)
            finally:
                main.PERFORMANCE_FILE = original_file
                main.ADAPTIVE_HISTORY_FILE = original_adaptive_file
                main.PAPER_TRADING = original_paper_mode

    def test_rndr_render_ledger_repair_is_audited_and_idempotent(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            bad_trade = {
                "symbol": "RNDR/USDT",
                "entry_price": 7.03,
                "exit_price": 1.482,
                "profit_usdt": -100.0,
                "profit_pct": -0.79,
                "timestamp": 1784470541.0,
                "event": "scale_out",
            }
            for name, payload in {
                "performance_history.json": {
                    "trades": [bad_trade],
                    "equity_curve": [{"equity": 900.0, "timestamp": 1784470542.0}],
                },
                "paper_training_history.json": {
                    "trades": [bad_trade],
                    "equity_curve": [{"equity": 900.0, "timestamp": 1784470542.0}],
                },
                "pnl.json": {"2026-07-19": -100.0},
                "trade_history.json": {"consecutive_losses": 1},
            }.items():
                with open(os.path.join(temp_dir, name), "w", encoding="utf-8") as handle:
                    json.dump(payload, handle)

            result = paper_ledger.repair_known_paper_ledger(temp_dir)
            self.assertEqual(result["status"], "applied")
            with open(os.path.join(temp_dir, "performance_history.json"), encoding="utf-8") as handle:
                repaired = json.load(handle)
            self.assertFalse(repaired["trades"][0]["valid_for_performance"])
            self.assertAlmostEqual(repaired["equity_curve"][0]["equity"], 1000.0)
            with open(os.path.join(temp_dir, "pnl.json"), encoding="utf-8") as handle:
                self.assertAlmostEqual(json.load(handle)["2026-07-19"], 0.0)
            self.assertEqual(
                paper_ledger.repair_known_paper_ledger(temp_dir)["status"],
                "already_applied",
            )

    def test_futures_paper_loss_is_capped_at_allocated_margin(self):
        profit, profit_pct = main._position_pnl(
            {
                "type": "LONG",
                "average_price": 7.03,
                "total_amount_coin": 232.7,
                "total_amount_usdt": 327.0,
            },
            1.482,
            "FUTURE",
        )
        self.assertGreaterEqual(profit, -327.0)
        self.assertGreaterEqual(profit_pct, -1.0)

    def test_renamed_symbol_position_is_quarantined_without_metadata(self):
        class FakeFuturesExchange:
            options = {"defaultType": "future"}
            markets = {
                "RENDER/USDT:USDT": {"active": True},
            }

        self.assertFalse(
            main._position_symbol_is_compatible(
                "RNDR/USDT", {"average_price": 7.03}, FakeFuturesExchange()
            )
        )
        self.assertTrue(
            main._position_symbol_is_compatible(
                "RNDR/USDT",
                {"exchange_symbol": "RENDER/USDT:USDT"},
                FakeFuturesExchange(),
            )
        )


if __name__ == "__main__":
    unittest.main()

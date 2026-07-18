import json
import os
import tempfile
import threading
import unittest

import adaptive_learning
import agents
import config
import main
import ml_model
import pandas as pd
import sentiment
from app import app


class LearningObservabilityTests(unittest.TestCase):
    def test_performance_and_adaptive_history_are_persisted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            original_files = (
                adaptive_learning.PERFORMANCE_FILE,
                adaptive_learning.ADAPTIVE_PARAMS_FILE,
                adaptive_learning.ADAPTIVE_HISTORY_FILE,
                adaptive_learning.TRAINING_HISTORY_FILE,
            )
            adaptive_learning.PERFORMANCE_FILE = os.path.join(temp_dir, "performance.json")
            adaptive_learning.ADAPTIVE_PARAMS_FILE = os.path.join(temp_dir, "params.json")
            adaptive_learning.ADAPTIVE_HISTORY_FILE = os.path.join(temp_dir, "history.json")
            adaptive_learning.TRAINING_HISTORY_FILE = os.path.join(temp_dir, "training.json")
            try:
                tracker = adaptive_learning.PerformanceTracker()
                for index in range(20):
                    tracker.record_trade(
                        "BTC/USDT",
                        "LONG",
                        100,
                        101,
                        1 if index < 16 else -1,
                        0.01 if index < 16 else -0.01,
                        mode="paper",
                        event="close",
                    )
                tracker.record_equity_snapshot(1000)
                tracker.record_equity_snapshot(1010)
                summary = tracker.get_performance_summary()
                self.assertEqual(summary["paper_trades"], 20)
                self.assertEqual(summary["sample_status"], "provisional")
                self.assertGreater(summary["profit_factor"], 1)

                tuner = adaptive_learning.AdaptiveParameterTuner(tracker)
                tuner.tune("TRENDING")
                history = adaptive_learning.load_adaptive_history()
                self.assertEqual(len(history), 1)
                self.assertEqual(history[0]["regime"], "TRENDING")
                self.assertIn("risk_factor", history[0]["params"])
                durable_history = adaptive_learning.load_paper_training_history()
                self.assertEqual(len(durable_history["trades"]), 20)
            finally:
                (
                    adaptive_learning.PERFORMANCE_FILE,
                    adaptive_learning.ADAPTIVE_PARAMS_FILE,
                    adaptive_learning.ADAPTIVE_HISTORY_FILE,
                    adaptive_learning.TRAINING_HISTORY_FILE,
                ) = original_files

    def test_paper_readiness_requires_a_long_and_diverse_sample(self):
        now = 1_800_000_000
        readiness = adaptive_learning.evaluate_paper_readiness(
            [
                {
                    "symbol": "BTC/USDT",
                    "profit_usdt": 1,
                    "profit_pct": 0.01,
                    "timestamp": now - 60,
                    "mode": "paper",
                    "event": "close",
                }
            ],
            [{"equity": 1_000, "timestamp": now - 60}],
            {"model_trained": True, "updated_at": now, "symbols": {}},
            now=now,
        )
        self.assertEqual(readiness["status"], "training")
        self.assertFalse(readiness["all_criteria_met"])
        self.assertLess(readiness["passed_criteria"], readiness["total_criteria"])

    def test_adaptive_loader_clamps_stale_risk_expansion(self):
        original_file = adaptive_learning.ADAPTIVE_PARAMS_FILE
        with tempfile.TemporaryDirectory() as temp_dir:
            adaptive_learning.ADAPTIVE_PARAMS_FILE = os.path.join(temp_dir, "params.json")
            with open(adaptive_learning.ADAPTIVE_PARAMS_FILE, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "atr_sl_mult": 1.5,
                        "atr_tp_mult": 2.0,
                        "rsi_thresh": 70,
                        "risk_factor": 1.8,
                    },
                    handle,
                )
            try:
                tuner = adaptive_learning.AdaptiveParameterTuner(
                    adaptive_learning.PerformanceTracker()
                )
                self.assertEqual(tuner.get_current_params()["risk_factor"], 1.2)
                with open(adaptive_learning.ADAPTIVE_PARAMS_FILE, encoding="utf-8") as handle:
                    self.assertEqual(json.load(handle)["risk_factor"], 1.2)
            finally:
                adaptive_learning.ADAPTIVE_PARAMS_FILE = original_file

    def test_paper_readiness_allows_manual_review_only_after_all_checks_pass(self):
        now = 1_800_000_000
        start = now - 31 * 24 * 60 * 60
        symbols = [f"COIN{index}/USDT" for index in range(10)]
        trades = []
        for index in range(300):
            is_win = index < 240
            trades.append(
                {
                    "symbol": symbols[index % len(symbols)],
                    "profit_usdt": 2 if is_win else -1,
                    "profit_pct": 0.01 if is_win else -0.005,
                    "timestamp": start + index * (31 * 24 * 60 * 60 / 299),
                    "mode": "paper",
                    "event": "close",
                }
            )
        equity_curve = [
            {"equity": 1_000 + index, "timestamp": start + index * 86_400}
            for index in range(32)
        ]
        ml_health = {
            "model_trained": True,
            "updated_at": now - 30,
            "symbols": {
                symbol: {"samples": 60, "accuracy": 0.60}
                for symbol in symbols
            },
        }
        readiness = adaptive_learning.evaluate_paper_readiness(
            trades, equity_curve, ml_health, now=now
        )
        self.assertEqual(readiness["status"], "ready_for_manual_review")
        self.assertTrue(readiness["all_criteria_met"])
        self.assertTrue(readiness["manual_review_required"])

    def test_ml_health_snapshot_is_json_safe(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            original_file = ml_model.ML_HEALTH_FILE
            original_last_write = ml_model._last_health_write
            original_trackers = ml_model.accuracy_trackers.copy()
            original_predictions = ml_model.latest_predictions.copy()
            original_importance = ml_model.feature_importances.copy()
            ml_model.ML_HEALTH_FILE = os.path.join(temp_dir, "ml_health.json")
            try:
                tracker = ml_model.OnlineAccuracyTracker()
                tracker.record_prediction(0.8, "candle-1")
                tracker.record_actual(1, "candle-1", "candle-1")
                ml_model.accuracy_trackers.clear()
                ml_model.accuracy_trackers["BTC/USDT"] = tracker
                ml_model.latest_predictions.clear()
                ml_model.latest_predictions["BTC/USDT"] = {"prob": 0.8, "reliable": True}
                ml_model.feature_importances.clear()
                ml_model.feature_importances["rsi_lag0"] = 12.3
                ml_model._persist_ml_health(force=True)
                with open(ml_model.ML_HEALTH_FILE, encoding="utf-8") as handle:
                    payload = json.load(handle)
                self.assertEqual(payload["symbols"]["BTC/USDT"]["samples"], 1)
                self.assertEqual(payload["top_features"][0]["name"], "rsi_lag0")
            finally:
                ml_model.ML_HEALTH_FILE = original_file
                ml_model._last_health_write = original_last_write
                ml_model.accuracy_trackers.clear()
                ml_model.accuracy_trackers.update(original_trackers)
                ml_model.latest_predictions.clear()
                ml_model.latest_predictions.update(original_predictions)
                ml_model.feature_importances.clear()
                ml_model.feature_importances.update(original_importance)

    def test_ml_accuracy_history_survives_a_restart(self):
        original_file = ml_model.ML_HEALTH_FILE
        original_trackers = ml_model.accuracy_trackers.copy()
        with tempfile.TemporaryDirectory() as temp_dir:
            ml_model.ML_HEALTH_FILE = os.path.join(temp_dir, "ml_health.json")
            with open(ml_model.ML_HEALTH_FILE, "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "symbols": {
                            "BTC/USDT": {
                                "samples": 50,
                                "accuracy": 0.60,
                                "correct_predictions": 30,
                            }
                        }
                    },
                    handle,
                )
            try:
                ml_model.accuracy_trackers.clear()
                ml_model._load_persisted_accuracy_trackers()
                tracker = ml_model.get_accuracy_tracker("BTC/USDT")
                self.assertEqual(tracker.total_count, 50)
                self.assertEqual(tracker.correct_count, 30)
                self.assertAlmostEqual(tracker.get_accuracy(), 0.60)
            finally:
                ml_model.ML_HEALTH_FILE = original_file
                ml_model.accuracy_trackers.clear()
                ml_model.accuracy_trackers.update(original_trackers)

    def test_ai_approval_fails_closed_without_provider(self):
        original_keys = list(sentiment.GROQ_API_KEYS)
        original_file = sentiment.AI_STATUS_FILE
        with tempfile.TemporaryDirectory() as temp_dir:
            sentiment.AI_STATUS_FILE = os.path.join(temp_dir, "ai_status.json")
            sentiment.GROQ_API_KEYS.clear()
            sentiment._chart_cache.clear()
            try:
                approved, reason = sentiment.analyze_chart_with_groq("BTC/USDT", None, 0.6)
                self.assertFalse(approved)
                self.assertIn("disabled", reason.lower())
            finally:
                sentiment.GROQ_API_KEYS.extend(original_keys)
                sentiment.AI_STATUS_FILE = original_file

    def test_external_ai_policy_never_asks_a_provider(self):
        original_enabled = sentiment.EXTERNAL_AI_ENABLED
        original_factory = sentiment.get_next_groq_client
        original_file = sentiment.AI_STATUS_FILE
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                sentiment.EXTERNAL_AI_ENABLED = False
                sentiment.AI_STATUS_FILE = os.path.join(temp_dir, "ai_status.json")
                sentiment.get_next_groq_client = lambda *_args, **_kwargs: (_ for _ in ()).throw(
                    AssertionError("External provider must not be called")
                )
                approved, reason = sentiment.analyze_chart_with_groq("BTC/USDT", None, 0.6)
                self.assertFalse(approved)
                self.assertIn("disabled", reason.lower())
            finally:
                sentiment.EXTERNAL_AI_ENABLED = original_enabled
                sentiment.get_next_groq_client = original_factory
                sentiment.AI_STATUS_FILE = original_file

    def test_local_entry_gate_requires_converging_ml_and_technical_evidence(self):
        approved, reason = agents._approve_local_signal(
            "BUY", "UPTREND", 0.67, 0.82, True, "HIGH", 1.6
        )
        self.assertTrue(approved)
        self.assertIn("Cổng cục bộ đạt", reason)

        approved, reason = agents._approve_local_signal(
            "BUY", "UPTREND", 0.67, 0.30, True, "MEDIUM", 1.2
        )
        self.assertFalse(approved)
        self.assertIn("bất đồng", reason)

    def test_rate_limit_uses_a_bounded_fail_closed_circuit(self):
        class FakeCompletions:
            def __init__(self):
                self.calls = 0

            def create(self, **_kwargs):
                self.calls += 1
                raise RuntimeError("429 rate limit")

        class FakeClient:
            def __init__(self, completions):
                self.api_key = "fake"
                self.chat = type("Chat", (), {"completions": completions})()

        completions = FakeCompletions()
        original_keys = list(sentiment.GROQ_API_KEYS)
        original_file = sentiment.AI_STATUS_FILE
        original_client_factory = sentiment.get_next_groq_client
        original_count = sentiment.get_groq_keys_count
        original_cooldown = sentiment.set_groq_client_cooldown
        original_global_cooldown = sentiment._global_cooldown_until
        original_external_ai_enabled = sentiment.EXTERNAL_AI_ENABLED
        with tempfile.TemporaryDirectory() as temp_dir:
            sentiment.AI_STATUS_FILE = os.path.join(temp_dir, "ai_status.json")
            sentiment.GROQ_API_KEYS[:] = [{"type": "groq", "key": "fake"}]
            sentiment.EXTERNAL_AI_ENABLED = True
            sentiment.get_next_groq_client = lambda *_args, **_kwargs: (FakeClient(completions), "fake")
            sentiment.get_groq_keys_count = lambda: 2
            sentiment.set_groq_client_cooldown = lambda *_args, **_kwargs: None
            sentiment._global_cooldown_until = 0
            sentiment._chart_cache.clear()
            frame = pd.DataFrame(
                {
                    "timestamp": pd.date_range("2026-01-01", periods=20, freq="5min"),
                    "close": range(20),
                    "RSI": [50] * 20,
                    "MACD_line": [0] * 20,
                    "MACD_signal": [0] * 20,
                }
            )
            try:
                approved, reason = sentiment.analyze_chart_with_groq("BTC/USDT", frame, 0.6)
                self.assertFalse(approved)
                self.assertIn("exhausted", reason.lower())
                self.assertEqual(completions.calls, 2)
                self.assertGreater(sentiment._global_cooldown_until, 0)
            finally:
                sentiment.GROQ_API_KEYS[:] = original_keys
                sentiment.AI_STATUS_FILE = original_file
                sentiment.get_next_groq_client = original_client_factory
                sentiment.get_groq_keys_count = original_count
                sentiment.set_groq_client_cooldown = original_cooldown
                sentiment._global_cooldown_until = original_global_cooldown
                sentiment.EXTERNAL_AI_ENABLED = original_external_ai_enabled

    def test_concurrent_chart_requests_share_one_rate_limit_circuit(self):
        class FakeCompletions:
            def __init__(self):
                self.calls = 0

            def create(self, **_kwargs):
                self.calls += 1
                raise RuntimeError("429 rate limit")

        class FakeClient:
            def __init__(self, completions):
                self.api_key = "fake"
                self.chat = type("Chat", (), {"completions": completions})()

        completions = FakeCompletions()
        original_keys = list(sentiment.GROQ_API_KEYS)
        original_file = sentiment.AI_STATUS_FILE
        original_client_factory = sentiment.get_next_groq_client
        original_count = sentiment.get_groq_keys_count
        original_cooldown = sentiment.set_groq_client_cooldown
        original_global_cooldown = sentiment._global_cooldown_until
        original_interval = sentiment.AI_REQUEST_MIN_INTERVAL
        original_external_ai_enabled = sentiment.EXTERNAL_AI_ENABLED
        with tempfile.TemporaryDirectory() as temp_dir:
            sentiment.AI_STATUS_FILE = os.path.join(temp_dir, "ai_status.json")
            sentiment.GROQ_API_KEYS[:] = [{"type": "groq", "key": "fake"}]
            sentiment.EXTERNAL_AI_ENABLED = True
            sentiment.get_next_groq_client = lambda *_args, **_kwargs: (FakeClient(completions), "fake")
            sentiment.get_groq_keys_count = lambda: 2
            sentiment.set_groq_client_cooldown = lambda *_args, **_kwargs: None
            sentiment.AI_REQUEST_MIN_INTERVAL = 0
            sentiment._global_cooldown_until = 0
            sentiment._chart_cache.clear()
            frame = pd.DataFrame(
                {
                    "timestamp": pd.date_range("2026-01-01", periods=20, freq="5min"),
                    "close": range(20),
                    "RSI": [50] * 20,
                    "MACD_line": [0] * 20,
                    "MACD_signal": [0] * 20,
                }
            )
            results = []
            try:
                threads = [
                    threading.Thread(
                        target=lambda coin=coin: results.append(
                            sentiment.analyze_chart_with_groq(coin, frame, 0.6)
                        )
                    )
                    for coin in ("BTC/USDT", "ETH/USDT", "SOL/USDT")
                ]
                for worker in threads:
                    worker.start()
                for worker in threads:
                    worker.join()
                self.assertEqual(len(results), 3)
                self.assertEqual(completions.calls, 2)
                self.assertTrue(all(not approved for approved, _reason in results))
            finally:
                sentiment.GROQ_API_KEYS[:] = original_keys
                sentiment.AI_STATUS_FILE = original_file
                sentiment.get_next_groq_client = original_client_factory
                sentiment.get_groq_keys_count = original_count
                sentiment.set_groq_client_cooldown = original_cooldown
                sentiment._global_cooldown_until = original_global_cooldown
                sentiment.AI_REQUEST_MIN_INTERVAL = original_interval
                sentiment.EXTERNAL_AI_ENABLED = original_external_ai_enabled

    def test_dashboard_exposes_learning_payload(self):
        client = app.test_client()
        response = client.get("/api/data")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertIn("learning", payload)
        self.assertIn("performance", payload)
        self.assertIn("ai_providers", payload["learning"])
        self.assertIn("providers", payload["learning"]["ai_providers"])
        self.assertIn("policy", payload["learning"])
        self.assertIn("dqn", payload["learning"])
        self.assertIn("paper_readiness", payload["learning"])

    def test_dashboard_locks_external_ai_strategy_mutation(self):
        response = app.test_client().post("/api/skynet/evolve")
        self.assertEqual(response.status_code, 409)
        self.assertIn("đã tắt", response.get_json()["message"].lower())

    def test_ai_provider_status_masks_key_and_tracks_cooldown(self):
        class FakeClient:
            api_key = "very-secret-key-1234"

        original_keys = [dict(item) for item in config.GROQ_API_KEYS]
        original_status_file = config.AI_PROVIDER_STATUS_FILE
        original_external_ai_enabled = config.EXTERNAL_AI_ENABLED
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                config.AI_PROVIDER_STATUS_FILE = os.path.join(temp_dir, "providers.json")
                config.GROQ_API_KEYS[:] = [{"type": "groq", "key": FakeClient.api_key}]
                config.EXTERNAL_AI_ENABLED = True

                config.record_ai_provider_success(FakeClient())
                overview = config.get_ai_provider_status()
                provider = overview["providers"][0]
                self.assertEqual(provider["state"], "ready")
                self.assertEqual(provider["key_hint"], "***1234")
                self.assertNotIn("very-secret-key", json.dumps(overview))

                config.set_groq_client_cooldown(FakeClient(), 60)
                overview = config.get_ai_provider_status()
                self.assertEqual(overview["providers"][0]["state"], "cooldown")
            finally:
                config.GROQ_API_KEYS[:] = original_keys
                config.AI_PROVIDER_STATUS_FILE = original_status_file
                config.EXTERNAL_AI_ENABLED = original_external_ai_enabled

    def test_paper_balance_never_uses_a_private_exchange_call(self):
        class PrivateBalanceProbe:
            def __init__(self):
                self.calls = 0

            def fetch_balance(self):
                self.calls += 1
                raise AssertionError("paper mode must not fetch a private balance")

        exchange = PrivateBalanceProbe()
        original_paper_mode = main.PAPER_TRADING
        original_total_pnl = main.get_total_pnl
        original_cache = main._balance_cache.copy()
        original_cache_time = main._balance_cache_time.copy()
        try:
            main.PAPER_TRADING = True
            main.get_total_pnl = lambda: 24.0
            main._balance_cache.clear()
            main._balance_cache_time.clear()
            self.assertEqual(main.get_balance(exchange, "spot"), 1024.0)
            self.assertEqual(exchange.calls, 0)
        finally:
            main.PAPER_TRADING = original_paper_mode
            main.get_total_pnl = original_total_pnl
            main._balance_cache.clear()
            main._balance_cache.update(original_cache)
            main._balance_cache_time.clear()
            main._balance_cache_time.update(original_cache_time)


if __name__ == "__main__":
    unittest.main()

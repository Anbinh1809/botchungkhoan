import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier

import agents
import arbitrage_bot
import main
import ml_model
import sentiment
import skynet


class PartialFillExchange:
    apiKey = "live-key"
    secret = "live-secret"
    markets = {}

    def __init__(self, fill_ratio=0.4):
        self.fill_ratio = fill_ratio
        self.calls = 0
        self.last_params = None

    def create_market_order(self, _symbol, _side, amount, params=None):
        self.calls += 1
        self.last_params = params
        return {"filled": amount * self.fill_ratio, "status": "closed", "params": params}


class MissingCredentialExchange:
    apiKey = None
    secret = None

    def __init__(self):
        self.calls = 0

    def create_market_order(self, *_args, **_kwargs):
        self.calls += 1
        raise AssertionError("an order must not be attempted without live credentials")


class FixedProbabilityModel:
    def predict_proba(self, values):
        return np.tile(np.array([[0.3, 0.7]]), (len(values), 1))


class IdentityScaler:
    def transform(self, values):
        return values


def candle_frame(rows=100):
    timestamps = pd.date_range("2026-01-01", periods=rows, freq="5min")
    close = np.linspace(100, 130, rows)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": close - 0.2,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.linspace(1_000, 2_000, rows),
        }
    )


class ExecutionAndMlSafetyTests(unittest.TestCase):
    def test_direct_order_metrics_failure_does_not_obscure_the_result(self):
        completed = agents.OrderExecutionResult(2.0, 2.0, complete=True)

        with (
            mock.patch.object(main, "_place_real_order_safe", return_value=completed) as place,
            mock.patch.object(
                main.runtime_metrics, "record_execution", side_effect=RuntimeError("metrics unavailable")
            ),
        ):
            result = main.place_real_order(
                "exchange", "BTC/USDT", "buy", 2.0, "future", reduce_only=True
            )

        self.assertIs(result, completed)
        place.assert_called_once_with(
            "exchange", "BTC/USDT", "buy", 2.0, "future", True
        )

    def test_order_metrics_failure_does_not_obscure_a_completed_order(self):
        exchange = PartialFillExchange(fill_ratio=1.0)

        with mock.patch.object(
            agents.runtime_metrics, "record_execution", side_effect=RuntimeError("metrics unavailable")
        ):
            result = agents.ExecutionerAgent().execute_twap_order(
                exchange, "BTC/USDT", "buy", 2, "future", chunks=1
            )

        self.assertTrue(result.complete)
        self.assertEqual(exchange.calls, 1)

    def test_arbitrage_state_keeps_valid_leg_when_other_amount_is_invalid(self):
        spot_amount, future_amount = arbitrage_bot._amounts_from_state(
            {"spot_amount": 1.25, "future_amount": float("nan")}
        )

        self.assertEqual(spot_amount, 1.25)
        self.assertEqual(future_amount, 0.0)

    def test_futures_reduce_only_reaches_exchange_order_params(self):
        exchange = PartialFillExchange(fill_ratio=1.0)

        result = agents.ExecutionerAgent().execute_twap_order(
            exchange, "BTC/USDT", "sell", 2, "future", chunks=1, reduce_only=True
        )

        self.assertTrue(result.complete)
        self.assertEqual(exchange.calls, 1)
        self.assertEqual(exchange.last_params, {"positionSide": "BOTH", "reduceOnly": True})

    def test_partial_exchange_fill_is_not_reported_as_complete(self):
        exchange = PartialFillExchange()
        with mock.patch.object(agents.runtime_metrics, "record_latency") as record_latency:
            result = agents.ExecutionerAgent().execute_twap_order(
                exchange, "BTC/USDT", "buy", 10, "future", chunks=1
            )

        self.assertEqual(exchange.calls, 1)
        self.assertAlmostEqual(result.submitted_amount, 4.0)
        self.assertFalse(result.complete)
        self.assertIn("filled", result.error.lower())
        self.assertTrue(
            any(
                call.args[0] == "order" and call.kwargs.get("status") == "partial"
                for call in record_latency.call_args_list
            )
        )

    def test_open_order_without_a_reported_fill_fails_closed(self):
        result = agents.OrderExecutionResult.from_exchange_order(
            3, {"status": "open", "amount": 3}
        )
        self.assertFalse(result.complete)
        self.assertEqual(result.submitted_amount, 0)
        self.assertIn("did not report", result.error.lower())

    def test_live_orders_fail_closed_without_credentials(self):
        exchange = MissingCredentialExchange()
        original_main_paper = main.PAPER_TRADING
        original_agent_paper = agents.PAPER_TRADING
        try:
            main.PAPER_TRADING = False
            agents.PAPER_TRADING = False
            direct_result = main.place_real_order(exchange, "BTC/USDT", "buy", 1, "spot")
            twap_result = agents.ExecutionerAgent().execute_twap_order(
                exchange, "BTC/USDT", "buy", 1, "spot", chunks=1
            )
            self.assertFalse(direct_result.complete)
            self.assertFalse(twap_result.complete)
            self.assertEqual(exchange.calls, 0)
        finally:
            main.PAPER_TRADING = original_main_paper
            agents.PAPER_TRADING = original_agent_paper

    def test_live_orders_require_a_secret_key_too(self):
        class KeyOnlyExchange:
            apiKey = "present-key"
            secret = None

            def __init__(self):
                self.calls = 0

            def create_market_order(self, *_args, **_kwargs):
                self.calls += 1
                raise AssertionError("an order must not be attempted without a secret")

        exchange = KeyOnlyExchange()
        original_main_paper = main.PAPER_TRADING
        original_agent_paper = agents.PAPER_TRADING
        try:
            main.PAPER_TRADING = False
            agents.PAPER_TRADING = False
            self.assertFalse(main.place_real_order(exchange, "BTC/USDT", "buy", 1, "spot").complete)
            self.assertFalse(
                agents.ExecutionerAgent().execute_twap_order(
                    exchange, "BTC/USDT", "buy", 1, "spot", chunks=1
                ).complete
            )
            self.assertEqual(exchange.calls, 0)
        finally:
            main.PAPER_TRADING = original_main_paper
            agents.PAPER_TRADING = original_agent_paper

    def test_live_orders_require_an_explicit_acknowledgement(self):
        class CredentialedExchange:
            apiKey = "present-key"
            secret = "present-secret"
            markets = {}

            def __init__(self):
                self.calls = 0

            def create_market_order(self, *_args, **_kwargs):
                self.calls += 1
                raise AssertionError("an order must not be attempted without acknowledgement")

        exchange = CredentialedExchange()
        original_main_paper = main.PAPER_TRADING
        original_agent_paper = agents.PAPER_TRADING
        original_main_ack = main.LIVE_TRADING_ACKNOWLEDGED
        original_agent_ack = agents.LIVE_TRADING_ACKNOWLEDGED
        try:
            main.PAPER_TRADING = False
            agents.PAPER_TRADING = False
            main.LIVE_TRADING_ACKNOWLEDGED = False
            agents.LIVE_TRADING_ACKNOWLEDGED = False
            self.assertFalse(main.place_real_order(exchange, "BTC/USDT", "buy", 1, "spot").complete)
            self.assertFalse(
                agents.ExecutionerAgent().execute_twap_order(
                    exchange, "BTC/USDT", "buy", 1, "spot", chunks=1
                ).complete
            )
            self.assertEqual(exchange.calls, 0)
        finally:
            main.PAPER_TRADING = original_main_paper
            agents.PAPER_TRADING = original_agent_paper
            main.LIVE_TRADING_ACKNOWLEDGED = original_main_ack
            agents.LIVE_TRADING_ACKNOWLEDGED = original_agent_ack

    def test_live_balance_never_invents_buying_power_after_an_api_failure(self):
        class BrokenBalanceExchange:
            def fetch_balance(self):
                raise RuntimeError("API-key format invalid")

        original_paper = main.PAPER_TRADING
        original_cache = main._balance_cache.copy()
        original_cache_time = main._balance_cache_time.copy()
        try:
            main.PAPER_TRADING = False
            main._balance_cache.clear()
            main._balance_cache_time.clear()
            self.assertEqual(main.get_balance(BrokenBalanceExchange(), "spot"), 0.0)
        finally:
            main.PAPER_TRADING = original_paper
            main._balance_cache.clear()
            main._balance_cache.update(original_cache)
            main._balance_cache_time.clear()
            main._balance_cache_time.update(original_cache_time)

    def test_partial_close_keeps_the_remaining_position_and_uses_round_trip_fees(self):
        position = {
            "type": "LONG",
            "average_price": 100,
            "total_amount_coin": 10,
            "total_amount_usdt": 1_000,
        }
        profit_usdt, profit_pct = main._position_pnl(position, 110, "SPOT", 4)
        self.assertAlmostEqual(profit_usdt, 38.32)
        self.assertAlmostEqual(profit_pct, 0.0958)
        self.assertFalse(main._reduce_local_position(position, 4))
        self.assertAlmostEqual(position["total_amount_coin"], 6)
        self.assertAlmostEqual(position["total_amount_usdt"], 600)

    def test_dca_never_overrides_an_already_reached_stop_loss(self):
        long_position = {
            "average_price": 100,
            "last_price": 100,
            "sl_price": 99,
            "dca_steps": 0,
        }
        short_position = {
            "average_price": 100,
            "last_price": 100,
            "sl_price": 101,
            "dca_steps": 0,
        }
        self.assertFalse(main._can_dca_position(long_position, 98, "LONG"))
        self.assertFalse(main._can_dca_position(short_position, 102, "SHORT"))
        long_position["sl_price"] = 95
        short_position["sl_price"] = 105
        self.assertTrue(main._can_dca_position(long_position, 98, "LONG"))
        self.assertTrue(main._can_dca_position(short_position, 102, "SHORT"))
        long_position["scaled_out"] = True
        short_position["scaled_out"] = True
        self.assertFalse(main._can_dca_position(long_position, 98, "LONG"))
        self.assertFalse(main._can_dca_position(short_position, 102, "SHORT"))

    def test_dca_cannot_widen_an_existing_stop_loss(self):
        self.assertEqual(
            main._dca_stop_price({"sl_price": 95}, 92, 2, "LONG", 1.5),
            95,
        )
        self.assertEqual(
            main._dca_stop_price({"sl_price": 105}, 108, 2, "SHORT", 1.5),
            105,
        )

    def test_persisted_position_numbers_are_normalized_before_management(self):
        position = {
            "type": "long",
            "average_price": "100",
            "last_price": "99",
            "sl_price": "95",
            "tp_price": "110",
            "total_amount_usdt": "10",
            "total_amount_coin": "0.1",
            "dca_steps": "1",
        }
        self.assertTrue(main._normalize_position_for_management(position))
        self.assertEqual(position["type"], "LONG")
        self.assertEqual(position["dca_steps"], 1)
        self.assertIsInstance(position["average_price"], float)

    def test_ml_prediction_is_evaluated_against_the_next_closed_candle(self):
        original_models = ml_model.global_models
        original_scaler = ml_model.global_scaler
        original_trained = ml_model.is_model_trained
        original_trackers = ml_model.accuracy_trackers.copy()
        original_predictions = ml_model.latest_predictions.copy()
        original_persist = ml_model._persist_ml_health
        frame = candle_frame()
        future_rows = []
        for step in range(1, 4):
            next_row = frame.iloc[[-1]].copy()
            next_row["timestamp"] = next_row["timestamp"] + pd.Timedelta(minutes=5 * step)
            next_row["open"] += 0.2 * step
            next_row["high"] += 0.2 * step
            next_row["low"] += 0.2 * step
            next_row["close"] += 0.2 * step
            future_rows.append(next_row)
        extended_frame = pd.concat([frame, *future_rows], ignore_index=True)
        try:
            ml_model.global_models = [FixedProbabilityModel() for _ in range(3)]
            ml_model.global_scaler = IdentityScaler()
            ml_model.is_model_trained = True
            ml_model.accuracy_trackers.clear()
            ml_model.latest_predictions.clear()
            ml_model._persist_ml_health = lambda *args, **kwargs: None

            features, _targets, _names = ml_model._prepare_features(frame)
            self.assertEqual(features.index[-1], frame.index[-2])

            ml_model.predict_next_candle("BTC/USDT", frame)
            tracker = ml_model.get_accuracy_tracker("BTC/USDT")
            self.assertIn(frame.iloc[-2]["timestamp"], tracker.pending_predictions)

            ml_model.predict_next_candle("BTC/USDT", extended_frame)
            self.assertEqual(tracker.total_count, 1)
        finally:
            ml_model.global_models = original_models
            ml_model.global_scaler = original_scaler
            ml_model.is_model_trained = original_trained
            ml_model.accuracy_trackers.clear()
            ml_model.accuracy_trackers.update(original_trackers)
            ml_model.latest_predictions.clear()
            ml_model.latest_predictions.update(original_predictions)
            ml_model._persist_ml_health = original_persist

    def test_ml_target_uses_forward_net_return_and_keeps_latest_label_unknown(self):
        frame = candle_frame()
        features, targets, _names = ml_model._prepare_features(frame)
        self.assertEqual(features.index[-1], frame.index[-2])
        self.assertTrue(np.isnan(targets.loc[frame.index[-2]]))
        self.assertIn(int(targets.loc[frame.index[40]]), (0, 1))
        self.assertIn("atr_pct_lag0", features.columns)
        self.assertIn("vwap_distance_pct_lag1", features.columns)
        self.assertEqual(ml_model.MODEL_SCHEMA_VERSION, 4)

    def test_ml_probability_metrics_measure_calibration(self):
        tracker = ml_model.OnlineAccuracyTracker()
        tracker.record_prediction(0.9, "source", "target")
        tracker.record_actual(0.02, "target", "source")
        self.assertAlmostEqual(tracker.get_brier_score(), 0.01)
        self.assertLess(tracker.get_log_loss(), 0.2)

    def test_shared_ml_model_accepts_a_new_candle_from_each_symbol(self):
        class RecordingModel:
            def __init__(self):
                self.calls = 0
                self.coef_ = np.ones((1, 64))

            def partial_fit(self, _features, _targets, **_kwargs):
                self.calls += 1
                return self

        class RecordingScaler:
            def partial_fit(self, _features):
                return self

            def transform(self, features):
                return features

        original_models = ml_model.global_models
        original_scaler = ml_model.global_scaler
        original_trained = ml_model.is_model_trained
        original_cursors = ml_model._last_trained_timestamps.copy()
        original_last = ml_model._last_trained_timestamp
        original_cycle = ml_model._train_cycle_count
        original_importance = ml_model.feature_importances.copy()
        original_persist = ml_model._persist_ml_health
        models = [RecordingModel() for _ in range(3)]
        try:
            ml_model.global_models = models
            ml_model.global_scaler = RecordingScaler()
            ml_model.is_model_trained = True
            ml_model._last_trained_timestamps.clear()
            ml_model._last_trained_timestamp = None
            ml_model._train_cycle_count = 0
            ml_model.feature_importances.clear()
            ml_model._persist_ml_health = lambda *args, **kwargs: None

            frame = candle_frame()
            ml_model.train_online_model(frame, symbol="BTC/USDT")
            ml_model.train_online_model(frame, symbol="ETH/USDT")
            ml_model.train_online_model(frame, symbol="BTC/USDT")

            self.assertEqual(sum(model.calls for model in models), 6)
            self.assertEqual(set(ml_model._last_trained_timestamps), {"BTC/USDT", "ETH/USDT"})
        finally:
            ml_model.global_models = original_models
            ml_model.global_scaler = original_scaler
            ml_model.is_model_trained = original_trained
            ml_model._last_trained_timestamps.clear()
            ml_model._last_trained_timestamps.update(original_cursors)
            ml_model._last_trained_timestamp = original_last
            ml_model._train_cycle_count = original_cycle
            ml_model.feature_importances.clear()
            ml_model.feature_importances.update(original_importance)
            ml_model._persist_ml_health = original_persist

    def test_mlp_accepts_a_single_class_incremental_batch_after_loading(self):
        model = MLPClassifier(
            hidden_layer_sizes=(4,), max_iter=1, random_state=1, warm_start=True
        )
        feature_count = ml_model._prepare_features(candle_frame())[0].shape[1]
        initial_features = np.array(
            [
                np.full(feature_count, 0.0),
                np.full(feature_count, 1.0),
                np.full(feature_count, 2.0),
                np.full(feature_count, 3.0),
            ]
        )
        model.partial_fit(initial_features, np.array([0, 1, 0, 1]), classes=np.array([0, 1]))

        original_models = ml_model.global_models
        original_scaler = ml_model.global_scaler
        original_trained = ml_model.is_model_trained
        original_cursors = ml_model._last_trained_timestamps.copy()
        original_persist = ml_model._persist_ml_health

        class IdentityIncrementalScaler:
            def partial_fit(self, _features):
                return self

            def transform(self, features):
                return features

        try:
            ml_model.global_models = [model]
            ml_model.global_scaler = IdentityIncrementalScaler()
            ml_model.is_model_trained = True
            ml_model._last_trained_timestamps.clear()
            ml_model._persist_ml_health = lambda *args, **_kwargs: None

            ml_model.train_online_model(candle_frame(), symbol="BTC/USDT")

            self.assertFalse(model.warm_start)
            self.assertIn("BTC/USDT", ml_model._last_trained_timestamps)
        finally:
            ml_model.global_models = original_models
            ml_model.global_scaler = original_scaler
            ml_model.is_model_trained = original_trained
            ml_model._last_trained_timestamps.clear()
            ml_model._last_trained_timestamps.update(original_cursors)
            ml_model._persist_ml_health = original_persist

    def test_first_ml_prediction_uses_the_symbol_training_cursor(self):
        class RecordingModel:
            def __init__(self):
                self.coef_ = np.ones((1, 64))

            def partial_fit(self, _features, _targets, **_kwargs):
                return self

            def predict_proba(self, values):
                return np.tile(np.array([[0.4, 0.6]]), (len(values), 1))

        class RecordingScaler:
            def fit_transform(self, values):
                return values

            def partial_fit(self, _values):
                return self

            def transform(self, values):
                return values

        original_models = ml_model.global_models
        original_scaler = ml_model.global_scaler
        original_trained = ml_model.is_model_trained
        original_cursors = ml_model._last_trained_timestamps.copy()
        original_last = ml_model._last_trained_timestamp
        original_cycle = ml_model._train_cycle_count
        original_importance = ml_model.feature_importances.copy()
        original_trackers = ml_model.accuracy_trackers.copy()
        original_predictions = ml_model.latest_predictions.copy()
        original_persist = ml_model._persist_ml_health
        original_save = ml_model.save_model_to_disk
        try:
            ml_model.global_models = [RecordingModel() for _ in range(3)]
            ml_model.global_scaler = RecordingScaler()
            ml_model.is_model_trained = False
            ml_model._last_trained_timestamps.clear()
            ml_model._persist_ml_health = lambda *args, **kwargs: None
            ml_model.save_model_to_disk = lambda: None

            ml_model.predict_next_candle("BTC/USDT", candle_frame())

            self.assertIn("BTC/USDT", ml_model._last_trained_timestamps)
            self.assertNotIn("__global__", ml_model._last_trained_timestamps)
        finally:
            ml_model.global_models = original_models
            ml_model.global_scaler = original_scaler
            ml_model.is_model_trained = original_trained
            ml_model._last_trained_timestamps.clear()
            ml_model._last_trained_timestamps.update(original_cursors)
            ml_model._last_trained_timestamp = original_last
            ml_model._train_cycle_count = original_cycle
            ml_model.feature_importances.clear()
            ml_model.feature_importances.update(original_importance)
            ml_model.accuracy_trackers.clear()
            ml_model.accuracy_trackers.update(original_trackers)
            ml_model.latest_predictions.clear()
            ml_model.latest_predictions.update(original_predictions)
            ml_model._persist_ml_health = original_persist
            ml_model.save_model_to_disk = original_save

    def test_string_false_from_ai_never_approves_a_trade(self):
        class FakeCompletions:
            def create(self, **_kwargs):
                message = type("Message", (), {"content": '{"approved": "false", "reason": "no"}'})()
                choice = type("Choice", (), {"message": message})()
                return type("Response", (), {"choices": [choice]})()

        class FakeClient:
            api_key = "fake"
            chat = type("Chat", (), {"completions": FakeCompletions()})()

        original_keys = list(sentiment.GROQ_API_KEYS)
        original_factory = sentiment.get_next_groq_client
        original_count = sentiment.get_groq_keys_count
        original_interval = sentiment.AI_REQUEST_MIN_INTERVAL
        original_cooldown = sentiment._global_cooldown_until
        original_status_file = sentiment.AI_STATUS_FILE
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                sentiment.GROQ_API_KEYS[:] = [{"type": "groq", "key": "fake"}]
                sentiment.get_next_groq_client = lambda *_args, **_kwargs: (FakeClient(), "fake")
                sentiment.get_groq_keys_count = lambda: 1
                sentiment.AI_REQUEST_MIN_INTERVAL = 0
                sentiment._global_cooldown_until = 0
                sentiment.AI_STATUS_FILE = os.path.join(temp_dir, "ai_status.json")
                sentiment._chart_cache.clear()
                approved, _reason = sentiment.analyze_chart_with_groq(
                    "BTC/USDT", candle_frame(40), 0.7
                )
                self.assertFalse(approved)
            finally:
                sentiment.GROQ_API_KEYS[:] = original_keys
                sentiment.get_next_groq_client = original_factory
                sentiment.get_groq_keys_count = original_count
                sentiment.AI_REQUEST_MIN_INTERVAL = original_interval
                sentiment._global_cooldown_until = original_cooldown
                sentiment.AI_STATUS_FILE = original_status_file
                sentiment._chart_cache.clear()

    def test_paper_arbitrage_does_not_request_a_private_balance(self):
        original_paper = arbitrage_bot.PAPER_TRADING
        exchange = MissingCredentialExchange()
        try:
            arbitrage_bot.PAPER_TRADING = True
            self.assertEqual(arbitrage_bot._available_usdt(exchange), 1_000.0)
            self.assertEqual(exchange.calls, 0)
        finally:
            arbitrage_bot.PAPER_TRADING = original_paper

    def test_arbitrage_reserves_cash_already_spent_on_spot_legs(self):
        active_arbitrage = {
            "BTC/USDT": {"spot_amount": 2, "future_amount": 2},
            "ETH/USDT": {"spot_amount": 3, "future_amount": 3},
        }
        tickers = {"BTC/USDT": {"last": 100}, "ETH/USDT": {"last": 50}}
        self.assertEqual(arbitrage_bot._reserved_spot_usdt(active_arbitrage, tickers), 350)

    def test_arbitrage_reserves_all_cash_when_an_active_spot_leg_has_no_price(self):
        active_arbitrage = {
            "BTC/USDT": {"spot_amount": 2, "future_amount": 2},
        }

        reserved = arbitrage_bot._reserved_spot_usdt(active_arbitrage, {})

        self.assertEqual(reserved, float("inf"))
        self.assertEqual(max(0.0, 1_000.0 - reserved), 0.0)

    def test_arbitrage_close_is_reduce_only_and_persists_partial_future_fill(self):
        class RecordingExecutioner:
            def __init__(self):
                self.calls = []

            def execute_twap_order(self, exchange, symbol, side, amount, market_type, **kwargs):
                self.calls.append((exchange, symbol, side, amount, market_type, kwargs))
                submitted = amount if market_type == "spot" else amount / 2
                return agents.OrderExecutionResult(
                    requested_amount=amount, submitted_amount=submitted, complete=False
                )

        executioner = RecordingExecutioner()
        active_arbitrage = {
            "BTC/USDT": {"entry_funding": 0.001, "spot_amount": 2.0, "future_amount": 2.0}
        }

        closed = arbitrage_bot._close_arbitrage_pair(
            executioner, "spot-exchange", "future-exchange", "BTC/USDT",
            active_arbitrage["BTC/USDT"], active_arbitrage,
        )

        self.assertFalse(closed)
        self.assertEqual(active_arbitrage["BTC/USDT"]["spot_amount"], 0.0)
        self.assertEqual(active_arbitrage["BTC/USDT"]["future_amount"], 1.0)
        future_call = next(call for call in executioner.calls if call[4] == "future")
        self.assertTrue(future_call[5]["reduce_only"])

    def test_partial_arbitrage_close_pauses_new_pair_opening(self):
        class PartialCloseExecutioner:
            def execute_twap_order(self, _exchange, _symbol, _side, amount, market_type, **_kwargs):
                submitted = amount if market_type == "spot" else amount / 2
                return agents.OrderExecutionResult(
                    requested_amount=amount, submitted_amount=submitted, complete=False
                )

        active_arbitrage = {
            "BTC/USDT": {"entry_funding": 0.001, "spot_amount": 2.0, "future_amount": 2.0}
        }

        resolved = arbitrage_bot._maintain_arbitrage_pair(
            PartialCloseExecutioner(), "spot-exchange", "future-exchange", "BTC/USDT",
            active_arbitrage["BTC/USDT"], active_arbitrage, funding_rate=0.0,
        )

        self.assertFalse(resolved)
        self.assertEqual(active_arbitrage["BTC/USDT"]["future_amount"], 1.0)

    def test_strategy_validation_requires_the_runtime_contract(self):
        valid, reason = skynet.validate_strategy_code(
            "def check_buy_sell_signals(df, rsi_thresh=70, compute_inds=True):\n    return {}\n"
        )
        self.assertFalse(valid)
        self.assertIn("missing required functions", reason.lower())

        with open("strategy.py", encoding="utf-8") as handle:
            valid, reason = skynet.validate_strategy_code(handle.read())
        self.assertTrue(valid, reason)


if __name__ == "__main__":
    unittest.main()

import hashlib
import json
import math
import os
import tempfile
import threading
import unittest

import app as dashboard
import backtest
import evolution
import main
import memory
import ml_model
import skynet
from dqn_agent import DQNAgent


class AdditionalSafetyTests(unittest.TestCase):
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
        finally:
            dashboard._pid_is_running = original_running
            dashboard.subprocess.run = original_run

    def test_dashboard_refuses_non_finite_json(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "state.json")
            with self.assertRaises(ValueError):
                dashboard.save_json({"bad": math.nan}, path)
            self.assertFalse(os.path.exists(path))

    def test_optimizer_and_evolution_score_round_trip_fees(self):
        self.assertAlmostEqual(backtest._net_trade_return(100, 110, "LONG"), 0.096)
        self.assertAlmostEqual(backtest._net_trade_return(100, 90, "SHORT"), 0.096)
        self.assertAlmostEqual(evolution._net_trade_return(100, 110), 0.096)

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


if __name__ == "__main__":
    unittest.main()

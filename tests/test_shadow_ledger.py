import json
import os
import tempfile
import unittest
from unittest import mock

from shadow_ledger import ShadowTradingLedger


class ShadowTradingLedgerTests(unittest.TestCase):
    def test_persistence_failure_never_interrupts_candidate_observation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ledger = ShadowTradingLedger(
                path=os.path.join(temp_dir, "shadow.json"),
                clock=lambda: 100.0,
            )

            with mock.patch("shadow_ledger.os.replace", side_effect=OSError("disk unavailable")):
                candidate_id = ledger.record_candidate(
                    "BTC/USDT", "BUY", 100.0, "candle-write-failure"
                )

            self.assertTrue(candidate_id)
            self.assertFalse(os.path.exists(ledger.path))

    def test_deduplicates_and_settles_buy_after_horizon(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "shadow.json")
            ledger = ShadowTradingLedger(
                path=path,
                horizon_seconds=10,
                round_trip_cost_pct=0.01,
                clock=lambda: 100.0,
            )
            candidate_id = ledger.record_candidate(
                "BTC/USDT", "BUY", 100.0, "candle-1", regime="TRENDING",
                decision_reason="liquidity_filter",
                evidence={
                    "ml_prob": 0.62,
                    "finite_value": 1.5,
                    "bad_nan": float("nan"),
                    "note": "x" * 200,
                },
            )
            self.assertTrue(candidate_id)
            self.assertEqual(
                ledger.record_candidate(
                    "BTC/USDT", "BUY", 100.0, "candle-1",
                    decision_reason="liquidity_filter",
                ),
                candidate_id,
            )
            other_gate_id = ledger.record_candidate(
                "BTC/USDT", "BUY", 100.0, "candle-1",
                decision_reason="macro_filter",
            )
            self.assertNotEqual(other_gate_id, candidate_id)
            self.assertEqual(ledger.snapshot()["pending"], 2)
            self.assertEqual(ledger.snapshot()["by_reason"], {})
            self.assertEqual(
                ledger.snapshot()["pending_by_reason"],
                {"liquidity_filter": 1, "macro_filter": 1},
            )
            self.assertEqual(ledger.mark_prices({"BTC/USDT": 105.0}, now=109.0), 0)
            self.assertEqual(ledger.mark_prices({"BTC/USDT": 105.0}, now=110.0), 2)
            snapshot = ledger.snapshot()
            self.assertEqual(snapshot["pending"], 0)
            self.assertEqual(snapshot["settled"], 2)
            self.assertEqual(snapshot["wins"], 2)
            self.assertAlmostEqual(snapshot["avg_net_return_pct"], 0.04)
            self.assertEqual(snapshot["by_reason_performance"]["liquidity_filter"]["samples"], 1)
            self.assertAlmostEqual(snapshot["by_reason_performance"]["liquidity_filter"]["avg_net_return_pct"], 0.04)
            self.assertAlmostEqual(
                snapshot["by_reason_performance"]["liquidity_filter"]["win_rate_ci95_low"],
                0.20654329147389294,
            )
            self.assertAlmostEqual(
                snapshot["by_reason_performance"]["liquidity_filter"]["win_rate_ci95_high"],
                1.0,
            )
            self.assertAlmostEqual(snapshot["return_std_pct"], 0.0)
            self.assertEqual(
                snapshot["gate_review"]["liquidity_filter"]["status"],
                "insufficient_sample",
            )
            self.assertEqual(snapshot["evidence_samples"], 1)
            self.assertEqual(snapshot["settled_evidence_samples"], 1)
            self.assertAlmostEqual(snapshot["evidence_coverage"], 0.5)
            with open(path, "r", encoding="utf-8") as handle:
                evidence = json.load(handle)["history"][0]["evidence"]
            self.assertEqual(evidence["ml_prob"], 0.62)
            self.assertEqual(evidence["finite_value"], 1.5)
            self.assertNotIn("bad_nan", evidence)
            self.assertLessEqual(len(evidence["note"]), 120)

            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertEqual(payload["history"][0]["status"], "won")

    def test_sell_loss_and_invalid_prices_remain_pending(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ledger = ShadowTradingLedger(
                path=os.path.join(temp_dir, "shadow.json"),
                horizon_seconds=1,
                round_trip_cost_pct=0.0,
                clock=lambda: 50.0,
            )
            ledger.record_candidate("ETH/USDT", "SELL", 100.0, "candle-2")
            self.assertEqual(ledger.mark_prices({"ETH/USDT": 0}, now=51.0), 0)
            self.assertEqual(ledger.snapshot()["pending"], 1)
            self.assertEqual(ledger.mark_prices({"ETH/USDT": 110.0}, now=51.0), 1)
            snapshot = ledger.snapshot()
            self.assertEqual(snapshot["losses"], 1)
            self.assertEqual(snapshot["win_rate"], 0.0)

    def test_shadow_sample_status_matches_reported_thresholds(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ledger = ShadowTradingLedger(
                path=os.path.join(temp_dir, "shadow.json"),
                horizon_seconds=1,
                round_trip_cost_pct=0.0,
                clock=lambda: 0.0,
            )
            for index in range(100):
                ledger.record_candidate("BTC/USDT", "BUY", 100.0, f"candle-{index}")
            self.assertEqual(ledger.mark_prices({"BTC/USDT": 101.0}, now=1.0), 100)
            snapshot = ledger.snapshot()
            self.assertEqual(snapshot["sample_status"], "measured")
            self.assertEqual(snapshot["min_settled_for_provisional"], 30)
            self.assertEqual(snapshot["min_settled_for_measured"], 100)
            self.assertGreater(snapshot["win_rate_ci95_high"], snapshot["win_rate_ci95_low"])
            self.assertEqual(
                snapshot["gate_review"]["filtered_before_entry"]["status"],
                "candidate_manual_review",
            )


if __name__ == "__main__":
    unittest.main()

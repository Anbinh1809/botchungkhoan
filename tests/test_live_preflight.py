import os
import unittest
from datetime import datetime

import config
import live_preflight


class LivePreflightTests(unittest.TestCase):
    def test_preflight_stays_blocked_before_review_date(self):
        snapshot = live_preflight.build_preflight_snapshot(
            datetime(2026, 7, 20, 12, 0, tzinfo=live_preflight.LOCAL_TZ)
        )

        self.assertFalse(snapshot["live_switch_allowed"])
        self.assertEqual(snapshot["mode"], "paper")
        self.assertTrue(any("date" in blocker.lower() for blocker in snapshot["blockers"]))

    def test_preflight_never_prints_secret_values(self):
        snapshot = live_preflight.build_preflight_snapshot(
            datetime(2026, 9, 18, 12, 0, tzinfo=live_preflight.LOCAL_TZ)
        )

        self.assertIn("credentials", snapshot)
        self.assertEqual(
            set(snapshot["credentials"]),
            {"binance_api_key_present", "binance_secret_present"},
        )
        self.assertTrue(all(isinstance(value, bool) for value in snapshot["credentials"].values()))

    def test_preflight_allows_manual_live_config_to_be_checked_after_review_date(self):
        original_paper = config.PAPER_TRADING
        original_cwd = os.getcwd()
        try:
            config.PAPER_TRADING = False
            snapshot = live_preflight.build_preflight_snapshot(
                datetime(2026, 9, 18, 12, 0, tzinfo=live_preflight.LOCAL_TZ)
            )
            self.assertEqual(snapshot["mode"], "live")
            self.assertNotIn(
                "PAPER_TRADING is not true before the planned review date.",
                snapshot["blockers"],
            )
            self.assertEqual(os.getcwd(), original_cwd)
        finally:
            config.PAPER_TRADING = original_paper


if __name__ == "__main__":
    unittest.main()

import sys
import types
import unittest

import numpy as np
import pandas as pd

# 本機測試環境不一定安裝 yfinance；評分函數本身不需要它。
sys.modules.setdefault("yfinance", types.ModuleType("yfinance"))
import scanner


def make_ohlcv(closes, volumes=None):
    closes = np.asarray(closes, dtype=float)
    index = pd.bdate_range("2025-01-01", periods=len(closes))
    if volumes is None:
        volumes = np.full(len(closes), 2_000_000.0)
    return pd.DataFrame(
        {
            "Open": closes * 0.995,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": np.asarray(volumes, dtype=float),
        },
        index=index,
    )


class PhaseOneTests(unittest.TestCase):
    def test_market_regime_bullish(self):
        closes = np.linspace(20_000, 24_000, 120)
        regime = scanner.evaluate_market_regime(make_ohlcv(closes))
        self.assertEqual(regime["label"], "多頭")
        self.assertEqual(regime["min_score"], 60)

    def test_market_regime_bearish_is_stricter(self):
        closes = np.linspace(24_000, 20_000, 120)
        regime = scanner.evaluate_market_regime(make_ohlcv(closes))
        self.assertEqual(regime["label"], "空頭")
        self.assertGreater(regime["min_score"], 60)
        self.assertLess(regime["top_n"], 20)

    def test_relative_strength_percentiles(self):
        metrics = {
            "A.TW": {"ret20": 0.20, "ret60": 0.30},
            "B.TW": {"ret20": 0.05, "ret60": 0.10},
            "C.TW": {"ret20": -0.05, "ret60": -0.10},
        }
        scanner.assign_relative_strength_percentiles(metrics)
        self.assertEqual(metrics["A.TW"]["rs_pct20"], 100)
        self.assertLess(metrics["C.TW"]["rs_pct60"], metrics["B.TW"]["rs_pct60"])

    def test_strong_breakout_scores_higher_than_weak_stock(self):
        strong_closes = np.concatenate([
            np.linspace(80, 100, 119),
            [103],
        ])
        strong_volumes = np.full(120, 2_000_000.0)
        strong_volumes[-1] = 4_000_000
        strong = scanner.calculate_daily_metrics(
            make_ohlcv(strong_closes, strong_volumes)
        )
        strong["rs_pct20"] = 95
        strong["rs_pct60"] = 95

        weak_closes = np.linspace(100, 90, 120)
        weak = scanner.calculate_daily_metrics(make_ohlcv(weak_closes))
        weak["rs_pct20"] = 10
        weak["rs_pct60"] = 10

        self.assertEqual(strong["setup"], "突破型")
        self.assertGreater(
            scanner.score_daily_metrics(strong)["base_score"],
            scanner.score_daily_metrics(weak)["base_score"],
        )

    def test_severe_overheat_is_flagged(self):
        closes = np.concatenate([
            np.linspace(90, 100, 110),
            np.linspace(102, 135, 10),
        ])
        metrics = scanner.calculate_daily_metrics(make_ohlcv(closes))
        self.assertTrue(metrics["severe_overheat"])
        self.assertEqual(metrics["setup"], "過熱觀察")

    def test_distribution_risk_is_flagged(self):
        closes = np.linspace(80, 100, 120)
        df = make_ohlcv(closes)
        df.iloc[-1, df.columns.get_loc("Open")] = 105
        df.iloc[-1, df.columns.get_loc("High")] = 106
        df.iloc[-1, df.columns.get_loc("Low")] = 99
        df.iloc[-1, df.columns.get_loc("Close")] = 100
        df.iloc[-1, df.columns.get_loc("Volume")] = 8_000_000
        metrics = scanner.calculate_daily_metrics(df)
        self.assertTrue(metrics["distribution_risk"])

    def test_extract_ticker_from_multiindex(self):
        dates = pd.bdate_range("2025-01-01", periods=3)
        columns = pd.MultiIndex.from_product(
            [["Open", "High", "Low", "Close", "Volume"], ["2330.TW", "2317.TW"]]
        )
        full = pd.DataFrame(1.0, index=dates, columns=columns)
        extracted = scanner.extract_ticker_df(full, "2330.TW")
        self.assertEqual(list(extracted.columns), ["Open", "High", "Low", "Close", "Volume"])
        self.assertEqual(len(extracted), 3)


if __name__ == "__main__":
    unittest.main()


class TelegramDeliveryTests(unittest.TestCase):
    def test_long_strategy_line_is_split_within_limit(self):
        labels = [f"<code>{1000+i}.TW</code>(<i>股票{i}</i>)[100.0元]" for i in range(200)]
        message = "策略\n↳ " + ", ".join(labels) + "\n"
        chunks = scanner.split_telegram_message(message, max_length=3500)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 3500 for chunk in chunks))

    def test_missing_telegram_settings_raise(self):
        import os
        from unittest.mock import patch
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                scanner.send_telegram_message("test")

    def test_telegram_http_failure_raises(self):
        import os
        from unittest.mock import Mock, patch
        response = Mock(status_code=400, text="Bad Request: message is too long")
        env = {"TG_BOT_TOKEN": "test-token", "TG_CHAT_ID": "123"}
        with patch.dict(os.environ, env, clear=True), patch.object(
            scanner.requests, "post", return_value=response
        ):
            with self.assertRaises(RuntimeError):
                scanner.send_telegram_message("test")


class ScheduleGuardTests(unittest.TestCase):
    def _tw(self, text):
        from datetime import datetime
        return datetime.fromisoformat(text).replace(tzinfo=scanner.TAIPEI_TZ)

    def test_dispatch_always_allowed(self):
        allowed, _ = scanner.should_send_report(
            "workflow_dispatch", self._tw("2026-12-15T10:42:00")  # 週二盤中
        )
        self.assertTrue(allowed)

    def test_schedule_in_backup_window_allowed(self):
        allowed, _ = scanner.should_send_report(
            "schedule", self._tw("2026-12-15T16:10:00")  # 週二 16:10
        )
        self.assertTrue(allowed)

    def test_schedule_delayed_to_next_morning_blocked(self):
        allowed, reason = scanner.should_send_report(
            "schedule", self._tw("2026-12-15T10:42:00")  # 延遲到隔天盤中
        )
        self.assertFalse(allowed)
        self.assertIn("跳過", reason)

    def test_schedule_at_primary_time_blocked_as_backup_only(self):
        # 14:40 由 Muse dispatch 負責；schedule 在此時間執行視為重複，跳過。
        allowed, _ = scanner.should_send_report(
            "schedule", self._tw("2026-12-15T14:40:00")
        )
        self.assertFalse(allowed)

    def test_schedule_weekend_blocked(self):
        allowed, _ = scanner.should_send_report(
            "schedule", self._tw("2026-12-19T16:10:00")  # 週六
        )
        self.assertFalse(allowed)

    def test_schedule_window_boundaries(self):
        self.assertTrue(scanner.should_send_report(
            "schedule", self._tw("2026-12-15T15:50:00"))[0])
        self.assertTrue(scanner.should_send_report(
            "schedule", self._tw("2026-12-15T17:30:00"))[0])
        self.assertFalse(scanner.should_send_report(
            "schedule", self._tw("2026-12-15T17:31:00"))[0])
